#!/usr/bin/env python3
"""用 ms-swift 正式训练 M3CoT GRPO；不是 Notebook 的手动单步循环。

默认：SFT B → 全部 812 Train，1 epoch；冻结参考仍为 SFT B。
单卡 Transformers 在线采样，沿用语言 LoRA；Validation 独立，完全不读取 Test。
参数在 configs/visualmath/grpo/m3cot_b_r16.json；运行命令请保持单行。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets/processed/visualmath/sft/llamafactory_cot_v2'
sys.path.insert(0, str(ROOT))


def save_json(path, value):
    """原子替换小型状态文件，避免中断时留下半份 JSON。"""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def append_jsonl(path, value):
    """追加一条实验记录；每个 run 使用独立目录，不覆盖旧结果。"""
    with path.open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')


def sha256(path):
    """分块计算数据、代码和 adapter 的哈希，不一次载入整个模型。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_data(run, limit, seed):
    """只从 v2 Train/Validation 派生 GRPO 输入，保留完整 user、图片、选项和来源。"""
    from PIL import Image

    datasets, sources = {}, {}
    for split, expected in [('train', 812), ('validation', 112)]:
        source = DATA / f'm3cot_math_cot_v2_{split}.json'
        records = json.loads(source.read_text())
        if len(records) != expected or any(r['split'] != split for r in records):
            raise ValueError(f'{source} 的样本数或原始划分发生变化，请重新审计')
        rows = []
        for record in records:
            # 只复制 user，绝不把原始 assistant 的 rationale 放进在线生成输入。
            user = copy.deepcopy(record['messages'][0])
            if user['role'] != 'user' or user['content'].count('<image>') != len(record['images']):
                raise ValueError(f'图文结构异常：{record["id"]}')
            if record['answer'] not in [chr(65 + i) for i in range(len(record['choices']))]:
                raise ValueError(f'答案不是有效外层选项：{record["id"]}')
            for image in record['images']:
                with Image.open(image) as picture:
                    picture.verify()  # 只读检查，不改图片或压缩质量。
            rows.append(dict(messages=[user], images=record['images'], solution=record['answer'],
                             sample_id=record['id'], source_split=split, topic=record['topic'],
                             source_file=record['original_file'], source_row=record['row_index']))
        if len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError(f'{split} 有重复 ID')
        datasets[split] = rows
        sources[str(source)] = sha256(source)
    if {r['sample_id'] for r in datasets['train']} & {r['sample_id'] for r in datasets['validation']}:
        raise ValueError('Train/Validation ID 重叠')
    if limit is not None:
        if not 1 <= limit <= 812:
            raise ValueError('--max-train-samples 必须在 1～812 之间')
        # 按题型轮流抽取，避免小规模实验只含文件开头的一类题。
        rng = random.Random(seed)
        pools = {}
        for topic in sorted({r['topic'] for r in datasets['train']}):
            pool = [r for r in datasets['train'] if r['topic'] == topic]
            rng.shuffle(pool)
            pools[topic] = pool
        selected = []
        while len(selected) < limit:
            for pool in pools.values():
                if pool and len(selected) < limit:
                    selected.append(pool.pop())
        datasets['train'] = selected
    for split, rows in datasets.items():
        path = run / f'{split}.jsonl'
        with path.open('w') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = dict(source_sha256=sources,
                   counts={s: len(rows) for s, rows in datasets.items()},
                   ids={s: [r['sample_id'] for r in rows] for s, rows in datasets.items()},
                   topics={s: dict(Counter(r['topic'] for r in rows)) for s, rows in datasets.items()})
    save_json(run / 'data_manifest.json', summary)
    return datasets


def preflight(args, rows, run):
    """用实际 ms-swift 处理器在 CPU 检查全部图文长度，不加载基础模型权重。"""
    from src.visualmath.rewards.ms_swift_plugin import choice_reward

    tests = [('推理\nFINAL_ANSWER: C', 1.), ('FINAL_ANSWER: A', 0.), ('C', 0.),
             ('FINAL_ANSWER: C\n还有解释', 0.), ('<answer>C</answer>', 0.)]
    if [choice_reward(text, 'C') for text, _ in tests] != [gold for _, gold in tests]:
        raise ValueError('严格奖励检查失败')
    _, processor = args.get_model_processor(load_model=False)
    template = args.get_template(processor)
    template.max_length = None  # 先测真实长度，再自行报错；不能在检查时已经被 left 截短。
    lengths = {}
    with template.generate_context():
        for split, examples in rows.items():
            lengths[split] = []
            for row in examples:
                encoded = template.encode(copy.deepcopy(row))
                length = len(encoded['input_ids'])
                # 给完整回答留足预算；不静默丢题，也不让左截断吞掉图片/条件。
                if length + args.max_completion_length > args.max_length:
                    raise ValueError(f'{row["sample_id"]}: Prompt={length} + 输出={args.max_completion_length}'
                                     f' > 总长度={args.max_length}；请调大 max_length 后重跑')
                lengths[split].append(length)
    save_json(run / 'preflight.json', dict(reward_tests_passed=True,
              prompt_lengths={s: dict(min=min(v), max=max(v), mean=sum(v)/len(v)) for s,v in lengths.items()}))
    print('CPU 图文/奖励检查通过：', {s: max(v) for s, v in lengths.items()}, flush=True)


def run_training(args, run):
    """交给官方 Pipeline 调度训练；只补充权重精度检查和本项目的可审计日志。"""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from swift.pipelines.train.rlhf import SwiftRLHF
    from transformers import TrainerCallback
    from src.visualmath.rewards.ms_swift_plugin import choice_reward
    from src.visualmath.eval.baseline import CHOICE, extract_final_answer

    class VisualMathRLHF(SwiftRLHF):
        """保留 ms-swift 的正式训练循环，不重写 GRPO Loss、采样或梯度累积。"""

        def _get_dataset(self):
            """核对官方加载器未丢题或丢奖励字段，且没有把 solution 映射为 assistant。"""
            datasets = super()._get_dataset()
            for split, dataset in zip(['train', 'validation'], datasets):
                if dataset is None:
                    continue
                path = args.dataset[0] if split == 'train' else args.val_dataset[0]
                expected = [json.loads(s) for s in Path(path).read_text().splitlines()]
                indexed = {r['sample_id']: r for r in expected}
                if len(dataset) != len(expected):
                    raise ValueError(f'{split} 被官方加载器过滤，请检查注册格式')
                for row in dataset:
                    original = indexed[row['sample_id']]
                    if (row['messages'] != original['messages'] or row['solution'] != original['solution']
                            or row['source_split'] != split):
                        raise ValueError(f'加载后输入/奖励/划分改变：{row["sample_id"]}')
                    if 'reward_labels' in original and row.get('reward_labels') != original['reward_labels']:
                        raise ValueError(f'审核标签在官方加载中改变/丢失：{row["sample_id"]}')
            return datasets

        @classmethod
        def prepare_model(cls, args, model, **kwargs):
            """继续 B 的语言 LoRA；两份 adapter 均以 FP32 从文件重新加载，消除精度路径差异。"""
            model = super().prepare_model(args, model, **kwargs)
            for name, parameter in model.named_parameters():
                if '.lora_' in name:
                    parameter.data = parameter.data.float()
            policy_path = args.resume_from_checkpoint or args.adapters[0]
            for name, path in [('default', policy_path), ('ref_adapter', args.ref_adapters[0])]:
                state = load_file(str(Path(path) / 'adapter_model.safetensors'), device='cpu')
                result = set_peft_model_state_dict(model, state, adapter_name=name)
                if result.unexpected_keys:
                    raise ValueError(f'{name} 权重无法正确接入：{result.unexpected_keys}')
            model.set_adapter('default')
            return model

        def train(self, trainer):
            """正式 train 前检查冻结范围；结束后保存可直接接原始 4B 的策略 adapter。"""
            model = trainer.model
            model.set_adapter('default')
            policy = {n:p for n,p in model.named_parameters() if '.lora_' in n and '.default.' in n}
            reference = {n:p for n,p in model.named_parameters() if '.lora_' in n and '.ref_adapter.' in n}
            if not policy or len(policy) != len(reference) or trainer.ref_adapter_name != 'ref_adapter':
                raise ValueError('策略/参考 adapter 结构不正确')
            for name, parameter in model.named_parameters():
                if parameter.requires_grad != (name in policy):
                    raise ValueError(f'可训练范围错误：{name}')
            for name,p in policy.items():
                if '.language_model.layers.' not in name:
                    raise ValueError(f'意外训练了视觉/其他模块：{name}')
                if not args.resume_from_checkpoint and not torch.equal(p, reference[name.replace('.default.', '.ref_adapter.')]):
                    raise ValueError(f'策略和参考起点不同：{name}')
            reference_before = {n:p.detach().cpu().clone() for n,p in reference.items()}
            policy_before = {n:p.detach().cpu().clone() for n,p in policy.items()}
            base_name, base_weight = next((n,p) for n,p in model.named_parameters() if n.endswith('q_proj.base_layer.weight'))
            base_before = base_weight.detach().cpu().clone()
            save_json(run / 'parameter_audit.json', dict(policy_params=sum(p.numel() for p in policy.values()),
                      reference_params=sum(p.numel() for p in reference.values()),
                      lora_rank=model.peft_config['default'].r,
                      lora_alpha=model.peft_config['default'].lora_alpha,
                      lora_dropout=model.peft_config['default'].lora_dropout,
                      policy_dtype='float32', reference_dtype='float32',
                      vision_and_base_frozen=True, checked_base_tensor=base_name))

            # 包装日志钩子，只观察正式管线结果；不修改回答、奖励、Advantage 或 Loss。
            original_log = trainer._log_rollout

            def log_rollout(samples):
                """记录框架实际加权奖励及各分项，避免辅助惩罚被误当成正确率。"""
                original_log(samples)
                # 单进程下矩阵行与 samples 一致；直接观察框架用于 Advantage 的真实奖励。
                matrix = trainer._rewards_per_func.detach().float().cpu()
                weights = trainer.reward_weights.detach().float().cpu()
                names = trainer.reward_func_names
                if matrix.shape != (len(samples), len(names)) or not torch.isfinite(matrix).all():
                    raise ValueError('奖励矩阵的形状或数值异常')
                totals = (matrix * weights[None,:]).sum(-1)
                groups, answer_groups = {}, {}
                for i, sample in enumerate(samples):
                    text = sample.messages[-1]['content']
                    ids = sample.response_token_ids
                    ids = [t for turn in ids for t in turn] if ids and isinstance(ids[0], list) else list(ids)
                    answer_reward = choice_reward(text, sample.extra['solution'])
                    components = {name: float(matrix[i,j]) for j,name in enumerate(names)}
                    if components.get('VisualMathChoiceReward') != answer_reward:
                        raise ValueError('奖励矩阵与严格答案判分不一致')
                    reward = float(totals[i])
                    answer = extract_final_answer(text)
                    match = CHOICE.fullmatch(answer) if answer is not None else None
                    groups.setdefault(sample.prompt_id, []).append(reward)
                    answer_groups.setdefault(sample.prompt_id, []).append(answer_reward)
                    diagnostic = {}
                    if 'reward_labels' in sample.extra:
                        from src.visualmath.rewards.structured import assess
                        diagnostic = assess(text, sample.extra['reward_labels'])
                    loop_diagnostic = {}
                    if 'VisualMathLoopPenalty' in components:
                        from src.visualmath.rewards.loop_detection import loop_metrics
                        loop_diagnostic = loop_metrics(text, ids)
                        if abs(components['VisualMathLoopPenalty'] + loop_diagnostic['p_loop']) > 1e-6:
                            raise ValueError('循环奖励矩阵与真实Token/文本诊断不一致')
                    if 'VisualMathGuardedLoop8' in components:
                        from src.visualmath.rewards.cpv_online import guarded_loop8
                        loop_diagnostic = guarded_loop8(text, ids)
                        if abs(components['VisualMathGuardedLoop8'] + loop_diagnostic['p_guarded']) > 1e-6:
                            raise ValueError('8词循环奖励与真实Token诊断不一致')
                    append_jsonl(run / 'rollouts.jsonl', dict(step=trainer.state.global_step,
                        mode='train' if model.training else 'validation',
                        sample_id=sample.extra['sample_id'], prompt_id=sample.prompt_id,
                        source_split=sample.extra['source_split'], output=text,
                        token_ids=ids, generated_tokens=len(ids), finish_reason=sample.finish_reason,
                        is_truncated=sample.is_truncated,
                        eos_seen=trainer.processing_class.eos_token_id in ids,
                        extracted_answer=match.group(1).upper() if match else None,
                        gold=sample.extra['solution'], reward=reward, answer_reward=answer_reward,
                        reward_components=components,
                        structured_diagnostics=diagnostic,
                        loop_diagnostics=loop_diagnostic,
                        reward_weights={name:float(weights[j]) for j,name in enumerate(names)},
                        advantage=float(sample.advantages)))
                append_jsonl(run / 'rollout_groups.jsonl', dict(step=trainer.state.global_step,
                    mode='train' if model.training else 'validation', groups=len(groups),
                    zero_variance_groups=sum(len(set(v)) == 1 for v in groups.values()),
                    answer_zero_variance_groups=sum(len(set(v)) == 1 for v in answer_groups.values())))

            trainer._log_rollout = log_rollout

            # 观察上游Loss真正使用并返回的Mask，不修改Loss或其输入。
            if hasattr(trainer, '_compute_loss_and_metrics'):
                original_loss = trainer._compute_loss_and_metrics

                def audited_loss(model, model_inputs, grpo_batch, policy_loss_scale=1.0):
                    """记录上游返回的真实Mask，并与当前参数应有的Mask比较。"""
                    raw_mask = grpo_batch.completion_mask
                    effective = raw_mask & ~grpo_batch.truncated_mask.unsqueeze(-1) if trainer.overlong_filter else raw_mask
                    loss, metrics = original_loss(model, model_inputs, grpo_batch, policy_loss_scale)
                    actual = metrics['completion_mask']
                    if not torch.equal(actual, effective):
                        raise ValueError('上游实际Loss Mask与本次声明的overlong_filter策略不一致')
                    if not torch.isfinite(loss.detach()).all():
                        raise ValueError('上游GRPO Loss出现NaN/Inf，停止本次训练')
                    append_jsonl(run / 'loss_mask_audit.jsonl', dict(step=trainer.state.global_step,
                        completion_tokens=raw_mask.sum(-1).detach().cpu().tolist(),
                        truncated=grpo_batch.truncated_mask.detach().cpu().tolist(),
                        effective_loss_tokens=actual.sum(-1).detach().cpu().tolist(),
                        overlong_filter=trainer.overlong_filter,
                        mask_source='actual upstream _compute_loss_and_metrics returned completion_mask'))
                    return loss, metrics

                trainer._compute_loss_and_metrics = audited_loss

            class Progress(TrainerCallback):
                """记录 step、训练指标、显存和冻结检查；不介入优化器更新。"""

                def on_train_begin(self, training_args, state, control, **kwargs):
                    """优化器此时已建立，检查参考 adapter 和基础参数没有进入它。"""
                    optimizer_ids = {id(p) for group in trainer.optimizer.param_groups for p in group['params']}
                    if optimizer_ids != {id(p) for p in policy.values()}:
                        raise ValueError('优化器的参数范围不符合语言策略 LoRA')
                    if trainer.overlong_filter != args.overlong_filter:
                        raise ValueError('训练器未采用配置声明的overlong_filter')

                def on_log(self, training_args, state, control, logs=None, **kwargs):
                    """每次官方日志事件写入结构化记录；采样奖励不等于贪婪测评准确率。"""
                    metrics = dict(logs or {})
                    if 'grad_norm' in metrics and not torch.isfinite(torch.tensor(metrics['grad_norm'])):
                        raise ValueError('梯度范数出现NaN/Inf，停止训练')
                    metrics.update(step=state.global_step, epoch=state.epoch)
                    if torch.cuda.is_available():
                        metrics['peak_vram_gib'] = torch.cuda.max_memory_allocated()/1024**3
                    append_jsonl(run / 'metrics.jsonl', metrics)
                    save_json(run / 'status.json', dict(status='running', step=state.global_step,
                              max_steps=state.max_steps, latest_metrics=metrics, output_dir=args.output_dir))

                def on_step_end(self, training_args, state, control, **kwargs):
                    """检查参考仍冻结；同分组允许继续，但不会人为制造正奖励。"""
                    if any(p.requires_grad or p.grad is not None for p in reference.values()):
                        raise ValueError('参考 adapter 出现梯度')

            trainer.add_callback(Progress())
            result = super().train(trainer)  # 正式采样器、调度器、验证、检查点及 optimizer.step 均在这里。
            if not all(torch.equal(p.detach().cpu(), reference_before[n]) for n,p in reference.items()):
                raise ValueError('参考权重被更新')
            if not torch.equal(base_weight.detach().cpu(), base_before):
                raise ValueError('冻结基础权重被更新')
            changed = sum(not torch.equal(p.detach().cpu(), policy_before[n]) for n,p in policy.items())
            if not all(torch.isfinite(p.detach()).all() for p in policy.values()):
                raise ValueError('策略LoRA权重出现NaN/Inf')
            trainer.save_model(str(Path(args.output_dir) / 'final_adapter'))
            save_json(run / 'status.json', dict(status='completed', step=trainer.state.global_step,
                      changed_policy_tensors=changed, reference_unchanged=True, base_weight_unchanged=True,
                      policy_weights_finite=True,
                      output_dir=args.output_dir, final_adapter=str(Path(args.output_dir)/'final_adapter')))
            return result

    return VisualMathRLHF(args).main()


def main():
    """建立独立 run、准备数据与配置；用户明确运行本文件时才启动正式训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/visualmath/grpo/m3cot_b_r16.json')
    parser.add_argument('--gpu', default='3', help='单张物理 GPU 编号，当前项目可选 2 或 3')
    parser.add_argument('--run-name', default='m3cot_b_grpo_'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--max-train-samples', type=int, help='可选小规模 Pilot；不传即完整 812 条')
    parser.add_argument('--max-steps', type=int, help='优先于 epoch，例如 3 步短检查')
    parser.add_argument('--save-steps', type=int, help='覆盖检查点间隔，用于断点验收')
    parser.add_argument('--skip-validation', action='store_true', help='仅短检查可跳过；正式实验默认 epoch 验证')
    parser.add_argument('--prepare-only', action='store_true', help='CPU 检查数据、奖励和模板，不加载模型或训练')
    parser.add_argument('--resume-from-checkpoint', type=Path, help='旧 run 的 checkpoint-N；在新输出目录恢复，参考仍是 SFT B')
    cli = parser.parse_args()
    if not re.fullmatch(r'[0-9]+', cli.gpu) or not re.fullmatch(r'[A-Za-z0-9_.-]+', cli.run_name) or cli.run_name in {'.','..'}:
        parser.error('gpu 必须是单卡整数编号；run-name 只能含字母、数字、点、下划线和短横线')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('本入口只支持单进程单卡，请不要用 torchrun 启动')
    # 必须先设置，再导入 torch/swift；不会改变别的进程或既有环境。
    os.environ.update(CUDA_VISIBLE_DEVICES='' if cli.prepare_only else cli.gpu,
                      VLLM_PLUGINS='lora_filesystem_resolver', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', IMAGE_MAX_TOKEN_NUM='576', IMAGE_MIN_TOKEN_NUM='1',
                      MPLCONFIGDIR='/tmp/matplotlib-visualmath-grpo',
                      HF_HOME=str(ROOT/'.cache/huggingface'),
                      HF_DATASETS_CACHE=str(ROOT/'.cache/huggingface/datasets'),
                      MODELSCOPE_CACHE=str(ROOT/'.cache/modelscope'))
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    run = ROOT / 'results/visualmath/grpo' / cli.run_name
    output = ROOT / 'models/adapters/visualmath/grpo' / cli.run_name
    if run.exists() or output.exists():
        raise FileExistsError('run-name 已使用，请换名称；拒绝覆盖既有结果')
    run.mkdir(parents=True)
    try:
        config = json.loads(cli.config.read_text())
        config['model'] = str(ROOT / config['model'])
        for key in ['adapters', 'ref_adapters']:
            config[key] = [str(ROOT / path) for path in config[key]]
        if 'external_plugins' in config:
            config['external_plugins'] = [str(ROOT / path) for path in config['external_plugins']]
        if cli.max_steps is not None:
            if cli.max_steps < 1:
                raise ValueError('--max-steps 必须大于 0')
            config['max_steps'] = cli.max_steps
        if cli.save_steps is not None:
            if cli.save_steps < 1:
                raise ValueError('--save-steps 必须大于 0')
            config['save_steps'] = cli.save_steps
        if cli.skip_validation:
            config['eval_strategy'] = 'no'
        cpv_protocol = None
        if 'visualmath_guarded_loop8' in config['reward_funcs']:
            from src.visualmath.rewards import cpv_online
            source_files = [Path(cpv_online.__file__), ROOT/'src/visualmath/rewards/cpv_online_plugin.py',
                            ROOT/'src/visualmath/rewards/loop_detection.py']
            if 'visualmath_online_vision' in config['reward_funcs']:
                cpv_online.read_facts()
                cpv_online.author_prompt()
                source_files += [cpv_online.FACTS, cpv_online.OFFLINE_MANIFEST, cpv_online.AUTHOR_SOURCE,
                                 cpv_online.JUDGE_MODEL/'download_manifest.json']
            cpv_protocol = {str(path.relative_to(ROOT)): sha256(path) for path in source_files}
        if cli.resume_from_checkpoint:
            checkpoint = cli.resume_from_checkpoint.resolve()
            for filename in ['adapter_model.safetensors','trainer_state.json','optimizer.pt','scheduler.pt']:
                if not (checkpoint / filename).is_file():
                    raise ValueError(f'不是可恢复的完整检查点：缺 {filename}')
            config['resume_from_checkpoint'] = str(checkpoint)
        rows = prepare_data(run, cli.max_train_samples, config['seed'])
        if cli.resume_from_checkpoint:
            # 恢复优化器/采样进度时，题目集合、顺序和关键算法配置必须与旧 run 相同。
            previous = ROOT/'results/visualmath/grpo'/cli.resume_from_checkpoint.resolve().parent.name
            old_data = json.loads((previous/'data_manifest.json').read_text())
            old_config = json.loads((previous/'resolved_config.json').read_text())
            if cpv_protocol is not None:
                if cpv_protocol != json.loads((previous/'run_manifest.json').read_text())['cpv_protocol']:
                    raise ValueError('续训的循环、事实或裁判版本发生变化')
                if not (checkpoint/'rng_state.pth').is_file():
                    raise ValueError('续训检查点缺少随机数状态')
            if old_data['ids'] != {s:[r['sample_id'] for r in v] for s,v in rows.items()}:
                raise ValueError('恢复时数据 ID/顺序不同，请沿用原 seed 和 max-train-samples')
            if old_data['source_sha256'] != json.loads((run/'data_manifest.json').read_text())['source_sha256']:
                raise ValueError('原始派生数据已修改，不能直接恢复优化器进度')
            keys = ['model','adapters','ref_adapters','seed','data_seed','num_generations',
                    'generation_batch_size','gradient_accumulation_steps','per_device_train_batch_size',
                    'max_completion_length','max_length','learning_rate','beta','epsilon',
                    'temperature','top_p','top_k','loss_type','scale_rewards','overlong_filter',
                    'reward_funcs','reward_weights','repetition_n_grams','repetition_max_penalty','external_plugins']
            changed = [k for k in keys if config.get(k) != old_config.get(k)]
            if changed:
                raise ValueError(f'恢复时关键参数变化：{changed}；改算法请新开实验')
        config.update(dataset=[str(run/'train.jsonl')],
                      val_dataset=[] if cli.skip_validation else [str(run/'validation.jsonl')],
                      output_dir=str(run/'args_check') if cli.prepare_only else str(output),
                      use_cpu=cli.prepare_only)
        if cli.prepare_only:
            config['torch_dtype'] = 'float32'  # 只检查参数与 CPU 模板，不是实际训练精度。
        save_json(run / 'resolved_config.json', config)
        from swift.arguments import RLHFArguments
        import src.visualmath.rewards.ms_swift_plugin  # noqa: F401；本进程注册奖励，不修改框架文件。
        if version('trl') != '0.29.1' or version('peft') != '0.17.1':
            raise RuntimeError('请使用项目 envs/vlm-rl，不要临时升级其他环境')
        args = RLHFArguments(**config)
        if args.use_vllm or args.beta <= 0 or args.num_generations < 2:
            raise ValueError('此入口仅验收了非 vLLM、正 KL beta、G>=2 的标准 GRPO')
        preflight(args, rows, run)
        manifest = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), gpu=cli.gpu,
                        versions={p:version(p) for p in ['torch','transformers','trl','peft','ms-swift']},
                        reference=str(args.ref_adapters[0]), prepare_only=cli.prepare_only,
                        image_max_pixels=589824, image_min_pixels=1024,
                        evaluation=('native stochastic validation disabled; separate fixed greedy validation; no Test read'
                                    if cli.skip_validation else 'Validation stochastic group reward; not greedy accuracy; no Test read'),
                        source_manifest=json.loads((ROOT/'manifests/visualmath_sources.json').read_text())['repos'][0],
                        sha256={str(path):sha256(path) for path in [Path(__file__),cli.config,
                            ROOT/'src/visualmath/rewards/ms_swift_plugin.py',
                            ROOT/'repos/ms-swift/swift/pipelines/train/rlhf.py',
                            ROOT/'repos/ms-swift/swift/rlhf_trainers/grpo_trainer.py',
                            ROOT/'repos/ms-swift/swift/rl_core/advantage.py',
                            Path(args.adapters[0])/'adapter_model.safetensors',
                            Path(args.ref_adapters[0])/'adapter_model.safetensors']})
        save_json(run / 'run_manifest.json', manifest)
        if cpv_protocol is not None:
            manifest['cpv_protocol'] = cpv_protocol
            save_json(run / 'run_manifest.json', manifest)
        if args.external_plugins:
            manifest['external_plugins_sha256'] = {str(p):sha256(p) for p in args.external_plugins}
            save_json(run / 'run_manifest.json', manifest)
        if 'visualmath_loop_penalty' in args.reward_funcs:
            from src.visualmath.rewards.loop_detection import DETECTOR_CONFIG
            manifest['loop_detector'] = DETECTOR_CONFIG
            manifest['loop_detector_sha256'] = sha256(ROOT/'src/visualmath/rewards/loop_detection.py')
            manifest['overlong_filter'] = args.overlong_filter
            save_json(run/'run_manifest.json', manifest)
        if cli.prepare_only:
            save_json(run / 'status.json', dict(status='prepared_only', model_loaded=False, training_started=False))
            print('准备检查完成，未训练。记录：', run)
            return
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('训练需要可用的单张 CUDA 卡；请检查 --gpu 与运行权限')
        print(f'物理 GPU {cli.gpu} → cuda:0：{torch.cuda.get_device_name(0)}，'
              f'空闲 {torch.cuda.mem_get_info()[0]/1024**3:.2f} GiB')
        torch.cuda.reset_peak_memory_stats()
        print('Train/Validation：', {s:len(v) for s,v in rows.items()}, '\n日志：',run,'\n权重：',output,flush=True)
        started = time.perf_counter()
        run_training(args, run)
        print(f'训练结束，用时 {(time.perf_counter()-started)/3600:.2f} 小时；状态：{run}/status.json')
    except BaseException:
        (run/'error.log').write_text(traceback.format_exc())
        save_json(run/'status.json', dict(status='interrupted_or_failed', error_log=str(run/'error.log')))
        raise


if __name__ == '__main__':
    main()
