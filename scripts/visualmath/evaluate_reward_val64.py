#!/usr/bin/env python3
"""串行调用LlamaFactory评测SFT B/旧A/旧B的64Val；不训练，不使用Test。

prepare先固定输入、权重哈希和配置；execute只执行这份快照。
评分沿用旧外层/内层/事实规则，另汇总旧32、新32、共同成功解析子集与翻转题。
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets/manifests/visualmath/reward_v3/expanded_256_64_20261104'
OLD = ROOT / 'datasets/manifests/visualmath/reward_v3/expanded'
EVAL = ROOT / 'results/visualmath/grpo/eval'
MODELS = {
    'sft_b': 'models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16',
    'inner_a': 'models/adapters/visualmath/grpo/reward_v3_a_inner_20261104/final_adapter',
    'visual_b': 'models/adapters/visualmath/grpo/reward_v3_b_visual_20261104/final_adapter',
}
LABELS = {'sft_b': 'SFT B起点', 'inner_a': '旧A：内层奖励', 'visual_b': '旧B：内层＋视觉奖励'}
sys.path.insert(0, str(ROOT))


def now():
    """状态时间统一为北京时间。"""
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def digest(path):
    """流式计算SHA256，避免把权重整个读入内存。"""
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read_rows(path):
    """读取逐题JSONL，不静默跳过损坏行。"""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    """原子保存状态或汇总，防止读取到半个JSON。"""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def jsonl(path, rows):
    """保存带明确样本ID的逐题输出。"""
    Path(path).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def environment(gpu=''):
    """固定本地LF环境；只对子进程设变量，不修改用户终端或旧环境。"""
    env = os.environ.copy()
    for key in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT', 'FORCE_TORCHRUN']:
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HOME=str(ROOT / '.cache/huggingface'), TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               PYTHONPATH=str(ROOT / 'repos/LlamaFactory/src'),
               MPLCONFIGDIR='/tmp/matplotlib-visualmath-eval64')
    return env


def prepare(directory, gpu):
    """只创建独立快照与配置，不占GPU、不加载模型权重。"""
    directory.mkdir(parents=True, exist_ok=False)
    inputs = directory / 'inputs'
    inputs.mkdir()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    names = ['validation.jsonl', 'validation_lf.jsonl', 'validation_annotations.jsonl',
             'dataset_info.json', 'validation_ids.json', 'manifest.json']
    for name in names:
        if name in manifest['output_sha256']:
            assert digest(DATA / name) == manifest['output_sha256'][name], name
        shutil.copy2(DATA / name, inputs / name)
    rows = read_rows(inputs / 'validation.jsonl')
    lf = read_rows(inputs / 'validation_lf.jsonl')
    assert len(rows) == len(lf) == 64
    assert [r['sample_id'] for r in rows] == [r['id'] for r in lf]
    old = {r['sample_id']: r for r in read_rows(OLD / 'validation.jsonl')}
    old_lf = {r['id']: r for r in read_rows(OLD / 'validation_lf.jsonl')}
    current = {r['sample_id']: r for r in rows}
    current_lf = {r['id']: r for r in lf}
    assert len(current) == 64 and len(old) == 32
    assert all(current[k] == row for k, row in old.items()), '旧32题发生变化'
    assert all(current_lf[k] == row for k, row in old_lf.items())
    # 本次完整重跑64题，旧预测不混入；仍保存旧/新增分组，检查扩展后表现。
    write(inputs / 'previous32_ids.json', sorted(old))
    from src.visualmath.rewards.structured import assess
    images = {}
    for row in rows:
        label = json.loads(row['reward_labels'])
        assert row['source_split'] == label['split'] == 'validation'
        assert row['sample_id'] == label['sample_id']
        assert label['outer_gold'] == row['solution']
        assert not label.get('scoring_review'), '该Val有未解决的判分类型问题'
        assert label.get('math_answer_type') != 'base_n_string'
        assert len(row['messages']) == 1 and row['messages'][0]['role'] == 'user'
        assert digest(row['images'][0]) == label['image_sha256']
        images[row['images'][0]] = label['image_sha256']
        text = 'VISUAL_FACTS: ' + json.dumps({f['key']: f['value'] for f in label['visual_facts']})
        text += '\nMATH_ANSWER: ' + label['math_gold'] + '\nIMAGE_CHOICE: ' + (label['image_choice_gold'] or 'NA')
        score = assess(text, label)
        assert score['inner_reward'] == score['visual_reward'] == 1
    base = yaml.safe_load((ROOT / 'configs/visualmath/inference/llamafactory_reward_v3_sft_b_val32_p2.yaml').read_text())
    base.update(dataset_dir=str(inputs), eval_dataset='reward_v3_256_validation', max_samples=64)
    assert base['do_train'] is False and base['do_predict'] is True and base['do_sample'] is False
    assert base['max_new_tokens'] == base['cutoff_len'] == 4096
    weights = {}
    for key, adapter in MODELS.items():
        model_dir = directory / key
        model_dir.mkdir()
        for filename in ['adapter_config.json', 'adapter_model.safetensors']:
            path = ROOT / adapter / filename
            assert path.is_file() and path.stat().st_size > 0
            weights[str(path)] = digest(path)
        config = dict(base, adapter_name_or_path=str(ROOT / adapter), output_dir=str(model_dir))
        (model_dir / 'evaluation_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    snapshot = directory / 'source_snapshot'
    snapshot.mkdir()
    sources = ['scripts/visualmath/evaluate_reward_val64.py', 'src/visualmath/rewards/structured.py',
               'src/visualmath/eval/baseline.py', 'repos/LlamaFactory/src/train.py',
               'repos/LlamaFactory/src/llamafactory/data/template.py',
               'repos/LlamaFactory/src/llamafactory/data/mm_plugin.py',
               'repos/LlamaFactory/src/llamafactory/train/sft/workflow.py',
               'repos/LlamaFactory/src/llamafactory/train/sft/trainer.py']
    for filename in sources:
        target = snapshot / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / filename, target)
    lf_revision = subprocess.check_output(['git', '-C', str(ROOT / 'repos/LlamaFactory'), 'rev-parse', 'HEAD'], text=True).strip()
    write(directory / 'manifest.json', dict(created_at=now(), gpu=gpu, sequence=list(MODELS),
        counts={'validation': 64, 'previous32': 32, 'additional32': 32},
        input_sha256={p.name: digest(p) for p in inputs.iterdir() if p.is_file()},
        weight_sha256=weights, image_sha256=images,
        code_sha256={filename: digest(ROOT / filename) for filename in sources},
        config_sha256={key: digest(directory / key / 'evaluation_config.yaml') for key in MODELS},
        llamafactory_revision=lf_revision, old32_inputs_unchanged=True, old_predictions_reused=False,
        no_training=True, no_test_read=True, scorer='frozen existing reward-v3 p2 rules',
        scoring_limit='Val无二进制类型；矩阵/区间/文本等仍按旧规范化与显式别名，未扩宽判题。',
        protocol='LlamaFactory; qwen3_vl_nothink; greedy4096; cutoff4096; batch4; image589824/1024; seed42'))
    write(directory / 'status.json', dict(stage='prepared', at=now(), gpu=gpu, completed_models=[]))


def preflight_cpu(config_path, output):
    """在LF环境只加载真实模板/图像处理器，检查64题输入及参考答案均不会被cutoff截去。"""
    from importlib.metadata import version
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.processor_utils import infer_seqlen
    config = yaml.safe_load(config_path.read_text())
    config.update(use_cpu=True, bf16=False, preprocessing_num_workers=1)
    model_args, data_args, *_ = get_train_args(config)
    module = load_tokenizer(model_args)
    tokenizer, processor = module['tokenizer'], module['processor']
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    rows = read_rows(Path(config['dataset_dir']) / 'validation_lf.jsonl')
    lengths = []
    for row in rows:
        messages = template.mm_plugin.process_messages(copy.deepcopy(row['messages']), row['images'], [], [], processor)
        ids, labels = template.encode_oneturn(tokenizer, messages)
        if template.efficient_eos:
            labels += [tokenizer.eos_token_id]
        ids, _ = template.mm_plugin.process_token_ids(ids, None, row['images'], [], [], tokenizer, processor)
        source, target = infer_seqlen(len(ids), len(labels), data_args.cutoff_len)
        assert source == len(ids), (row['id'], '输入会被截短', len(ids), source)
        assert target == len(labels), (row['id'], '参考答案会被截短', len(labels), target)
        lengths.append(dict(sample_id=row['id'], prompt_tokens=len(ids), reference_tokens=len(labels)))
    assert len(lengths) == 64
    write(output, dict(status='passed', n=64, max_prompt_tokens=max(r['prompt_tokens'] for r in lengths),
        max_prompt_plus_reference_tokens=max(r['prompt_tokens'] + r['reference_tokens'] for r in lengths),
        cutoff_len=4096, no_input_or_reference_truncation=True, lengths=lengths,
        versions={p: version(p) for p in ['torch', 'transformers', 'peft', 'llamafactory']},
        note='仅模板/处理器CPU预检；没有加载语言模型，没有生成或训练。'))


def frozen_check(directory, include_weights=False):
    """每个模型开始前复核冻结输入与代码；不允许中途换评分规则。"""
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name, expected in manifest['input_sha256'].items():
        assert digest(directory / 'inputs' / name) == expected, name
    for name, expected in manifest['code_sha256'].items():
        assert digest(ROOT / name) == expected, '执行期间源码改变：' + name
    for key, expected in manifest['config_sha256'].items():
        assert digest(directory / key / 'evaluation_config.yaml') == expected
    for path, expected in manifest['image_sha256'].items():
        assert digest(path) == expected
    if include_weights:
        for name, expected in manifest['weight_sha256'].items():
            assert digest(name) == expected, '权重改变：' + name


def wait_free_gpu(gpu, directory, completed):
    """每个模型加载前检查物理卡；若被占用则等待，不去抢训练卡。"""
    while True:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                                          '--format=csv,noheader,nounits'], text=True, timeout=15)
        values = [line.split(',') for line in output.splitlines()]
        row = next((r for r in values if int(r[0]) == gpu), None)
        if row is None:
            raise ValueError('找不到物理GPU')
        row = [v.strip() for v in row]
        if int(row[2]) < 512 and int(row[3]) == 0:
            return row[1]
        write(directory / 'status.json', dict(stage='waiting_for_free_gpu', at=now(), gpu=gpu,
            observed_memory_mib=row[2], observed_utilization=row[3], completed_models=completed))
        time.sleep(60)


def summarize(rows):
    """分母包含所有题；另报解析率，不能通过丢弃失败样本抬高正确率。"""
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), correct=sum(r['outer_correct'] for r in rows),
        accuracy=statistics.mean(r['outer_correct'] for r in rows),
        outer_parse_rate=statistics.mean(r['predicted_choice'] is not None for r in rows),
        math_correct_rate=statistics.mean(r['math_correct'] for r in rows),
        inner_reward_mean=statistics.mean(r['inner_reward'] for r in rows),
        visual_reward_mean=statistics.mean(r['visual_reward'] for r in rows),
        facts_parse_rate=statistics.mean(r['facts_parsed'] for r in rows),
        math_parse_rate=statistics.mean(r['math_parsed'] for r in rows))


def score(directory, key):
    """严格按LF非shuffle顺序评分64题，保存每题结果及旧/新增分组。"""
    from src.visualmath.eval.baseline import CHOICE, extract_final_answer
    from src.visualmath.rewards.structured import assess
    rows = read_rows(directory / 'inputs/validation.jsonl')
    predictions = read_rows(directory / key / 'generated_predictions.jsonl')
    previous = set(json.loads((directory / 'inputs/previous32_ids.json').read_text()))
    assert len(rows) == len(predictions) == 64
    scored = []
    for row, prediction in zip(rows, predictions):
        label = json.loads(row['reward_labels'])
        assert extract_final_answer(prediction['label']) == row['solution'], row['sample_id']
        decoded = ''.join(prediction['prompt'].split())
        # 问题槽、完整正文及图像Token都要存在，不能只按参考字母猜题目顺序。
        prompt = row['messages'][0]['content']
        body = prompt[prompt.index('Question:\n') + len('Question:\n'):].split('\n\nAdditional image-reading checks')[0]
        assert ''.join(body.split()) in decoded, row['sample_id']
        assert '<|image_pad|>' in prediction['prompt'], row['sample_id']
        for fact in label['visual_facts']:
            assert ''.join(fact['query'].split()) in decoded
        text = prediction['predict']
        final = extract_final_answer(text)
        match = CHOICE.fullmatch(final) if final else None
        choice = match.group(1).upper() if match else None
        scored.append(dict(sample_id=row['sample_id'], topic=row['topic'], gold=row['solution'],
            group='previous32' if row['sample_id'] in previous else 'additional32',
            predicted_choice=choice, outer_correct=choice == row['solution'], output=text, **assess(text, label)))
    summary = dict(all64=summarize(scored),
        previous32=summarize([r for r in scored if r['group'] == 'previous32']),
        additional32=summarize([r for r in scored if r['group'] == 'additional32']),
        by_topic={topic: summarize([r for r in scored if r['topic'] == topic]) for topic in sorted({r['topic'] for r in scored})},
        note='无真实EOS/finish_reason，评测截断率未知；解析失败计入总分母；不是Test成绩。')
    jsonl(directory / key / 'scored_predictions.jsonl', scored)
    write(directory / key / 'reward_validation_summary.json', summary)
    return summary


def aggregate(directory):
    """三模型完成后生成共同解析子集、配对翻转和对比报告。"""
    results = {key: read_rows(directory / key / 'scored_predictions.jsonl') for key in MODELS}
    ids = [r['sample_id'] for r in results['sft_b']]
    assert all([r['sample_id'] for r in rows] == ids for rows in results.values())
    summaries = {key: json.loads((directory / key / 'reward_validation_summary.json').read_text()) for key in MODELS}
    common = [i for i in range(64) if all(results[key][i]['facts_parsed'] for key in MODELS)]
    common_summary = {key: summarize([rows[i] for i in common]) for key, rows in results.items()}
    pairs, review = {}, []
    for left, right in [('sft_b', 'inner_a'), ('sft_b', 'visual_b'), ('inner_a', 'visual_b')]:
        name = left + '_to_' + right
        fixed, lost = [], []
        for a, b in zip(results[left], results[right]):
            if a['outer_correct'] != b['outer_correct']:
                (fixed if b['outer_correct'] else lost).append(a['sample_id'])
                review.append(dict(pair=name, sample_id=a['sample_id'], group=a['group'],
                    direction='fixed' if b['outer_correct'] else 'regressed', before=a, after=b))
        pairs[name] = dict(fixed=fixed, regressed=lost, net_gain=len(fixed) - len(lost))
    report_data = dict(created_at=now(), summaries=summaries,
        common_fact_json_subset=dict(n=len(common), ids=[ids[i] for i in common], summaries=common_summary),
        paired_flips=pairs, no_training=True, no_test_read=True)
    write(directory / 'comparison.json', report_data)
    jsonl(directory / 'paired_error_review.jsonl', review)
    text = '# 标注奖励旧权重：共同64Val复评\n\n'
    text += 'SFT B、旧A、旧B串行调用LlamaFactory；相同p2引导读图Prompt、qwen3_vl_nothink、贪婪4096、batch4。\n'
    text += 'A/B仍是旧96题1epoch权重；没有用新增256题重新训练，没有读取Test。三模型均完整重跑64题，旧预测不覆盖、不混入。\n\n'
    for group, title in [('all64', '完整64题'), ('previous32', '原32题复评'), ('additional32', '新增32题')]:
        text += '## ' + title + '\n\n| 模型 | 正确数 | 准确率 | 内层得分 | 读图得分 | 读图JSON解析率 |\n| --- | --- | --- | --- | --- | --- |\n'
        for key in MODELS:
            s = summaries[key][group]
            text += f'| {LABELS[key]} | {s["correct"]}/{s["n"]} | {s["accuracy"]:.2%} | {s["inner_reward_mean"]:.4f} | {s["visual_reward_mean"]:.4f} | {s["facts_parse_rate"]:.2%} |\n'
        text += '\n'
    text += f'## 三者都成功解析读图JSON的共同子集（{len(common)}题）\n\n'
    text += '子集由模型输出决定，仅用于诊断格式影响；存在选择偏差，不替代完整64题指标，也不等于纯感知能力。\n\n'
    for key, s in common_summary.items():
        if s['n']:
            text += f'- {LABELS[key]}：读图得分{s["visual_reward_mean"]:.4f}，外层{s["correct"]}/{s["n"]}。\n'
    text += '\n## 配对翻转\n\n'
    for pair, values in pairs.items():
        text += f'- {pair}：修正{len(values["fixed"])}题，退步{len(values["regressed"])}题，净变化{values["net_gain"]:+d}题。\n'
    relative = os.path.relpath(directory, ROOT / 'reports')
    text += f'\n[完整指标与题型分组]({relative}/comparison.json)；[翻转题原输出复核清单]({relative}/paired_error_review.jsonl)。清单尚未人工归因。\n\n'
    text += '64题仅作方法Pilot；新增32题未参加先前32Val评测，但属于既有Validation，并非从未使用过的独立Test。\n'
    text += '矩阵/区间/文本等沿用冻结的精确规范化/别名，未在看到预测后放宽评分。LF未记录真实EOS，不能据文本长度臆断截断。\n'
    path = ROOT / 'reports/reward_v3_val64_comparison.md'
    path.write_text(text)
    (directory / 'comparison.md').write_text(text.replace(relative + '/', './'))
    return path


def execute(directory, gpu):
    """一个后台worker依次跑三模型；前一个退出释放显存后才启动下一个。"""
    completed = []
    lockpath = ROOT / f'results/visualmath/grpo/launches/reward_eval_gpu{gpu}.lock'
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            frozen_check(directory, include_weights=True)
            # 子进程只加载CPU处理器；预检失败不占GPU、不继续猜测。
            write(directory / 'status.json', dict(stage='cpu_preflight', at=now(), gpu=gpu, worker_pid=os.getpid(), completed_models=[]))
            with (directory / 'preflight.log').open('x') as log:
                subprocess.run([str(ROOT / 'envs/llamafactory/bin/python'), str(Path(__file__).resolve()),
                    '--preflight-config', str(directory / 'sft_b/evaluation_config.yaml'),
                    '--preflight-output', str(directory / 'preflight.json')], cwd=ROOT,
                    env=environment(), stdout=log, stderr=subprocess.STDOUT, check=True)
            for key in MODELS:
                frozen_check(directory, include_weights=True)
                uuid = wait_free_gpu(gpu, directory, completed)
                target = directory / key
                start = time.monotonic()
                with (target / 'console.log').open('x') as log:
                    child = subprocess.Popen([str(ROOT / 'envs/llamafactory/bin/python'),
                        str(ROOT / 'repos/LlamaFactory/src/train.py'), str(target / 'evaluation_config.yaml')],
                        cwd=ROOT, env=environment(uuid), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    state = dict(stage='evaluating', at=now(), gpu=gpu, gpu_uuid=uuid, worker_pid=os.getpid(),
                        current_model=key, child_pid=child.pid, completed_models=list(completed), output_dir=str(target))
                    write(directory / 'status.json', state)
                    while True:
                        try:
                            code = child.wait(timeout=60)
                            if code:
                                raise RuntimeError(f'{key}评测退出码{code}，查看{target / "console.log"}')
                            break
                        except subprocess.TimeoutExpired:
                            state.update(at=now(), elapsed_seconds=round(time.monotonic() - start, 1))
                            progress = target / 'trainer_log.jsonl'
                            if progress.exists():
                                try:
                                    state['latest_lf_progress'] = read_rows(progress)[-1]
                                except (IndexError, json.JSONDecodeError):
                                    pass
                            write(directory / 'status.json', state)
                summary = score(directory, key)
                write(target / 'execution.json', dict(completed_at=now(), elapsed_seconds=time.monotonic() - start,
                    gpu=gpu, gpu_uuid=uuid, summary=summary))
                completed.append(key)
                write(directory / 'status.json', dict(stage='between_models', at=now(), gpu=gpu,
                    worker_pid=os.getpid(), completed_models=list(completed)))
            frozen_check(directory, include_weights=True)
            report = aggregate(directory)
            write(directory / 'status.json', dict(stage='completed', at=now(), gpu=gpu, worker_pid=os.getpid(),
                completed_models=completed, report=str(report), no_training=True, no_test_read=True))
        except BaseException:
            write(directory / 'status.json', dict(stage='failed', at=now(), gpu=gpu, worker_pid=os.getpid(),
                completed_models=completed, error=traceback.format_exc()))
            raise


def main():
    """准备与执行显式分离；所有运行目录唯一，拒绝覆盖旧结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name')
    parser.add_argument('--gpu', type=int, choices=range(4), default=0)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--preflight-config', type=Path)
    parser.add_argument('--preflight-output', type=Path)
    args = parser.parse_args()
    if args.preflight_config:
        if not args.preflight_output:
            parser.error('需要preflight-output')
        preflight_cpu(args.preflight_config, args.preflight_output)
        return
    if not args.run_name or not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name):
        parser.error('需要合法唯一run-name')
    if args.prepare_only == args.execute:
        parser.error('明确选择prepare-only或execute')
    directory = EVAL / args.run_name
    if args.prepare_only:
        prepare(directory, args.gpu)
        print(directory, flush=True)
    else:
        status = json.loads((directory / 'status.json').read_text())
        if status['stage'] != 'prepared':
            raise ValueError('仅允许执行新准备的任务，不覆盖/自动重跑旧评测')
        if json.loads((directory / 'manifest.json').read_text())['gpu'] != args.gpu:
            raise ValueError('GPU与准备清单不同')
        execute(directory, args.gpu)


if __name__ == '__main__':
    main()
