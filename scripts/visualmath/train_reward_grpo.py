#!/usr/bin/env python3
"""96题新奖励Pilot入口：A内层结果 / B额外视觉事实；两者都从同一个SFT B开始。

实际生成、GRPO Loss与优化器循环复用 train_grpo.py/ms-swift，不重写框架。
审核真值只在reward_labels列，用户输入只含无答案的读图问题。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import traceback
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_grpo import preflight, run_training, save_json, sha256

DATA = ROOT / 'datasets/manifests/visualmath/reward_v3/expanded'


def prepare(run):
    """校验冻结的数据哈希、图片、划分、无assistant；只拷贝审核通过的96/32题。"""
    from PIL import Image
    manifest = json.loads((DATA/'manifest.json').read_text())
    for name, expected in manifest['source_sha256'].items():
        if sha256(name) != expected:
            raise ValueError('原始注册数据变化，请重新审计：'+name)
    rows = {}
    hashes = {}
    for split, count in [('train', 96), ('validation', 32)]:
        source = DATA/f'{split}.jsonl'
        if sha256(source) != manifest['training_data_sha256'][split]:
            raise ValueError('审核输入哈希变化')
        rows[split] = [json.loads(line) for line in source.read_text().splitlines()]
        if len(rows[split]) != count:
            raise ValueError('样本数变化')
        hashes[split] = set()
        for row in rows[split]:
            label = json.loads(row['reward_labels'])
            if row['source_split'] != split or label['split'] != split or label['sample_id'] != row['sample_id']:
                raise ValueError('划分/标签错位')
            if label['outer_gold'] != row['solution'] or not label['image_inspected']:
                raise ValueError('标签未核验')
            if len(row['messages']) != 1 or row['messages'][0]['role'] != 'user':
                raise ValueError('在线生成输入不能含参考assistant')
            if sha256(row['images'][0]) != label['image_sha256']:
                raise ValueError('图片发生变化')
            with Image.open(row['images'][0]) as picture:
                picture.verify()
            hashes[split].add(label['image_sha256'])
        (run/f'{split}.jsonl').write_bytes(source.read_bytes())
    if hashes['train'] & hashes['validation']:
        raise ValueError('Train/Validation图片重叠')
    # 后续评测也固定本次输入，不能因未来更新标注池而改变比较题目或顺序。
    evaluation = run/'eval_dataset'
    evaluation.mkdir()
    for name in ['validation.jsonl', 'validation_lf.jsonl', 'dataset_info.json', 'manifest.json']:
        shutil.copy2(DATA/name, evaluation/name)
    save_json(run/'data_manifest.json', manifest)
    return rows


def evaluate_after(run, output):
    """训练成功后在同一卡顺序执行LF贪婪Val32；释放训练进程GPU需由独立后续进程完成。"""
    # 本函数只写评测计划；真正推理在训练进程退出后由外层worker启动。
    import yaml
    config = yaml.safe_load((ROOT/'configs/visualmath/inference/llamafactory_reward_v3_sft_b_val32_p2.yaml').read_text())
    directory = ROOT/'results/visualmath/grpo/eval'/run.name
    config.update(adapter_name_or_path=str(output/'final_adapter'), output_dir=str(directory),
                  dataset_dir=str(run/'eval_dataset'))
    path = run/'validation_config.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    save_json(run/'evaluation_plan.json', dict(config=str(path), output_dir=str(directory), no_test=True))


def main():
    """独立运行目录、固定版本、全量CPU预算检查后才启动单卡训练；拒绝覆盖旧run。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['a', 'b'], required=True)
    parser.add_argument('--gpu', choices=['2', '3'], required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--max-steps', type=int, help='只用于3步Smoke；正式1epoch不传')
    parser.add_argument('--prepare-only', action='store_true')
    cli = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', cli.run_name):
        parser.error('run-name只使用字母数字短横线下划线')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('不要使用torchrun；每个实验只用一张卡')
    os.environ.update(CUDA_VISIBLE_DEVICES='' if cli.prepare_only else cli.gpu,
        VLLM_PLUGINS='lora_filesystem_resolver', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', IMAGE_MAX_TOKEN_NUM='576', IMAGE_MIN_TOKEN_NUM='1',
        MPLCONFIGDIR='/tmp/matplotlib-visualmath-grpo', HF_HOME=str(ROOT/'.cache/huggingface'),
        HF_DATASETS_CACHE=str(ROOT/'.cache/huggingface/datasets'), MODELSCOPE_CACHE=str(ROOT/'.cache/modelscope'))
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    run = ROOT/'results/visualmath/grpo'/cli.run_name
    output = ROOT/'models/adapters/visualmath/grpo'/cli.run_name
    if run.exists() or output.exists():
        raise FileExistsError('run-name已用，拒绝覆盖')
    run.mkdir(parents=True)
    try:
        config_path = ROOT/f'configs/visualmath/grpo/reward_v3_{cli.experiment}.json'
        config = json.loads(config_path.read_text())
        config['model'] = str(ROOT/config['model'])
        for key in ['adapters', 'ref_adapters', 'external_plugins']:
            config[key] = [str(ROOT/p) for p in config[key]]
        rows = prepare(run)
        config.update(dataset=[str(run/'train.jsonl')], val_dataset=[], eval_strategy='no',
                      output_dir=str(run/'args_check') if cli.prepare_only else str(output), use_cpu=cli.prepare_only)
        if cli.max_steps is not None:
            if cli.max_steps < 1: raise ValueError('max-steps必须正数')
            config['max_steps'] = cli.max_steps
        if cli.prepare_only: config['torch_dtype'] = 'float32'
        save_json(run/'resolved_config.json', config)
        if version('trl') != '0.29.1' or version('peft') != '0.17.1':
            raise RuntimeError('请使用已有envs/vlm-rl，不能混用LlamaFactory环境')
        import src.visualmath.rewards.ms_swift_plugin  # 注册原外层准确率。
        from swift.arguments import RLHFArguments
        args = RLHFArguments(**config)
        preflight(args, rows, run)
        tracked = [Path(__file__), Path(__file__).with_name('train_grpo.py'), config_path,
            ROOT/'src/visualmath/rewards/structured.py', ROOT/'src/visualmath/rewards/structured_plugin.py',
            ROOT/'src/visualmath/rewards/repetition.py', ROOT/'src/visualmath/rewards/ms_swift_plugin.py',
            DATA/'manifest.json', DATA/'train_annotations.jsonl', DATA/'validation_annotations.jsonl',
            Path(args.adapters[0])/'adapter_model.safetensors',
            ROOT/'repos/ms-swift/swift/rlhf_trainers/grpo_trainer.py',
            ROOT/'repos/ms-swift/swift/rl_core/grpo_algorithm.py']
        save_json(run/'run_manifest.json', dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            experiment=cli.experiment, gpu=cli.gpu, prepare_only=cli.prepare_only,
            versions={p:version(p) for p in ['torch','transformers','trl','peft','ms-swift']},
            sha256={str(p):sha256(p) for p in tracked}, no_test_read=True,
            reference=str(args.ref_adapters[0]), initialization='fresh SFT B; Smoke weights not reused',
            evaluation='native stochastic validation disabled; separate common-prompt greedy validation',
            human_reviewed=False, annotator='assistant', image_max_pixels=589824, image_min_pixels=1024))
        if cli.prepare_only:
            save_json(run/'status.json', dict(status='prepared_only', training_started=False))
            return
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('需要一张可用CUDA卡')
        print(f'实验{cli.experiment}，物理GPU{cli.gpu}，96Train，日志{run}', flush=True)
        torch.cuda.reset_peak_memory_stats()
        run_training(args, run)
        evaluate_after(run, output)
    except BaseException:
        (run/'error.log').write_text(traceback.format_exc())
        save_json(run/'status.json', dict(status='interrupted_or_failed', error_log=str(run/'error.log')))
        raise


if __name__ == '__main__':
    main()
