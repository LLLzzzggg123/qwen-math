#!/usr/bin/env python3
"""已完成 Smoke 后，按冻结的裁判验收结果启动正式 CPV 分支。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from scripts.visualmath.train_grpo import save_json, sha256

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'results/visualmath/grpo'


def wait_for_smoke(name, launch_dir):
    """只等待启动验收阶段，正式进程启动后不轮询训练。"""
    pid = int((launch_dir / f'{name}.pid').read_text())
    status_file = RUNS / name / 'status.json'
    while True:
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        if status.get('status') == 'interrupted_or_failed':
            raise RuntimeError(f'{name} 启动验收报错：{status["error_log"]}')
        cmdline = Path(f'/proc/{pid}/cmdline')
        try:
            active = name.encode() in cmdline.read_bytes().split(b'\0')
        except FileNotFoundError:
            active = False
        if not active:
            break
        time.sleep(5)
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    if (status.get('status') != 'completed' or status.get('step') != 16
            or not status.get('policy_weights_finite') or not status.get('reference_unchanged')
            or not status.get('base_weight_unchanged') or not status.get('changed_policy_tensors')):
        raise RuntimeError(f'{name} 未完成 16 步更新与冻结检查：{status}')
    expected_steps = list(range(1, 16))
    records = [json.loads(line) for line in (RUNS/name/'rollouts.jsonl').read_text().splitlines()]
    if [r['step'] for r in records] != [step for step in expected_steps for _ in range(4)]:
        raise RuntimeError(f'{name} 续训步号或同题四条采样不完整')
    path = Path(status['output_dir']) / 'checkpoint-16'
    required = ('adapter_model.safetensors', 'trainer_state.json', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth')
    if not all((path / filename).stat().st_size > 0 for filename in required):
        raise RuntimeError(f'{name} 缺少完整 checkpoint-16')
    initial = RUNS / name.replace('smoke16', 'smoke1') / 'rollouts.jsonl'
    first_id = json.loads(initial.read_text().splitlines()[0])['sample_id']
    if records[0]['sample_id'] == first_id:
        raise RuntimeError(f'{name} 恢复后重新采样了已完成的第一题')
    return records


def launch(branch, launch_dir, stamp):
    smoke = f'cpv_{branch}_smoke16_{stamp}'
    records = wait_for_smoke(smoke, launch_dir)
    gpu = '2' if branch == 'a' else '3'
    full = True
    if branch == 'b':
        gate_path = launch_dir/'gate_result.json'
        gate = json.loads(gate_path.read_text())
        if gate['frozen_sha256'] != sha256(launch_dir/'gate_frozen_blind.json') or gate['direction_pairs'] < 24:
            raise RuntimeError('裁判盲审记录或样本数和验收方案不符')
        online = [json.loads(line) for line in (RUNS/smoke/'judge_groups.jsonl').read_text().splitlines()]
        if len(online) != 15 or not any(row['status'] == 'judge_ok' for row in online):
            raise RuntimeError('B 的 Smoke 缺少在线裁判记录')
        for judge, group in zip(online, (records[i:i+4] for i in range(0, len(records), 4)), strict=True):
            if (any(r['step'] != judge['step'] or r['sample_id'] != judge['sample_id'] for r in group)
                    or any(abs(r['reward_components']['VisualMathOnlineVision']-score) > 1e-6
                           for r, score in zip(group, judge['scores'], strict=True))):
                raise RuntimeError('裁判分数与上游实际采用的奖励不一致')
        full = gate['direction_correct'] * 5 >= gate['direction_pairs'] * 4
    name = f'cpv_{branch}_{"full" if full else "pilot100"}_{stamp}'
    config = ROOT / 'configs/visualmath/grpo' / f'cpv_full_{branch}_{stamp}.json'
    command = [str(ROOT/'envs/vlm-rl/bin/python'), '-u', str(ROOT/'scripts/visualmath/train_grpo.py'),
               '--config', str(config), '--gpu', gpu, '--run-name', name, '--skip-validation']
    if not full:
        command += ['--max-steps', '100', '--save-steps', '50']
    console = launch_dir / f'{name}.log'
    with console.open('x') as stream:
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID'))
    save_json(launch_dir / f'branch_{branch}.json', dict(state='spawned', gpu=gpu, pid=proc.pid,
        command=command, config_sha256=sha256(config), console=str(console), run_name=name,
        optimizer_steps=812 if full else 100, verified_smoke=smoke))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch', choices=('a', 'b'))
    parser.add_argument('stamp', choices=('20261208',))
    args = parser.parse_args()
    launch(args.branch, RUNS/'launches'/f'cpv_full_{args.stamp}', args.stamp)
