#!/usr/bin/env python3
"""N1/N2正式全量worker：812题GRPO→退出释放GPU→LF共同112Val→严格判分。

baseline模式只跑同协议SFT B验证。全程不加载96/32额外标签，不读Test。
每30分钟本地记录进度，不调用任何外部API；失败时停止，不偷偷改参或自动重训。
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT/'results/visualmath/grpo/noann_eval_inputs_20261104'
LAUNCHES = ROOT/'results/visualmath/grpo/launches'


def write(path, value):
    """原子记录worker阶段；不覆盖训练器的逐步status.json。"""
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def now():
    """日志统一北京时间，避免执行主机时区差异。"""
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def snapshot(name):
    """在子进程导入代码之前固定项目代码、框架关键文件及配置的副本和SHA。"""
    directory=LAUNCHES/(name+'.source_snapshot')
    directory.mkdir(exist_ok=False)
    files=['scripts/visualmath/train_grpo.py','scripts/visualmath/run_no_annotation_grpo.py',
        'scripts/visualmath/score_no_annotation_validation.py','src/visualmath/rewards/loop_detection.py',
        'src/visualmath/rewards/loop_plugin.py','src/visualmath/rewards/ms_swift_plugin.py',
        'src/visualmath/eval/baseline.py','configs/visualmath/grpo/m3cot_no_annotation_n1.json',
        'configs/visualmath/grpo/m3cot_no_annotation_n2.json',
        'repos/ms-swift/swift/rlhf_trainers/grpo_trainer.py','repos/ms-swift/swift/rl_core/grpo_algorithm.py',
        'repos/ms-swift/swift/rl_core/advantage.py','repos/ms-swift/swift/rl_core/data.py',
        'repos/ms-swift/swift/pipelines/train/rlhf.py']
    hashes={}
    for name in files:
        target=directory/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
        hashes[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    write(directory/'sha256.json',hashes)
    return directory


def wait_training(command, state, run, gpu, console):
    """等待真实训练进程；半小时检查一次，报告中间进度，不以时间到达提前结束。"""
    with console.open('x') as log:
        process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(state,dict(stage='training',worker_pid=os.getpid(),train_pid=process.pid,gpu=gpu,at=now()))
        while True:
            try:
                code=process.wait(timeout=1800)
                if code: raise RuntimeError(f'训练子进程退出码{code}，查看{console}')
                break
            except subprocess.TimeoutExpired:
                progress=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else dict(status='initializing')
                record=dict(stage='training',worker_pid=os.getpid(),train_pid=process.pid,gpu=gpu,at=now(),progress=progress)
                with (LAUNCHES/(run.name+'.monitor.jsonl')).open('a') as handle:
                    handle.write(json.dumps(record,ensure_ascii=False)+'\n')
                write(state,record)


def validate_inputs():
    """只接受固定的112Val以及来源清单，防止夜间运行时数据被换掉。"""
    manifest=json.loads((INPUTS/'manifest.json').read_text())
    if hashlib.sha256((INPUTS/'noann_validation.json').read_bytes()).hexdigest()!=manifest['validation_sha256']:
        raise ValueError('固定112Val哈希变化')
    return manifest


def main():
    """每个worker只使用显式指定的物理GPU；训练与评测顺序执行。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=['n1','n2','baseline'],required=True)
    parser.add_argument('--gpu',choices=['2','3'],required=True)
    parser.add_argument('--run-name',required=True)
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_name):parser.error('run-name格式无效')
    LAUNCHES.mkdir(exist_ok=True)
    state=LAUNCHES/(args.run_name+'.worker.json')
    if state.exists():raise FileExistsError('worker名称已用，拒绝覆盖')
    run=ROOT/'results/visualmath/grpo'/args.run_name
    try:
        validate_inputs()
        source_snapshot=snapshot(args.run_name)
        if args.experiment!='baseline':
            command=[str(ROOT/'envs/vlm-rl/bin/python'),str(ROOT/'scripts/visualmath/train_grpo.py'),
                '--config',str(ROOT/f'configs/visualmath/grpo/m3cot_no_annotation_{args.experiment}.json'),
                '--gpu',args.gpu,'--run-name',args.run_name,'--skip-validation']
            wait_training(command,state,run,args.gpu,LAUNCHES/(args.run_name+'.train.log'))
            status=json.loads((run/'status.json').read_text())
            if status['status']!='completed' or status['step']!=812 or not status.get('policy_weights_finite'):
                raise ValueError('不是成功完成812步的训练，不继续评测')
            if json.loads((run/'data_manifest.json').read_text())['counts']!={'train':812,'validation':112}:
                raise ValueError('正式训练题数不符')
            adapter=Path(status['final_adapter'])
        else:
            adapter=ROOT/'models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16'
        validate_inputs()
        directory=ROOT/'results/visualmath/grpo/eval'/args.run_name
        directory.mkdir(parents=True,exist_ok=False)
        config=yaml.safe_load((INPUTS/'evaluation_base.yaml').read_text())
        config.update(output_dir=str(directory),adapter_name_or_path=str(adapter))
        path=directory/'evaluation_config.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
        write(state,dict(stage='validation',worker_pid=os.getpid(),gpu=args.gpu,at=now(),output_dir=str(directory)))
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=args.gpu,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
            HF_HOME=str(ROOT/'.cache/huggingface'),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
            PYTHONPATH=str(ROOT/'repos/LlamaFactory/src'))
        with (directory/'console.log').open('x')as log:
            subprocess.run([str(ROOT/'envs/llamafactory/bin/python'),str(ROOT/'repos/LlamaFactory/src/train.py'),str(path)],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([str(ROOT/'envs/vlm-rl/bin/python'),str(ROOT/'scripts/visualmath/score_no_annotation_validation.py'),
            str(directory),'--inputs',str(INPUTS)],cwd=ROOT,check=True)
        write(state,dict(stage='completed',worker_pid=os.getpid(),gpu=args.gpu,at=now(),output_dir=str(directory),source_snapshot=str(source_snapshot)))
    except BaseException:
        write(state,dict(stage='failed',worker_pid=os.getpid(),gpu=args.gpu,at=now(),error=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
