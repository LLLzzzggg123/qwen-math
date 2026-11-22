#!/usr/bin/env python3
"""正式实验worker：训练子进程退出释放GPU后，同一卡运行独立LlamaFactory Val32。

不轮询API、不读Test、不重复训练。任一步失败立即记入worker状态，不继续评测。
"""
import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    """保存本worker的阶段状态，不覆盖训练器status.json。"""
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    """顺序启动两个隔离环境的子进程；训练和评测不会同时占该卡。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['a','b'], required=True)
    parser.add_argument('--gpu', choices=['2','3'], required=True)
    parser.add_argument('--run-name', required=True)
    args=parser.parse_args()
    launches=ROOT/'results/visualmath/grpo/launches'
    status=launches/(args.run_name+'.worker.json')
    try:
        write(status, dict(stage='training',worker_pid=os.getpid(),gpu=args.gpu))
        subprocess.run([str(ROOT/'envs/vlm-rl/bin/python'),str(ROOT/'scripts/visualmath/train_reward_grpo.py'),
            '--experiment',args.experiment,'--gpu',args.gpu,'--run-name',args.run_name],cwd=ROOT,check=True)
        run=ROOT/'results/visualmath/grpo'/args.run_name
        if json.loads((run/'status.json').read_text())['status']!='completed':
            raise RuntimeError('训练未完成，不启动评测')
        plan=json.loads((run/'evaluation_plan.json').read_text())
        directory=Path(plan['output_dir']);directory.mkdir(parents=True,exist_ok=False)
        write(status,dict(stage='validation',worker_pid=os.getpid(),gpu=args.gpu,output_dir=str(directory)))
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=args.gpu,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
            HF_HOME=str(ROOT/'.cache/huggingface'),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
            PYTHONPATH=str(ROOT/'repos/LlamaFactory/src'))
        with (directory/'console.log').open('x') as log:
            subprocess.run([str(ROOT/'envs/llamafactory/bin/python'),str(ROOT/'repos/LlamaFactory/src/train.py'),
                plan['config']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([str(ROOT/'envs/vlm-rl/bin/python'),str(ROOT/'scripts/visualmath/score_reward_validation.py'),
            str(directory),'--data-dir',str(run/'eval_dataset')],cwd=ROOT,check=True)
        write(status,dict(stage='completed',worker_pid=os.getpid(),gpu=args.gpu,output_dir=str(directory)))
    except BaseException:
        write(status,dict(stage='failed',error=traceback.format_exc(),worker_pid=os.getpid(),gpu=args.gpu))
        raise


if __name__=='__main__':
    main()
