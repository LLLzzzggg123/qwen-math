#!/usr/bin/env python3
"""GPU2/3各一组：3步Smoke→全新SFT起点正式训练→普通112Val及p3的64Val。

半小时本地记录状态，无API轮询。任一步失败即停止，不自动改参/重训，不跑Test。
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT=Path(__file__).resolve().parents[2]
BUNDLE=ROOT/'outputs/logs/visualmath/grpo/final_reward_20261105'
DATA=ROOT/'datasets/manifests/visualmath/reward_v4_final_20261105'
NAME=dict(e1='m3cot_final_e1_math_20261105',e2='m3cot_final_e2_visual_20261105')


def now():
    """所有日志使用北京时间。"""
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def save(path,value):
    """原子写入worker进度，避免读取半份状态JSON。"""
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def digest(path):
    """流式SHA256，用于冻结代码、数据和权重。"""
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def execute(command,log,state,stage,gpu,run=None,env=None):
    """子进程在worker内等待，每30分钟保存实际进展；不查询外部API。"""
    with log.open('x') as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                               stdout=stream,stderr=subprocess.STDOUT)
        record=dict(stage=stage,gpu=gpu,worker_pid=os.getpid(),child_pid=child.pid,
                    checked_at=now(),console=str(log))
        save(state,record)
        while True:
            try:
                code=child.wait(timeout=1800)
                save(log.with_suffix('.exit.json'),dict(returncode=code,finished_at=now()))
                if code:
                    raise RuntimeError(f'{stage}退出码{code}，日志{log}')
                return
            except subprocess.TimeoutExpired:
                record['checked_at']=now()
                if run and (run/'status.json').exists():
                    record['training']=json.loads((run/'status.json').read_text())
                save(state,record)
                with state.with_suffix('.monitor.jsonl').open('a') as f:
                    f.write(json.dumps(record,ensure_ascii=False)+'\n')


def validate_training(name,expected):
    """Smoke/正式训练必须有真实更新、有限权重、未变化的参考模型。"""
    path=ROOT/'results/visualmath/grpo'/name
    status=json.loads((path/'status.json').read_text())
    if (status['status']!='completed' or status['step']!=expected or
        not status['policy_weights_finite'] or status['changed_policy_tensors']<1 or
        not status['reference_unchanged'] or not status['base_weight_unchanged']):
        raise ValueError('训练权重或预算验收失败：'+name)
    metrics=[json.loads(l) for l in (path/'metrics.jsonl').read_text().splitlines()]
    if not any(r.get('grad_norm',0)>0 for r in metrics):
        raise ValueError('训练没有非零梯度')
    return Path(status['final_adapter'])


def evaluate(adapter,name,kind,uuid,state,logdir):
    """LlamaFactory在训练进程退出后使用同一卡推理；两套Val不混在一起。"""
    directory=ROOT/'results/visualmath/grpo/eval'/name/kind
    directory.mkdir(parents=True,exist_ok=False)
    inputs=ROOT/'results/visualmath/grpo/noann_eval_inputs_20261104'
    config=yaml.safe_load((inputs/'evaluation_base.yaml').read_text())
    config.update(adapter_name_or_path=str(adapter),output_dir=str(directory))
    if kind=='guided64':
        config.update(dataset_dir=str(DATA),eval_dataset='reward_v4_validation',max_samples=64)
    cfg=directory/'evaluation_config.yaml';cfg.write_text(yaml.safe_dump(config,sort_keys=False))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        HF_HOME=str(ROOT/'.cache/huggingface'),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
        PYTHONPATH=str(ROOT/'repos/LlamaFactory/src'))
    execute([str(ROOT/'envs/llamafactory/bin/python'),str(ROOT/'repos/LlamaFactory/src/train.py'),str(cfg)],
            directory/'console.log',state,'validation_'+kind,uuid,env=env)
    if kind=='guided64':
        cmd=[str(ROOT/'envs/vlm-rl/bin/python'),str(ROOT/'scripts/visualmath/score_final_reward_validation.py'),
             str(directory),'--data-dir',str(DATA)]
    else:
        # 调用score函数，不调用旧aggregate，避免回写历史N1/N2报告。
        cmd=[str(ROOT/'envs/vlm-rl/bin/python'),'-c',
             'import sys; from pathlib import Path; sys.path.insert(0,"scripts/visualmath"); '
             'from score_no_annotation_validation import score; score(Path(sys.argv[1]),Path(sys.argv[2]))',
             str(directory),str(inputs)]
    execute(cmd,directory/'score.log',state,'scoring_'+kind,uuid)


def main():
    """占用指定空闲卡的项目锁，先通过Smoke，再正式训练并独立验证。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['e1','e2'],required=True)
    p.add_argument('--gpu',choices=['2','3'],required=True)
    cli=p.parse_args();name=NAME[cli.experiment]
    logdir=BUNDLE/cli.experiment;logdir.mkdir(exist_ok=True)
    state=logdir/'status.json'
    if state.exists():
        raise FileExistsError('worker已经启动过，拒绝重复')
    try:
        with (ROOT/f'results/visualmath/grpo/launches/reward_eval_gpu{cli.gpu}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            info=subprocess.check_output(['nvidia-smi',f'--id={cli.gpu}',
                '--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
            uuid=info[0].strip()
            if int(info[1].strip())>128:
                raise RuntimeError('指定GPU已占用，拒绝抢占')
            if uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True):
                raise RuntimeError('指定GPU存在其他计算进程')
            # 关键代码、共享数据、基线权重及图片均冻结；完整性变更时停止后续阶段。
            files=[ROOT/'scripts/visualmath/train_final_reward_grpo.py',Path(__file__),BUNDLE/'train_core.py',
                   ROOT/f'configs/visualmath/grpo/reward_v4_{cli.experiment}.json',
                   ROOT/'src/visualmath/rewards/typed_structured.py',ROOT/'src/visualmath/rewards/typed_plugin.py',
                   ROOT/'src/visualmath/rewards/structured.py',ROOT/'src/visualmath/rewards/loop_detection.py',
                   ROOT/'src/visualmath/rewards/loop_plugin.py',ROOT/'src/visualmath/rewards/ms_swift_plugin.py',
                   ROOT/'src/visualmath/eval/baseline.py',ROOT/'scripts/visualmath/score_final_reward_validation.py',
                   ROOT/'scripts/visualmath/score_no_annotation_validation.py',
                   ROOT/'repos/ms-swift/swift/rlhf_trainers/grpo_trainer.py',
                   ROOT/'repos/ms-swift/swift/rl_core/advantage.py',
                   ROOT/'models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16/adapter_model.safetensors']
            files.extend(f for f in DATA.iterdir() if f.is_file())
            for split in ['train','validation']:
                files.extend(Path(json.loads(l)['images'][0]) for l in (DATA/f'{split}.jsonl').read_text().splitlines())
            files.extend(f for f in (ROOT/'results/visualmath/grpo/noann_eval_inputs_20261104').iterdir() if f.is_file())
            hashes={str(f):digest(f) for f in files}
            save(logdir/'run_manifest.json',dict(created_at=now(),physical_gpu=int(cli.gpu),gpu_uuid=uuid,
                experiment=cli.experiment,run_name=name,sha256=hashes,no_test_read=True,
                auto_evaluation=['ordinary112','guided64'],initialization='fresh SFT B after Smoke'))
            def check_inputs():
                """每个新阶段前确认前一阶段没有修改冻结输入。"""
                for f,h in hashes.items():
                    if digest(f)!=h:
                        raise ValueError('运行输入已修改：'+f)
            for smoke in [True,False]:
                check_inputs()
                run_name=name+('_smoke3' if smoke else '')
                cmd=[str(ROOT/'envs/vlm-rl/bin/python'),str(ROOT/'scripts/visualmath/train_final_reward_grpo.py'),
                     '--experiment',cli.experiment,'--gpu',cli.gpu,'--expected-gpu-uuid',uuid,'--run-name',run_name]
                if smoke:
                    cmd.extend(['--max-steps','3'])
                execute(cmd,logdir/('smoke.log' if smoke else 'train.log'),state,
                    'smoke' if smoke else 'training',uuid,ROOT/'results/visualmath/grpo'/run_name)
                count=json.loads((DATA/'manifest.json').read_text())['counts']['train']
                adapter=validate_training(run_name,3 if smoke else count)
            check_inputs()
            evaluate(adapter,name,'ordinary112',uuid,state,logdir)
            evaluate(adapter,name,'guided64',uuid,state,logdir)
            if cli.experiment=='e1':
                # 新p3必须重跑SFT起点；不复用旧p2的64题成绩。
                evaluate(ROOT/'models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16',
                         'm3cot_final_sft_b_p3_20261105','guided64',uuid,state,logdir)
            check_inputs()
            save(state,dict(stage='completed',physical_gpu=int(cli.gpu),gpu_uuid=uuid,
                run_name=name,finished_at=now(),final_adapter=str(adapter),no_test_read=True))
    except BaseException:
        save(state,dict(stage='failed',gpu=cli.gpu,at=now(),error=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
