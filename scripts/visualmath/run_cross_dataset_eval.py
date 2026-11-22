#!/usr/bin/env python3
"""两张卡的跨来源评测：非Test短检查→MathVista→MathVerse-VD→自动配对报告。"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.visualmath.eval.cross_dataset import DATA,LOGS,RESULTS,digest,save,read_rows,write_rows,score,summary,self_check


def now():
    """统一北京时间。"""
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def environment(gpu=''):
    """仅设置本子进程，固定已有LF源码及离线缓存。"""
    env=os.environ.copy()
    for k in ['WORLD_SIZE','RANK','LOCAL_RANK','MASTER_ADDR','MASTER_PORT','FORCE_TORCHRUN']:env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES=gpu,HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
        PYTHONPATH=str(ROOT/'repos/LlamaFactory/src')+':'+str(ROOT),MPLCONFIGDIR='/tmp/matplotlib-cross-eval')
    return env


def prepare():
    """生成四份正式配置与两份开发检查配置；验证已有模型SHA不变。"""
    plan=json.loads((ROOT/'configs/visualmath/inference/cross_dataset/plan_v1.json').read_text())
    assert plan['scope_revision']==3 and len(plan['models'])==2 and plan['total_predictions']==3576
    base=yaml.safe_load((ROOT/'configs/visualmath/inference/llamafactory_process_p2_4b_test.yaml').read_text())
    base.update(dataset_dir=str(DATA),do_train=False,do_predict=True,do_eval=False,
        preprocessing_num_workers=2,report_to='none',overwrite_cache=False)
    tasks={};config_dir=ROOT/'configs/visualmath/inference/cross_dataset/v1';config_dir.mkdir(exist_ok=False)
    for model in plan['models']:
        for p,h in model['sha256'].items():assert digest(p)==h,'权重不是计划中的版本：'+p
        model_key=model['key'];gpu=2 if model_key=='sft_b' else 3
        for dataset in ['development_smoke']+[s['key'] for s in plan['datasets']]:
            out=RESULTS/dataset/model_key
            out.mkdir(parents=True,exist_ok=False)
            cfg=dict(base,eval_dataset=dataset,output_dir=str(out),model_name_or_path=model['base_model'],
                adapter_name_or_path=model['adapter'],max_samples=100000)
            config=config_dir/(dataset+'__'+model_key+'.yaml')
            config.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
            rows=json.loads((DATA/(dataset+'.json')).read_text())
            tasks[dataset+'__'+model_key]=dict(dataset=dataset,model=model_key,gpu=gpu,n=len(rows),config=str(config),output_dir=str(out))
    save(LOGS/'plan_snapshot.json',plan);save(LOGS/'tasks.json',tasks)
    save(LOGS/'scorer_checks.json',self_check())
    print(json.dumps(dict(prepared=True,tasks=len(tasks),formal_tasks=4,smoke_tasks=2),indent=2))


def preflight():
    """CPU真实LF模板核验所有输入、图片与标签隔离，不生成Test答案。"""
    sys.path.insert(0,str(ROOT/'repos/LlamaFactory/src'))
    from importlib.metadata import version
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.processor_utils import infer_seqlen
    tasks=json.loads((LOGS/'tasks.json').read_text());datasets={}
    cfg=yaml.safe_load(Path(next(iter(tasks.values()))['config']).read_text())
    cfg.update(use_cpu=True,bf16=False,preprocessing_num_workers=1)
    model_args,data_args,*_=get_train_args(cfg)
    module=load_tokenizer(model_args);tokenizer=module['tokenizer'];processor=module['processor']
    template=get_template_and_fix_tokenizer(tokenizer,data_args)
    for dataset in ['development_smoke','mathvista_testmini','mathverse_vision_dominant']:
        records=json.loads((DATA/(dataset+'.json')).read_text());lengths=[]
        for row in records:
            msgs=template.mm_plugin.process_messages(copy.deepcopy(row['messages']),row['images'],[],[],processor)
            ids,labels=template.encode_oneturn(tokenizer,msgs)
            changed=copy.deepcopy(msgs);changed[-1]['content']='PRIVATE_LABEL_SENTINEL_947381'
            private_ids,_=template.encode_oneturn(tokenizer,changed)
            assert ids==private_ids,'参考答案改变了生成输入'
            if template.efficient_eos:labels+=[tokenizer.eos_token_id]
            ids,_=template.mm_plugin.process_token_ids(ids,None,row['images'],[],[],tokenizer,processor)
            assert infer_seqlen(len(ids),len(labels),4096)==(len(ids),len(labels)),(row['id'],'输入或标签会被截断')
            lengths.append(dict(sample_id=row['id'],prompt_tokens=len(ids),label_tokens=len(labels),
                input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
        datasets[dataset]=dict(n=len(records),max_prompt_tokens=max(r['prompt_tokens'] for r in lengths),
            max_prompt_plus_label_tokens=max(r['prompt_tokens']+r['label_tokens'] for r in lengths),rows=lengths)
        print(dataset,len(records),'max_prompt',datasets[dataset]['max_prompt_tokens'],flush=True)
    save(LOGS/'preflight.json',dict(status='passed',datasets=datasets,gold_isolated_from_input=True,
        no_preprocessing_truncation=True,versions={p:version(p) for p in ['torch','transformers','peft','llamafactory']}))


def freeze():
    """冻结本次独立入口、LF实现、模型/数据与完整图片清单，保留原计划快照。"""
    assert json.loads((LOGS/'preflight.json').read_text())['status']=='passed'
    checks=json.loads((LOGS/'scorer_checks.json').read_text())
    assert checks['passed'] and checks.get('canonical_interfaces')==1792,'参考答案接口核验未完成'
    plan=json.loads((LOGS/'plan_snapshot.json').read_text())
    source=json.loads((DATA/'manifest.json').read_text())
    for p,h in source['source_sha256'].items():assert digest(p)==h
    for p,h in source['files_sha256'].items():assert digest(DATA/p)==h
    tracked=[Path(__file__),ROOT/'scripts/visualmath/prepare_cross_dataset_eval.py',ROOT/'scripts/visualmath/predict_cross_dataset_lf.py',
        ROOT/'src/visualmath/eval/cross_dataset.py',ROOT/'src/visualmath/eval/baseline.py',ROOT/'src/visualmath/rewards/span_process.py',
        LOGS/'plan_snapshot.json',LOGS/'tasks.json',LOGS/'preflight.json',LOGS/'scorer_checks.json',
        ROOT/'repos/LlamaFactory/src/llamafactory/data/template.py',ROOT/'repos/LlamaFactory/src/llamafactory/data/mm_plugin.py',
        ROOT/'repos/LlamaFactory/src/llamafactory/data/processor/unsupervised.py',ROOT/'repos/LlamaFactory/src/llamafactory/data/collator.py',
        ROOT/'repos/LlamaFactory/src/llamafactory/train/sft/trainer.py',ROOT/'repos/LlamaFactory/src/llamafactory/train/sft/workflow.py']
    tracked+=list(DATA.rglob('*'))
    tracked += [Path(t['config']) for t in json.loads((LOGS/'tasks.json').read_text()).values()]
    tracked += [Path(p) for m in plan['models'] for p in m['sha256']]
    tracked += list(Path(plan['models'][0]['base_model']).iterdir())
    tracked=[p for p in set(tracked) if p.is_file()]
    sha={str(p):digest(p) for p in tracked}
    save(LOGS/'execution_manifest.json',dict(created_at=now(),input_sha256=sha,n_formal_tasks=4,n_predictions=3576,
        protocol='cross-dataset-local-v1',generation_parameters_unchanged=True,external_judge_api=False,no_training=True))
    print('frozen files:',len(sha),flush=True)


def verify():
    """每阶段前后核验不变的输入和代码；不把可变进度文件混进哈希。"""
    m=json.loads((LOGS/'execution_manifest.json').read_text())
    for p,h in m['input_sha256'].items():assert digest(p)==h,'冻结输入变化：'+p


def score_task(task):
    """按注册顺序对齐LF结果和真实Token日志，不接受缺题或参考泄漏。"""
    out=Path(task['output_dir']);rows=json.loads((DATA/(task['dataset']+'.json')).read_text())
    pred=read_rows(out/'generated_predictions.jsonl');trace=read_rows(out/'generation_trace.jsonl')
    assert len(rows)==len(pred)==len(trace)==task['n']
    scored=[]
    for raw,p,t in zip(rows,pred,trace):
        assert t['sample_id']==raw['id'] and t['image_sha256']==raw['image_sha256']
        assert p['label'].strip()==raw['messages'][1]['content'].strip(),'LF参考标签/顺序异常'
        assert p['predict'].strip()==t['raw_output'].strip(),'原始Token解码与LF保存预测不同'
        result=score(raw,p['predict'])
        scored.append(dict(**result,sample_id=raw['id'],dataset=raw['dataset'],model=task['model'],gold=raw['gold'],
            raw_output=p['predict'],generated_tokens=t['generated_tokens'],finish_reason=t['finish_reason'],
            eos_seen=t['eos_seen'],peak_vram_gib=t['peak_vram_gib'],metadata=raw['metadata'],
            input_ids_sha256=t['unpadded_input_ids_sha256'],image_sha256=raw['image_sha256']))
    metrics=summary(scored)
    framework=json.loads((out/'predict_results.json').read_text())
    metrics.update(predict_runtime_seconds=framework['predict_runtime'],prediction_sha256=digest(out/'generated_predictions.jsonl'))
    write_rows(out/'scored_predictions.jsonl',scored);save(out/'answer_metrics.json',metrics)
    write_rows(out/'unresolved_predictions.jsonl',[r for r in scored if r['correct'] is None])
    save(out/'validated_result.json',dict(n=len(scored),passed=True,completed_at=now(),protocol=metrics['protocol']))
    return metrics


def aggregate():
    """独立文件锁保护汇总；两模型同题配对，unknown不强行当成已确认错误。"""
    with (LOGS/'report.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        tasks=json.loads((LOGS/'tasks.json').read_text());metrics={};pairs={};lines=[
            '# 跨数据集：SFT B与P2','',f'更新时间：{now()}。仅GPU2/3，固定两份权重。',
            'LlamaFactory、qwen3_vl_nothink、greedy4096、batch4、pixels589824/1024。',
            '本地研究判分；不是官方排行榜成绩，不调用付费API。未知判等单列；正确数/N为准确率下界。','',
            '| 集合 | 权重 | 进度 | 正确数/N | 准确率下界 | 待复核 | 解析率 | 实际截断率 |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for dataset in ['mathvista_testmini','mathverse_vision_dominant']:
            results={}
            for model in ['sft_b','p2_final64']:
                task=tasks[dataset+'__'+model];out=Path(task['output_dir'])
                if (out/'validated_result.json').exists():
                    m=json.loads((out/'answer_metrics.json').read_text());metrics[dataset+'__'+model]=m
                    results[model]=read_rows(out/'scored_predictions.jsonl')
                    lines.append(f'| {dataset} | {model} | 已完成 | {m["correct"]}/{m["n"]} | {m["accuracy_lower_bound"]:.2%} | {m["unresolved"]} | {m["parse_success_rate"]:.2%} | {m["truncation_rate"]:.2%} |')
                else:
                    n=sum(1 for _ in (out/'generation_trace.jsonl').open()) if (out/'generation_trace.jsonl').exists() else 0
                    lines.append(f'| {dataset} | {model} | {n}/{task["n"]} | 待完成 | — | — | — | — |')
            if len(results)==2:
                a,b=results['sft_b'],results['p2_final64'];fixed=[];lost=[];uncertain=[]
                for x,y in zip(a,b):
                    assert (x['sample_id'],x['input_ids_sha256'],x['image_sha256'])==(y['sample_id'],y['input_ids_sha256'],y['image_sha256'])
                    if x['correct'] is None or y['correct'] is None:uncertain.append(x['sample_id'])
                    elif x['correct']!=y['correct']:(fixed if y['correct'] else lost).append(x['sample_id'])
                pairs[dataset]=dict(confirmed_fixed=fixed,confirmed_regressed=lost,unresolved_pair_ids=uncertain)
                lines.extend(['',f'{dataset}：确认修正{len(fixed)}题、退步{len(lost)}题，另{len(uncertain)}题对至少一侧待复核。'])
        complete=len(metrics)==4
        save(LOGS/'comparison.json',dict(updated_at=now(),all_completed=complete,metrics=metrics,paired=pairs,
            official_leaderboard_score=False,no_training=True))
        lines.extend(['','MathVerse仅Vision Dominant 788题；不同集合不合并统计独立总分。',
            '逐题结果：results/visualmath/cross_dataset/v1/<dataset>/<model>/。',
            '真实Token/EOS日志generation_trace.jsonl；判分scored_predictions.jsonl；待复核unresolved_predictions.jsonl。'])
        (ROOT/'reports/cross_dataset_evaluation_report.md').write_text('\n'.join(lines)+'\n')


def execute(command,log,state,stage,gpu):
    """后台每30分钟写状态，任务结束立即检查退出码，不调用外部API。"""
    with log.open('x') as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=environment(gpu),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        record=dict(stage=stage,worker_pid=os.getpid(),child_pid=child.pid,gpu_uuid=gpu,started_at=now(),console=str(log))
        save(state,record)
        while True:
            try:code=child.wait(timeout=1800);break
            except subprocess.TimeoutExpired:
                record['checked_at']=now();progress=log.parent/'trainer_log.jsonl'
                if progress.exists():
                    try:record['latest_lf_progress']=read_rows(progress)[-1]
                    except (IndexError,json.JSONDecodeError):pass
                save(state,record)
                with state.with_suffix('.monitor.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        save(log.with_suffix('.exit.json'),dict(returncode=code,finished_at=now()))
        if code:raise RuntimeError(f'{stage}退出码{code}，见{log}')


def worker(gpu):
    """固定每卡一模型，短检查通过后依次跑两集合，不按成绩决定后续任务。"""
    model='sft_b' if gpu==2 else 'p2_final64';directory=LOGS/f'gpu{gpu}';directory.mkdir(exist_ok=False)
    state=directory/'status.json';tasks=json.loads((LOGS/'tasks.json').read_text())
    try:
        with (ROOT/f'results/visualmath/grpo/launches/reward_eval_gpu{gpu}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            spec=importlib.util.spec_from_file_location('gpu_checker',ROOT/'outputs/logs/visualmath/grpo/reward_v3_ab_test_20261104/run_evaluation.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            uuid=module.gpu_uuid(gpu)
            save(directory/'binding.json',dict(physical_gpu=gpu,gpu_uuid=uuid,model=model))
            for dataset in ['development_smoke','mathvista_testmini','mathverse_vision_dominant']:
                verify();task=tasks[dataset+'__'+model];out=Path(task['output_dir'])
                assert not (out/'generation_trace.jsonl').exists(),'拒绝重复生成'
                save(out/'run_manifest.json',dict(task=task,execution_manifest_sha256=digest(LOGS/'execution_manifest.json'),gpu_uuid=uuid))
                execute([str(ROOT/'envs/llamafactory/bin/python'),'-u',str(ROOT/'scripts/visualmath/predict_cross_dataset_lf.py'),
                    '--config',task['config'],'--expected-gpu-uuid',uuid],out/'console.log',state,dataset,uuid)
                verify();metrics=score_task(task)
                if dataset=='development_smoke':
                    assert metrics['n']==4
                    audit=json.loads((out/'generation_audit.json').read_text());assert audit['actual_token_trace']
                    save(directory/'smoke_acceptance.json',dict(passed=True,n=4,metrics=metrics,
                        note='pipeline acceptance only; no prompt or parameter selection'))
                aggregate()
            save(state,dict(stage='completed',finished_at=now(),physical_gpu=gpu,gpu_uuid=uuid,model=model,no_training=True))
    except BaseException:
        (directory/'error.log').write_text(traceback.format_exc())
        save(state,dict(stage='failed',at=now(),gpu=gpu,error_log=str(directory/'error.log')));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true');p.add_argument('--preflight',action='store_true')
    p.add_argument('--freeze',action='store_true');p.add_argument('--gpu',type=int,choices=[2,3])
    a=p.parse_args()
    if a.prepare:prepare()
    elif a.preflight:preflight()
    elif a.freeze:freeze();aggregate()
    elif a.gpu:worker(a.gpu)
    else:p.error('需要选择prepare/preflight/freeze或gpu')
