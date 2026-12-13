#!/usr/bin/env python3
"""用同一 LLaMA-Factory 协议预测和配对评测 CPV 的最终 A/B 权重。"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.visualmath.score_no_annotation_validation import final_choice

OUT = ROOT / 'results/visualmath/grpo/eval/cpv_20261208'
PREFLIGHT = OUT / 'preflight.json'
RUNS = {'a': 'cpv_a_full_20261208', 'b': 'cpv_b_full_resume100_20261208'}
TEST_CONFIG = ROOT / 'configs/visualmath/inference/llamafactory_grpo_noann_n1_final_4b_test.yaml'
VAL_CONFIG = ROOT / 'results/visualmath/grpo/noann_eval_inputs_20261104/evaluation_base.yaml'
PROTOCOL = 'M3CoT mathematics v2; image+text; qwen3_vl_nothink; greedy; 4096 new tokens; batch 4'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(split):
    """沿用已有历史评测配置，核对 Val/Test 分别为原始 112/241 题。"""
    config = yaml.safe_load((VAL_CONFIG if split == 'val' else TEST_CONFIG).read_text())
    directory = Path(config['dataset_dir'])
    key = config['eval_dataset']
    registered = json.loads((directory/'dataset_info.json').read_text())
    source = directory / registered[key]['file_name']
    manifest = json.loads((directory/'manifest.json').read_text())
    expected = manifest['validation_sha256'] if split=='val' else manifest['files_sha256'][source.name]
    if digest(source) != expected:
        raise ValueError(f'历史评测输入哈希变化：{source}')
    rows = json.loads(source.read_text())
    target_split, n = ('validation',112) if split=='val' else ('test',241)
    if len(rows) != n or len({r['id'] for r in rows}) != n or any(r['split']!=target_split for r in rows):
        raise ValueError(f'{split} 题数、ID 或原始划分有误')
    config.update(max_samples=n, do_eval=False)
    return config, rows, expected


def adapter(model):
    """终点评测固定第 812 步导出的 LoRA，避免误用短训权重。"""
    run = RUNS[model]
    status = json.loads((ROOT/'results/visualmath/grpo'/run/'status.json').read_text())
    path = Path(status['final_adapter'])
    if status['status'] != 'completed' or status['step'] != 812 or not all(
            (path / file).is_file() for file in ('adapter_config.json','adapter_model.safetensors')):
        raise ValueError(f'{run} 缺少已完成的第 812 步权重')
    return path


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def prepare():
    """在 CPU 用本地真实模板检查全部 353 题，保证标签不进入模型的输入 ID。"""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT/'repos/LlamaFactory/src'))
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.processor_utils import infer_seqlen
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer

    datasets, identities = {}, {}
    for split in ('val','test'):
        config, rows, sha = load_config(split)
        cpu = dict(config,use_cpu=True,bf16=False,preprocessing_num_workers=1,
                   output_dir=str(OUT/'cpu_config'),adapter_name_or_path=str(adapter('a')))
        model_args, data_args, *_ = get_train_args(cpu)
        loaded = load_tokenizer(model_args)
        tokenizer, processor = loaded['tokenizer'], loaded['processor']
        template = get_template_and_fix_tokenizer(tokenizer,data_args)
        lengths = []
        for row in rows:
            images = row['images']
            assert len(images)==1 and digest(Path(images[0]))==row['image_sha256']
            messages = template.mm_plugin.process_messages(copy.deepcopy(row['messages']),images,[],[],processor)
            ids, labels = template.encode_oneturn(tokenizer,messages)
            messages[-1]['content'] = 'LABEL_ISOLATION_CHECK'
            other, _ = template.encode_oneturn(tokenizer,messages)
            assert ids == other and final_choice(row['messages'][1]['content']) == row['answer']
            if template.efficient_eos:
                labels.append(tokenizer.eos_token_id)
            ids, _ = template.mm_plugin.process_token_ids(ids,None,images,[],[],tokenizer,processor)
            assert infer_seqlen(len(ids),len(labels),config['cutoff_len']) == (len(ids),len(labels)), row['id']
            lengths.append(dict(sample_id=row['id'],input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                                prompt_tokens=len(ids),label_tokens=len(labels)))
        datasets[config['eval_dataset']] = dict(n=len(rows),source_sha256=sha,rows=lengths,
                                               max_prompt_tokens=max(r['prompt_tokens'] for r in lengths))
        identities[split] = {r['id'] for r in rows}
        print(split,len(rows),'题 CPU 输入与标签核验通过',flush=True)
    assert not identities['val'] & identities['test']
    OUT.mkdir(parents=True,exist_ok=True)
    dump(PREFLIGHT,dict(protocol=PROTOCOL,datasets=datasets))


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(out, rows, split, model, source_sha256):
    """严格按末行外层选项判分，并与原始生成 Token 对齐。"""
    predictions = load_lines(out/'generated_predictions.jsonl')
    trace = load_lines(out/'generation_trace.jsonl')
    if len(rows) != len(predictions) or len(rows) != len(trace):
        raise ValueError('评测未生成所有题的预测和 Token 轨迹')
    scored = []
    for source,predicted,item in zip(rows,predictions,trace,strict=True):
        if (source['id'] != item['sample_id'] or source['image_sha256'] != item['image_sha256']
                or final_choice(predicted['label']) != source['answer']
                or predicted['predict'].strip() != item['raw_output'].strip()):
            raise ValueError(f'原题、金标或生成轨迹不一致：{source["id"]}')
        choice = final_choice(predicted['predict'])
        scored.append(dict(sample_id=source['id'],topic=source['topic'],gold=source['answer'],
            predicted_choice=choice,correct=choice==source['answer'],parsed=choice is not None,
            output=predicted['predict'],generated_tokens=item['generated_tokens'],finish_reason=item['finish_reason'],
            eos_seen=item['eos_seen'],input_ids_sha256=item['unpadded_input_ids_sha256']))
    n = len(scored)
    correct = sum(r['correct'] for r in scored)
    parsed = sum(r['parsed'] for r in scored)
    lengths = [r['generated_tokens'] for r in scored]
    truncations = sum(r['finish_reason']=='length' for r in scored)
    unknown_stop = sum(r['finish_reason']=='unknown_stop' for r in scored)
    framework = json.loads((out/'predict_results.json').read_text())
    by_topic = {}
    for topic in sorted({r['topic'] for r in scored}):
        subset = [r for r in scored if r['topic']==topic]
        by_topic[topic] = dict(n=len(subset),correct=sum(r['correct'] for r in subset))
    metrics = dict(model=model,split=split,n=n,correct=correct,accuracy=correct/n,
        parsed=parsed,parse_rate=parsed/n,truncated=truncations,unknown_stop=unknown_stop,
        truncation_rate=truncations/n,mean_generated_tokens=statistics.mean(lengths),
        p50_generated_tokens=statistics.median(lengths),p95_generated_tokens=sorted(lengths)[(95*n+99)//100-1],
        peak_vram_gib=max(r['peak_vram_gib'] for r in trace),predict_runtime_seconds=framework.get('predict_runtime'),
        protocol=PROTOCOL,source_sha256=source_sha256,by_topic=by_topic)
    (out/'scored_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in scored))
    dump(out/'answer_metrics.json',metrics)
    print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)


def predict(model, split, gpu):
    config, rows, sha = load_config(split)
    reference = json.loads(PREFLIGHT.read_text())['datasets'][config['eval_dataset']]
    if reference['source_sha256'] != sha or reference['n'] != len(rows):
        raise ValueError('注册数据与 CPU 预检不一致')
    uuid = subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    out = OUT / split / model
    config.update(adapter_name_or_path=str(adapter(model)),output_dir=str(out))
    out.mkdir(parents=True,exist_ok=False)
    path = out/'evaluation.yaml'
    path.write_text(yaml.safe_dump(config,sort_keys=False))
    environment = os.environ.copy()
    for key in ('WORLD_SIZE','RANK','LOCAL_RANK','MASTER_PORT','MASTER_ADDR','FORCE_TORCHRUN'):
        environment.pop(key,None)
    environment.update(CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
    subprocess.run([sys.executable,str(ROOT/'scripts/visualmath/predict_cross_dataset_lf.py'),
                    '--config',str(path),'--expected-gpu-uuid',uuid,'--preflight',str(PREFLIGHT)],
                   cwd=ROOT,env=environment,check=True)
    score(out,rows,split,model,sha)


def compare(split):
    """按题目 ID、标签和输入哈希配对 A 与 B，保留所有正确性翻转。"""
    outputs = [OUT/split/key for key in ('a','b')]
    a,b = [load_lines(out/'scored_predictions.jsonl') for out in outputs]
    pairs = []
    for x,y in zip(a,b,strict=True):
        if any(x[k]!=y[k] for k in ('sample_id','gold','input_ids_sha256')):
            raise ValueError(f'{split} 的 A/B 样本顺序或输入不同')
        pairs.append(dict(sample_id=x['sample_id'],topic=x['topic'],a_correct=x['correct'],b_correct=y['correct']))
    metrics = [json.loads((out/'answer_metrics.json').read_text()) for out in outputs]
    if not len(a) == len(b) == metrics[0]['n'] == metrics[1]['n'] or metrics[0]['source_sha256'] != metrics[1]['source_sha256']:
        raise ValueError('配对结果行数或数据版本不一致')
    b_gains = sum(not r['a_correct'] and r['b_correct'] for r in pairs)
    b_losses = sum(r['a_correct'] and not r['b_correct'] for r in pairs)
    differences = [int(r['b_correct'])-int(r['a_correct']) for r in pairs]
    rng = random.Random(42)
    bootstrap = [sum(rng.choices(differences,k=len(pairs)))/len(pairs) for _ in range(5000)]
    quantiles = statistics.quantiles(bootstrap,n=40,method='inclusive')
    report = dict(split=split,n=len(pairs),a=metrics[0],b=metrics[1],b_wrong_to_correct=b_gains,
                  b_correct_to_wrong=b_losses,delta_accuracy=(b_gains-b_losses)/len(pairs),
                  paired_bootstrap_95=[quantiles[0],quantiles[-1]],
                  pairs=pairs)
    dump(OUT/split/'comparison.json',report)
    print(split, 'A',f'{metrics[0]["correct"]}/{len(pairs)}','B',f'{metrics[1]["correct"]}/{len(pairs)}',
          'B错转对',b_gains,'B对转错',b_losses,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--model',choices=('a','b'))
    mode.add_argument('--compare',action='store_true')
    parser.add_argument('--split',choices=('val','test','both'),default='both')
    parser.add_argument('--gpu',type=int,help='物理 GPU 编号，A 默认 2，B 默认 3')
    args = parser.parse_args()
    if args.prepare_only:
        prepare()
    else:
        for split in ('val','test') if args.split=='both' else (args.split,):
            if args.compare:
                compare(split)
            else:
                predict(args.model,split,args.gpu if args.gpu is not None else (2 if args.model=='a' else 3))
