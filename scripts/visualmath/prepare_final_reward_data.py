#!/usr/bin/env python3
"""创建最后两组的独立p3数据、类型标签和反例检查，不读取Test、不启动GPU。"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.visualmath.rewards.typed_structured import assess, infer_type, typed_equal

SOURCE = ROOT/'datasets/manifests/visualmath/reward_v3/expanded_256_64_20261104'
TARGET = ROOT/'datasets/manifests/visualmath/reward_v4_final_20261105'
REVIEW = ROOT/'outputs/logs/visualmath/grpo/final_reward_20261105/review'
EXCLUDE = {
    'mathematics-111': '配方后a,b,c未限定整数/保留首项系数，91依赖额外约定；本轮不对歧义数学结果给奖励。',
    'mathematics-1929': 'share of high points对并列/独占最高的解释边界，已有优先复核标记；本轮隔离。',
}


def digest(path):
    """对文件分块计算SHA256，不把大Parquet整体读入RAM。"""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    """保存单个可审计JSON记录。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def write_rows(path, rows):
    """固定顺序输出JSONL，评测依照相同顺序进行逐题对齐。"""
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))


def prompt(raw, label):
    """原图、context、问题与外层选项完整保留；仅追加无答案的事实问题。"""
    parts = ['<image>', 'Solve the image problem and the requested image-reading checks. '
             'Explain your reasoning briefly. For a True/False TEXT question, first solve the image '
             'problem, then judge the statement. Map the image choice to the original TEXT choice.']
    if raw['context']:
        parts.extend(['Context:', raw['context']])
    parts.extend(['Question:', raw['question'], 'TEXT choices:'])
    parts.extend(f'{chr(65+i)}. {c}' for i,c in enumerate(raw['choices']))
    parts.append('Image-reading checks (each answer goes in its requested f-key):')
    parts.extend(f"{f['key']}: {f['query']}" for f in label['visual_facts'])
    parts.append('End with exactly these four fields, each on its own line. '
                 'Use one short value per fact; do not list multiple guesses. '
                 'MATH_ANSWER is the actual mathematical result, not a choice letter. '
                 'Keep leading zeros in digit strings and use explicit base suffixes for nondecimal answers.\n'
                 'VISUAL_FACTS: {"f1": "value", "f2": "value", ...}\n'
                 'MATH_ANSWER: <actual mathematical result>\n'
                 'IMAGE_CHOICE: <image choice letter, or NA if none>\n'
                 'FINAL_ANSWER: <original TEXT choice letter>')
    return '\n\n'.join(parts)


def canonical(label):
    """构造真值回答用于接口检查；绝不作为模型输入。"""
    return ('VISUAL_FACTS: '+json.dumps({f['key']:f['value'] for f in label['visual_facts']})+
            '\nMATH_ANSWER: '+label['math_gold']+'\nIMAGE_CHOICE: '+
            (label['image_choice_gold'] or 'NA')+'\nFINAL_ANSWER: '+label['outer_gold'])


def main():
    """原始字段/图片核验、类型检查、显式隔离、冻结两组共同数据。"""
    if TARGET.exists():
        raise FileExistsError('本版数据已存在，拒绝覆盖')
    TARGET.mkdir(parents=True)
    spec = importlib.util.spec_from_file_location('old_audit', SOURCE/'build_dataset.py')
    audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
    old_manifest = json.loads((SOURCE/'manifest.json').read_text())
    original_hashes = {str(p.relative_to(ROOT)):digest(p) for p in SOURCE.iterdir() if p.is_file()}
    all_labels, runtime, lf, review_log, selected_raw = {}, {}, [], [], []
    for split, count in [('train',256),('validation',64)]:
        labels = [json.loads(l) for l in (SOURCE/f'{split}_annotations.jsonl').read_text().splitlines()]
        assert len(labels) == count
        raws = json.loads((ROOT/f'datasets/processed/visualmath/sft/llamafactory_cot_v2/m3cot_math_cot_v2_{split}.json').read_text())
        by_id = {r['original_id']:r for r in raws}
        all_labels[split],runtime[split] = [],[]
        for i, original in enumerate(labels):
            raw = by_id[original['original_id']]
            selected_raw.append(raw)
            label = copy.deepcopy(original)
            assert label['outer_gold'] == raw['answer'] and digest(raw['images'][0]) == label['image_sha256']
            _, outer = audit.outer_answer(raw, label)
            assert outer == raw['answer']
            global_index = i if split == 'train' else 256+i
            sheet = REVIEW/f'page_{global_index//12:02}.jpg'
            assert sheet.exists()
            review_log.append(dict(original_id=label['original_id'],split=split,
                image_sha256=label['image_sha256'],evidence_sheet=str(sheet.relative_to(ROOT)),
                sheet_sha256=digest(sheet),reviewer='assistant',human_reviewed=False,
                review_scope='second image/slot/source/choice check; prior proof retained, not a new expert proof',
                excluded_reason=EXCLUDE.get(label['original_id'])))
            if label['original_id'] in EXCLUDE:
                continue
            label['schema_version'] = 'reward-v4-final-p3'
            label['math_answer_type'] = infer_type(label['math_gold'], label.get('math_answer_type'))
            label['second_review'] = review_log[-1]
            for fact in label['visual_facts']:
                fact['value_type'] = infer_type(fact['value'], fact.get('value_type'))
                # 两道Val的题干已完整提供这些数值，不能把复述文字算作读图。
                fact['source'] = 'text' if label['original_id'] in {'mathematics-173','mathematics-596'} else 'image'
                fact['evidence'] = str(sheet.relative_to(ROOT))
                q = fact['query'].lower()
                # 指明是截图文字、表格还是实际图形位置/标记；本字段不改变数值奖励。
                fact['perception_kind'] = ('table_reading' if label['original_id'] in
                    {'mathematics-1487','mathematics-1766','mathematics-1700','mathematics-1927'} else
                    'diagram_grounding' if any(t in q for t in ['which point','what letter','labels','marked at',
                        'which segment','which side','circle center','letter marks','which line']) else 'image_text_ocr')
                if 'degrees' in q:
                    fact['unit'] = 'degree'
            result = assess(canonical(label),label)
            assert result['inner_reward'] == 1 and all(result['fact_correct'].values()), (label['original_id'],result)
            assert assess('VISUAL_FACTS: {}\nMATH_ANSWER: __wrong__\nIMAGE_CHOICE: ?\nFINAL_ANSWER: ?',label)['inner_reward'] == 0
            user = prompt(raw,label)
            assert label['proof_zh'] not in user and 'math_gold' not in user and user.count('<image>') == 1
            row = dict(messages=[dict(role='user',content=user)],images=raw['images'],solution=raw['answer'],
                sample_id=raw['id'],source_split=split,topic=raw['topic'],source_file=raw['original_file'],
                source_row=raw['row_index'],reward_labels=json.dumps(label,ensure_ascii=False))
            all_labels[split].append(label);runtime[split].append(row)
            if split == 'validation':
                lf.append(dict(id=raw['id'],messages=[dict(role='user',content=user),
                    dict(role='assistant',content=canonical(label))],images=raw['images'],
                    answer=raw['answer'],topic=raw['topic']))
        write_rows(TARGET/f'{split}_annotations.jsonl',all_labels[split])
        write_rows(TARGET/f'{split}.jsonl',runtime[split])
    raw_hashes = audit.verify_sources(selected_raw)
    a,b=({r['sample_id'] for r in runtime[s]} for s in ['train','validation'])
    assert not a & b
    image_sets=[{r['image_sha256'] for r in all_labels[s]} for s in ['train','validation']]
    assert not image_sets[0] & image_sets[1]
    # 相同规范化题干+图片身份的重复；语义近重复不能只靠此检查证明消失。
    fingerprints=[{hashlib.sha256((r['messages'][0]['content']+digest(r['images'][0])).encode()).hexdigest()
                   for r in runtime[s]} for s in ['train','validation']]
    assert not fingerprints[0] & fingerprints[1]
    write_rows(TARGET/'validation_lf.jsonl',lf)
    write_rows(TARGET/'review_records.jsonl',review_log)
    write_json(TARGET/'exclusions.json',EXCLUDE)
    write_json(TARGET/'dataset_info.json',{'reward_v4_validation':dict(file_name='validation_lf.jsonl',
        formatting='sharegpt',columns=dict(messages='messages',images='images'),
        tags=dict(role_tag='role',content_tag='content',user_tag='user',assistant_tag='assistant'))})
    cases=[('120/2','60','expression',True),('sqrt(3600)','60','expression',True),
           ('50','60','expression',False),('110111002','11011100_2','base_n_string',False),
           ('220','11011100_2','base_n_string',False),('11011100','11011100_2','base_n_string',True),
           ('2','02','digit_string',False),('02','02','digit_string',True),
           ('(1/2,0.6)','(1/2,3/5)','tuple',True),('(0.6,1/2)','(1/2,3/5)','tuple',False),
           ('((0,3),(0,-1))','((0,3),(0,-1))','matrix',True),
           ('((0,3),(0,1))','((0,3),(0,-1))','matrix',False),
           ('(-inf,1)','(-inf,1]','interval_exact',False),
           ('1_000','1000','expression',False),('__import__("os")','1','expression',False)]
    for p,g,k,want in cases:
        assert typed_equal(p,g,k)[0] == want,(p,g,k)
    for l in all_labels['train']+all_labels['validation']:
        bad=canonical(l).replace('VISUAL_FACTS: ', 'VISUAL_FACTS: {"f1":"x","f1":"y"}\nIGNORED: ',1)
        assert assess(bad,l)['visual_reward'] == 0
        assert assess(canonical(l)+'\nMATH_ANSWER: '+l['math_gold'],l)['math_correct'] is False
    assert all(digest(ROOT/p)==h for p,h in original_hashes.items())
    write_json(TARGET/'reward_checks.json',dict(passed=True,typed_examples=len(cases),
        canonical=len(all_labels['train'])+len(all_labels['validation']),
        duplicate_field_and_key_checks=True,source_field_and_image_verified=320,old_files_unchanged=True))
    files=[p for p in TARGET.iterdir() if p.is_file()]
    manifest=dict(counts={s:len(v) for s,v in runtime.items()},excluded=EXCLUDE,
        initial_pool={'train':256,'validation':64},human_reviewed=False,no_test_read=True,
        prompt_version='p3-single-instruction',training_ready=True,
        topic_counts={s:dict(Counter(r['topic'] for r in v)) for s,v in runtime.items()},
        fact_source_counts={s:dict(Counter(f['source'] for l in ls for f in l['visual_facts'])) for s,ls in all_labels.items()},
        math_type_counts={s:dict(Counter(l['math_answer_type'] for l in ls)) for s,ls in all_labels.items()},
        no_image_fact_ids=[l['sample_id'] for ls in all_labels.values() for l in ls
                           if not any(f['source']=='image' for f in l['visual_facts'])],
        source_files_sha256=original_hashes,raw_parquet_sha256=raw_hashes,
        files_sha256={p.name:digest(p) for p in files},
        limitations=['AI-only review; prior proofs retained, no human certification',
                    'ID/image/exact checks do not prove absence of semantic near duplicates',
                    'interval/relation/text/large-power rely on exact normalization or explicit aliases'])
    write_json(TARGET/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ['counts','excluded','fact_source_counts','math_type_counts','no_image_fact_ids']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
