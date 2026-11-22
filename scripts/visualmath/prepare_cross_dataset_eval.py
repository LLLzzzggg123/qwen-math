#!/usr/bin/env python3
"""注册两套跨来源Test及4道非Test开发题；原图/字段可追溯，不加载模型。"""
from __future__ import annotations

import io
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.visualmath.eval.cross_dataset import DATA,LOGS,digest,save,write_rows,self_check,plain
from src.visualmath.eval.baseline import CHOICE
from src.visualmath.eval.baseline_runner import resource_revision

FINAL=('Explain your reasoning, then end your response with exactly one final non-empty line: '
       'FINAL_ANSWER: <answer>. For a single-choice question, use only its option letter. '
       'If the question explicitly requests multiple choices, use only the selected letters separated by commas. '
       'For other questions, use only the requested value, expression or list, following the stated precision and units. '
       'Do not include alternatives or additional text after that line.')


def raw_rows(path):
    """流式读Parquet，保留原始行号。"""
    offset=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for i,row in enumerate(batch.to_pylist(),offset):yield i,row
        offset+=batch.num_rows


def main():
    """先独立构建，所有原始图片、划分、标签和重复检查通过才发布。"""
    plan_path=ROOT/'configs/visualmath/inference/cross_dataset/plan_v1.json'
    plan=json.loads(plan_path.read_text());assert plan['scope_revision']==3
    assert len(plan['models'])==2 and plan['total_predictions']==3576
    assert not DATA.exists(),'目标数据已存在，拒绝覆盖'
    LOGS.mkdir(parents=True,exist_ok=True)
    train_path=ROOT/'datasets/processed/visualmath/sft/llamafactory_cot_v2/m3cot_math_cot_v2_train.json'
    train=json.loads(train_path.read_text());assert len(train)==812
    trained={r['image_sha256'] for r in train}
    registry={};allrows={};provenance={};source_hashes={str(train_path):digest(train_path)}
    DATA.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cross-eval-',dir=DATA.parent) as tmp:
        stage=Path(tmp)
        def register_image(blob,group):
            """保留图片原始字节；尺寸和解码状态仅检查，不重采样。"""
            assert blob,'缺图不能静默丢题'
            blob=bytes(blob);sha=__import__('hashlib').sha256(blob).hexdigest()
            with Image.open(io.BytesIO(blob)) as im:
                dimensions=list(im.size);ext=(im.format or 'png').lower();im.verify()
            relative=Path('images')/group/(sha+'.'+ext)
            path=stage/relative;path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():path.write_bytes(blob)
            return str(DATA/relative),sha,dimensions
        def make(row,group,sid,index,path,query,question_type,answer_type,gold,choices,blob,metadata=None,**extra):
            """参考答案仅在assistant标签/评分侧，不进入user输入。"""
            image,sha,size=register_image(blob,group)
            if group!='development_smoke' and sha in trained:raise ValueError('与实际训练图像精确重叠：'+sid)
            letters=[chr(65+j) for j in range(len(choices))] if choices else []
            is_gold_set=False
            if question_type=='choice':
                if group=='mathvista_testmini':
                    gold_letters=[letters[j] for j,c in enumerate(choices) if str(c).strip()==str(gold).strip()]
                else:
                    # MathVerse选项本就在题干中，不重复拼入另一个选项层。
                    options={}
                    if not letters:
                        for match in re.finditer(r'(?m)^\s*\(?([A-Z])\)?\s*[:.)]\s*([^\n]*)',query):
                            letter,value=match[1],match[2]
                            if letter in options:assert plain(options[letter])==plain(value),(sid,'同字母选项内容冲突')
                            options[letter]=value
                        letters=sorted(options)
                    else:options=dict(zip(letters,choices))
                    match=CHOICE.fullmatch(str(gold).strip())
                    if match:gold_letters=[match[1].upper()]
                    elif re.fullmatch(r'[A-Z](?:\s*[,\n]\s*[A-Z])+',str(gold).strip()):
                        gold_letters=sorted(set(re.findall('[A-Z]',str(gold))))
                        is_gold_set=True
                    else:
                        gold_letters=[k for k,v in options.items() if plain(v).casefold()==plain(gold).casefold()]
                    # 某些Vision Dominant选项在图片或行内，文本未能完整列举。
                    # 这时不猜选项数量，单字母仍直接和已给标签比较；不重写原题。
                    if not letters or (gold_letters and any(k not in letters for k in gold_letters)):
                        letters=list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
                assert gold_letters and all(x in letters for x in gold_letters),(sid,'选项映射失败')
                multi_select=is_gold_set and bool(re.search(r'choose\s*(?:2|two)|which\s+two',query,re.I))
                if is_gold_set:assert multi_select,(sid,'多选需题干明确要求')
                target=','.join(gold_letters) if multi_select else gold_letters[0]
            else:gold_letters=[];target=str(gold).replace('\r','').replace('\n','; ')
            user='<image>\n'+str(query).strip()+'\n\n'+FINAL
            assert user.count('<image>')==1 and 'FINAL_ANSWER:' in user
            result=dict(id=sid,split='development' if group=='development_smoke' else 'testmini',
                usage='evaluation_only',dataset=group,source_file=str(path.relative_to(ROOT)),source_row=index,
                messages=[dict(role='user',content=user),dict(role='assistant',content='FINAL_ANSWER: '+target)],
                images=[image],image_sha256=sha,image_dimensions=size,question_type=question_type,
                answer_type=answer_type,gold=str(gold),valid_choice_letters=letters,gold_choice_letters=gold_letters,
                choices=choices,metadata=metadata or {},**extra)
            result['multi_select']=multi_select if question_type=='choice' else False
            if question_type!='choice' and '\n' in str(gold):
                result['gold_review_required']='原始自由答案含多行，不能擅自认定是重复值或有序多结果；保留原标注，判等待复核'
            if question_type=='choice':result['label_mapping']=dict(original_gold=str(gold),letters=gold_letters,multi_select=result['multi_select'])
            provenance[sid]={k:v for k,v in row.items() if k not in ['image','decoded_image','images','messages']}
            return result
        for d in plan['datasets']:
            group=d['key'];source=ROOT/d['source'];assert digest(source)==d['source_sha256']
            source_hashes[str(source)]=d['source_sha256'];records=[]
            for index,row in raw_rows(source):
                if group=='mathvista_testmini':
                    qt='choice' if row['question_type']=='multi_choice' else 'free_form'
                    records.append(make(row,group,'mathvista:'+str(row['pid']),index,source,row['query'],qt,
                        row['answer_type'],row['answer'],list(row.get('choices') or []),row['decoded_image']['bytes'],
                        metadata=row.get('metadata'),unit=row.get('unit'),precision=int(row['precision']) if row.get('precision') is not None else None,
                        source_revision=resource_revision('AI4Math/MathVista')))
                else:
                    if row['problem_version']!='Vision Dominant':continue
                    records.append(make(row,group,'mathverse:'+str(row['sample_index']),index,source,row['query_cot'],
                        'choice' if row['question_type']=='multi-choice' else 'free_form','inferred',row['answer'],[],row['image']['bytes'],
                        metadata=row.get('metadata'),unit=None,precision=None,problem_index=str(row['problem_index']),
                        problem_version=row['problem_version'],source_revision=resource_revision('AI4Math/MathVerse')))
            assert len(records)==d['n'] and len({r['id'] for r in records})==d['n']
            if group.startswith('mathverse'):assert len({r['problem_index'] for r in records})==788
            allrows[group]=records
        # 开发题来自原有Validation；不拿新Benchmark输出选择参数或修改判分。
        dev=[]
        path=ROOT/'datasets/processed/visualmath/sft/llamafactory_cot_v2/m3cot_math_cot_v2_validation.json'
        source_hashes[str(path)]=digest(path)
        for i,row in enumerate(json.loads(path.read_text())[:2]):
            q=(('Context: '+row['context']+'\n') if row['context'] else '')+row['question']+'\nChoices:\n'+ '\n'.join(f'{chr(65+j)}. {c}' for j,c in enumerate(row['choices']))
            dev.append(make(row,'development_smoke','development:'+row['id'],i,path,q,'choice','text',row['answer'],row['choices'],Path(row['images'][0]).read_bytes(),unit=None,precision=None))
        path=ROOT/'datasets/raw/visualmath/geometry3k/data/validation-00000-of-00001.parquet'
        source_hashes[str(path)]=digest(path)
        for i,row in raw_rows(path):
            if i>=2:break
            dev.append(make(row,'development_smoke','development:geometry3k:'+str(i),i,path,row['problem'].replace('<image>','').strip(),
                'free_form','inferred',row['answer'],[],row['images'][0]['bytes'],unit=None,precision=None))
        allrows['development_smoke']=dev
        for group,records in allrows.items():
            save(stage/(group+'.json'),records)
            registry[group]=dict(file_name=group+'.json',formatting='sharegpt',
                columns=dict(messages='messages',images='images'),
                tags=dict(role_tag='role',content_tag='content',user_tag='user',assistant_tag='assistant'))
        save(stage/'dataset_info.json',registry);save(stage/'source_fields.json',provenance)
        save(stage/'scorer_self_check.json',self_check())
        vista={r['image_sha256'] for r in allrows['mathvista_testmini']};verse={r['image_sha256'] for r in allrows['mathverse_vision_dominant']}
        source_hashes[str(plan_path)]=digest(plan_path)
        manifest=dict(protocol='cross-dataset-local-v1',counts={k:len(v) for k,v in allrows.items()},
            source_sha256=source_hashes,model_input='provider query plus fixed FINAL_ANSWER instruction; no gold/rationale',
            final_instruction=FINAL,exact_image_overlap_actual_train={k:0 for k in allrows if k!='development_smoke'},
            cross_benchmark_image_overlap=len(vista&verse),near_duplicate_review='prior audit candidates retained; not fully certified',
            types={k:dict(Counter(r['question_type'] for r in v)) for k,v in allrows.items()},
            files_sha256={str(p.relative_to(stage)):digest(p) for p in stage.rglob('*') if p.is_file()},
            official_leaderboard_score=False,external_judge_api=False)
        for p,h in source_hashes.items():assert digest(p)==h
        save(stage/'manifest.json',manifest);stage.rename(DATA)
    print(json.dumps({k:manifest[k] for k in ['counts','types','exact_image_overlap_actual_train','cross_benchmark_image_overlap']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
