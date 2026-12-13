#!/usr/bin/env python3
"""调用原LlamaFactory预测，只观察generate原始Token，不改源码、采样或模型输出。"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'repos/LlamaFactory/src'))


def main():
    """生成前确认纯预测；逐批落盘真实Token、EOS、GPU绑定和输入哈希。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--expected-gpu-uuid',required=True)
    p.add_argument('--preflight',type=Path,help='可选的同协议输入校验记录')
    cli=p.parse_args()
    import yaml
    cfg=yaml.safe_load(cli.config.read_text())
    assert cfg['do_predict'] and not cfg['do_train'] and not cfg.get('do_eval',False)
    assert cfg['do_sample'] is False and cfg['max_new_tokens']==4096
    assert os.environ['CUDA_VISIBLE_DEVICES']==cli.expected_gpu_uuid
    directory=Path(cfg['dataset_dir'])
    registered=json.loads((directory/'dataset_info.json').read_text())
    data=json.loads((directory/registered[cfg['eval_dataset']]['file_name']).read_text())
    if cfg.get('max_samples',100000)<len(data):data=data[:cfg['max_samples']]
    output=Path(cfg['output_dir']);output.mkdir(parents=True,exist_ok=True)
    target=output/'generation_trace.jsonl'
    assert not target.exists(),'拒绝覆盖轨迹'
    import torch
    assert torch.cuda.device_count()==1 and torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    from llamafactory.train.tuner import run_exp
    from src.visualmath.eval.cross_dataset import LOGS
    expected=json.loads((cli.preflight or LOGS/'preflight.json').read_text())['datasets'][cfg['eval_dataset']]['rows'][:len(data)]
    assert [r['id'] for r in data]==[r['sample_id'] for r in expected]
    original_prediction=CustomSeq2SeqTrainer.prediction_step
    cursor=0

    def prediction(self,model,inputs,prediction_loss_only,ignore_keys=None,**gen_kwargs):
        """临时包装本批model.generate；原调用参数与返回对象逐字/逐Tensor保留。"""
        nonlocal cursor
        start=cursor;batch_size=inputs['input_ids'].shape[0]
        assert start+batch_size<=len(data)
        if start==0:
            assert len(self.eval_dataset)==len(data),'LF加载器丢题/多题'
            for i,row in enumerate(data):
                loaded=self.eval_dataset[i]
                images=[x.get('path') if isinstance(x,dict) else x for x in loaded['images']]
                assert images==row['images'],'LF图像来源或顺序不一致'
                h=hashlib.sha256(json.dumps([int(t) for t in loaded['input_ids']]).encode()).hexdigest()
                assert h==expected[i]['input_ids_sha256'],'LF实际预处理输入不同或被截断'
            (output/'dataset_loading_audit.json').write_text(json.dumps(dict(n=len(data),images_and_order_verified=True,
                input_ids_equal_CPU_preflight=True),indent=2)+'\n')
        actual_generate=model.generate;calls=0
        def generate(*args,**kwargs):
            """在HF/Trainer后续补pad、LF抹prompt之前复制原始生成序列。"""
            nonlocal cursor,calls
            calls+=1;assert calls==1
            assert 'labels' not in kwargs,'参考答案不得传入generate'
            prompt=kwargs.get('input_ids',kwargs.get('inputs',args[0] if args else None))
            assert prompt is not None and prompt.ndim==2 and prompt.shape[0]==batch_size
            assert 'pixel_values' in kwargs and 'image_grid_thw' in kwargs,'图片张量未进入生成'
            settings=kwargs.get('generation_config',model.generation_config)
            def setting(key):return kwargs.get(key,getattr(settings,key,None))
            assert setting('do_sample') is False and setting('max_new_tokens')==4096
            eos=setting('eos_token_id');eos=[eos] if isinstance(eos,int) else list(eos)
            width=prompt.shape[1]
            before_ids=prompt.detach().cpu().tolist()
            grids=kwargs['image_grid_thw'].detach().cpu().tolist()
            assert len(grids)==batch_size,'每题应有一张实际图片'
            masks=kwargs['attention_mask'].detach().cpu().tolist()
            unpadded=[[tok for tok,m in zip(ids,mask) if m] for ids,mask in zip(before_ids,masks)]
            for i,ids in enumerate(unpadded):
                assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()==expected[start+i]['input_ids_sha256'],'generate输入不同'
            torch.cuda.synchronize();t=time.perf_counter()
            result=actual_generate(*args,**kwargs)
            torch.cuda.synchronize();elapsed=time.perf_counter()-t
            sequences=(result.sequences if hasattr(result,'sequences') else result).detach().cpu().tolist()
            assert len(sequences)==batch_size
            records=[]
            for i,sequence in enumerate(sequences):
                assert sequence[:width]==before_ids[i],'generate输出前缀不同'
                padded_response=sequence[width:]
                eos_index=next((j for j,tok in enumerate(padded_response) if tok in eos),None)
                ids=padded_response[:eos_index+1] if eos_index is not None else padded_response
                reason='eos' if eos_index is not None else ('length' if len(ids)==4096 else 'unknown_stop')
                row=data[start+i]
                records.append(dict(sample_id=row['id'],dataset=row.get('dataset',cfg['eval_dataset']),batch_start=start,
                    prompt_tokens_with_padding=width,input_ids_sha256=hashlib.sha256(json.dumps(before_ids[i]).encode()).hexdigest(),
                    unpadded_input_ids_sha256=expected[start+i]['input_ids_sha256'],
                    image_sha256=row['image_sha256'],response_token_ids=ids,generated_tokens=len(ids),
                    image_grid_thw=grids[i],
                    eos_seen=eos_index is not None,eos_token_id=ids[-1] if eos_index is not None else None,
                    effective_eos_ids=eos,finish_reason=reason,batch_seconds=elapsed,
                    amortized_seconds=elapsed/batch_size,peak_vram_gib=torch.cuda.max_memory_allocated()/1024**3,
                    raw_output=self.processing_class.decode(ids,skip_special_tokens=True),
                    cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],generation_observed_not_modified=True))
            with target.open('a') as f:
                for row in records:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            cursor+=batch_size
            return result
        model.generate=generate
        try:
            result=original_prediction(self,model,inputs,prediction_loss_only,ignore_keys=ignore_keys,**gen_kwargs)
            assert calls==1
            return result
        finally:model.generate=actual_generate
    CustomSeq2SeqTrainer.prediction_step=prediction
    try:run_exp(args=cfg)
    finally:CustomSeq2SeqTrainer.prediction_step=original_prediction
    assert cursor==len(data),(cursor,len(data))
    (output/'generation_audit.json').write_text(json.dumps(dict(n=cursor,generation_parameters_unchanged=True,
        labels_absent_from_generate=True,images_present_in_generate=True,actual_token_trace=True,
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']),indent=2)+'\n')


if __name__=='__main__':main()
