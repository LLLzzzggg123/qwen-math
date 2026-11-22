#!/usr/bin/env python3
"""P1/P2正式训练子进程：冻结输入、真实processor预检、复用已验收训练核心。"""
import argparse
import importlib.util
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

ROOT=Path(__file__).resolve().parents[2]
BUNDLE=ROOT/'outputs/logs/visualmath/grpo/process_reward_20261105'
DATA=ROOT/'datasets/manifests/visualmath/process_reward_v2_20261105'
sys.path.insert(0,str(ROOT))


def main():
    """每次训练新建目录；Smoke与正式权重隔离，正式训练从SFT B重新加载。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=['p1','p2'],required=True)
    parser.add_argument('--gpu',choices=['2','3'],required=True,help='vLLM导入要求数字GPU索引')
    parser.add_argument('--expected-gpu-uuid',help='worker核验的物理卡UUID，加载模型前再次核对')
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--max-steps',type=int)
    parser.add_argument('--prepare-only',action='store_true')
    cli=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',cli.run_name):
        parser.error('run-name不合法')
    os.environ.update(CUDA_VISIBLE_DEVICES='' if cli.prepare_only else cli.gpu,
        VLLM_PLUGINS='lora_filesystem_resolver',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',IMAGE_MAX_TOKEN_NUM='576',IMAGE_MIN_TOKEN_NUM='1',
        MPLCONFIGDIR='/tmp/matplotlib-visualmath-grpo',HF_HOME=str(ROOT/'.cache/huggingface'),
        HF_DATASETS_CACHE=str(ROOT/'.cache/huggingface/datasets'),MODELSCOPE_CACHE=str(ROOT/'.cache/modelscope'),
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    spec=importlib.util.spec_from_file_location('frozen_final_train_core',BUNDLE/'train_core.py')
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    run=ROOT/'results/visualmath/grpo'/cli.run_name
    output=ROOT/'models/adapters/visualmath/grpo'/cli.run_name
    if run.exists() or output.exists():
        raise FileExistsError('run-name已使用，拒绝覆盖')
    run.mkdir(parents=True)
    try:
        manifest=json.loads((DATA/'manifest.json').read_text())
        for name,expected in manifest['files_sha256'].items():
            if core.sha256(DATA/name)!=expected:
                raise ValueError('冻结数据已变化：'+name)
        rows={s:[json.loads(l) for l in (DATA/f'{s}.jsonl').read_text().splitlines()]
              for s in ['train','validation']}
        if {s:len(v) for s,v in rows.items()}!=manifest['counts']:
            raise ValueError('样本数与清单不一致')
        for s,examples in rows.items():
            for r in examples:
                if r['source_split']!=s or len(r['messages'])!=1 or r['messages'][0]['role']!='user':
                    raise ValueError('生成输入混入参考回答或划分异常')
                label=json.loads(r['process_spec'])
                if label['outer_gold']!=r['solution'] or core.sha256(r['images'][0])!=label['image_sha256']:
                    raise ValueError('标签或图像变化')
            shutil.copy2(DATA/f'{s}.jsonl',run/f'{s}.jsonl')
        core.save_json(run/'data_manifest.json',manifest)
        config=json.loads((ROOT/f'configs/visualmath/grpo/process_v2_{cli.experiment}.json').read_text())
        config['model']=str(ROOT/config['model'])
        for key in ['adapters','ref_adapters','external_plugins']:
            config[key]=[str(ROOT/p) for p in config[key]]
        config.update(dataset=[str(run/'train.jsonl')],val_dataset=[],eval_strategy='no',
            output_dir=str(run/'args_check') if cli.prepare_only else str(output),use_cpu=cli.prepare_only)
        if cli.max_steps is not None:
            config['max_steps']=cli.max_steps
        if cli.prepare_only:
            config['torch_dtype']='float32'
        core.save_json(run/'resolved_config.json',config)
        if version('trl')!='0.29.1' or version('peft')!='0.17.1':
            raise ValueError('环境版本不符，不允许临时升级')
        import src.visualmath.rewards.ms_swift_plugin
        from swift.arguments import RLHFArguments
        args=RLHFArguments(**config)
        core.preflight(args,rows,run)
        tracked=[Path(__file__),BUNDLE/'train_core.py',DATA/'manifest.json',
            ROOT/f'configs/visualmath/grpo/process_v2_{cli.experiment}.json',
            ROOT/'src/visualmath/rewards/span_process.py',ROOT/'src/visualmath/rewards/span_process_plugin.py',
            ROOT/'src/visualmath/rewards/structured.py',ROOT/'src/visualmath/rewards/loop_detection.py',
            ROOT/'src/visualmath/rewards/loop_plugin.py',ROOT/'src/visualmath/rewards/ms_swift_plugin.py',
            ROOT/'repos/ms-swift/swift/rlhf_trainers/grpo_trainer.py',
            ROOT/'repos/ms-swift/swift/rl_core/advantage.py',
            Path(args.adapters[0])/'adapter_model.safetensors']
        source={str(p):core.sha256(p) for p in tracked}
        core.save_json(run/'run_manifest.json',dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            experiment=cli.experiment,gpu=cli.gpu,counts=manifest['counts'],sha256=source,
            versions={p:version(p) for p in ['torch','transformers','trl','peft','ms-swift']},
            initialization='fresh SFT B; never initialize from Smoke or prior GRPO',
            reference=str(args.ref_adapters[0]),human_reviewed=False,no_test_read=True,
            prepare_only=cli.prepare_only,smoke=cli.max_steps is not None))
        if cli.prepare_only:
            core.save_json(run/'status.json',dict(status='prepared_only',training_started=False))
            return
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('只允许一张已绑定的可用GPU')
        actual_uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
        if cli.expected_gpu_uuid and actual_uuid!=cli.expected_gpu_uuid.removeprefix('GPU-'):
            raise ValueError('CUDA编号映射到的UUID与物理卡不一致，拒绝加载模型')
        core.save_json(run/'gpu_binding.json',dict(cuda_visible_devices=cli.gpu,
            expected_physical_gpu_uuid=cli.expected_gpu_uuid,actual_gpu_uuid=actual_uuid))
        torch.cuda.reset_peak_memory_stats()
        print(f'{cli.experiment}: {len(rows["train"])}Train / {len(rows["validation"])}Val metadata; native eval disabled',flush=True)
        core.run_training(args,run)
        for p,h in source.items():
            if core.sha256(p)!=h:
                raise ValueError('运行期间输入/代码/参考权重变化：'+p)
    except BaseException:
        (run/'error.log').write_text(traceback.format_exc())
        core.save_json(run/'status.json',dict(status='failed',error_log=str(run/'error.log')))
        raise


if __name__=='__main__':
    main()
