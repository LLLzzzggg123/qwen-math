"""用固定参数启动合并后的独立模型，量化方式从 config.json 自动识别。"""
import argparse
import json
import os
import subprocess
from datetime import datetime

from common import ADAPTER_SHA, MODELS, RESULTS, ROOT, TEMPLATE, dump, gpu, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=MODELS)
    parser.add_argument("--gpu", type=int, choices=[2, 3], default=2)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    gpu(args.gpu)
    model = MODELS[args.method]
    name = "grpo-b-" + args.method
    python = ROOT / "envs/vlm-infer/bin/python"
    cmd = [str(python), "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", name, "--host", "127.0.0.1", "--port", str(args.port),
           "--dtype", "bfloat16", "--max-model-len", "8192", "--gpu-memory-utilization", "0.5",
           "--max-num-seqs", "8", "--max-num-batched-tokens", "2048", "--seed", "42",
           "--enforce-eager", "--no-enable-prefix-caching", "--generation-config", "vllm",
           "--limit-mm-per-prompt", '{"image":1,"video":0}', "--chat-template", str(TEMPLATE),
           "--chat-template-content-format", "openai"]
    if args.dry_run:
        print(cmd)
        return
    info = json.loads((model / "experiment.json").read_text())
    if info["adapter_sha256"] != ADAPTER_SHA or info["method"] != args.method:
        raise ValueError("模型来源或量化方案不符")
    used = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits"], text=True)
    if int(used) >= 1024:
        raise RuntimeError(f"GPU {args.gpu} 已用 {used.strip()} MiB，请选择空闲卡")
    run = RESULTS / "servers" / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    run.mkdir(parents=True)
    dump(run / "config.json", dict(url=f"http://127.0.0.1:{args.port}", profile=False, name=name,
         gpu=args.gpu, command=cmd, model=info, template_sha256=sha(TEMPLATE), config_sha256=sha(model/"config.json")))
    print(f"服务记录目录 {run}", flush=True)
    print(f"启动进度见 {run / 'server.log'}，按 Ctrl+C 停止", flush=True)
    os.environ["VLLM_API_KEY"] = os.environ.get("VISUALMATH_API_KEY", "visualmath-local")
    with (run / "server.log").open("x") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.execv(python, cmd)


if __name__ == "__main__":
    main()
