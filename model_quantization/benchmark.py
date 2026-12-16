"""复用 deploy/bench.py。固定 32 道验证题，按并发档位各测三轮。"""
import argparse
import json
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

from common import RESULTS, ROOT, dump, picture, rows, sha, user_input


def resources(log):
    """vLLM 启动时报告的加载开销和 KV 容量。"""
    text = log.read_text()
    loaded = re.search(r"Model loading took ([\d.]+) GiB and ([\d.]+) seconds", text)
    cache = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
    return dict(load_gib=float(loaded[1]) if loaded else None, load_seconds=float(loaded[2]) if loaded else None,
                kv_tokens=int(cache[1].replace(",", "")) if cache else None)


def measure(command, gpu, path):
    """独立采样整卡显存和利用率，包含本轮预热。"""
    query = ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits", "--loop-ms=500"]
    with path.open("x") as file:
        monitor = subprocess.Popen(query, stdout=file)
        try:
            subprocess.run(command, check=True)
        finally:
            monitor.terminate()
            monitor.wait()
    samples = [list(map(int, line.split(","))) for line in path.read_text().splitlines() if re.fullmatch(r"\d+,\s*\d+", line)]
    if not samples:
        raise RuntimeError(f"没有采集到 GPU 数据：{path}")
    return dict(peak_gpu_mib=max(m for m, _ in samples), mean_util=statistics.mean(u for _, u in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path, help="serve.py 输出的记录目录")
    args = parser.parse_args()
    server = json.loads((args.server / "config.json").read_text())
    out = RESULTS / "performance" / f"{server['name']}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    dump(out / "resources.json", dict(**resources(args.server / "server.log"), model=server["model"]))
    # 复用同一图像处理。bench 的 prepare() 会剥掉首个 <image> 和换行。
    data = []
    for row in rows("validation")[:32]:
        item = user_input(row)
        path = out / f"{item['image_sha256']}.png"
        picture(item).save(path)
        data.append(dict(id=row["id"], split="validation", images=[str(path)], image_sha256=sha(path),
                         messages=[dict(role="user", content="<image>\n" + item["text"])]))
    dump(out / "inputs.json", data)
    medians = {}
    for concurrency in (1, 4, 8):
        runs = []
        for i in range(1, 4):
            run = out / f"c{concurrency}_r{i}"
            command = [ROOT/"envs/vlm-infer/bin/python", ROOT/"deploy/bench.py", "--server-run", args.server,
                            "--url", server["url"], "--model", server["name"], "--dataset", out/"inputs.json",
                            "--samples", "32", "--max-tokens", "256", "--concurrency", str(concurrency),
                            "--output", run]
            gpu_stats = measure(command, server["gpu"], out / f"{run.name}_gpu.csv")
            s = json.loads((run / "summary.json").read_text())
            if s["errors"] or s["completed"] != 32:
                raise RuntimeError(f"存在失败请求：{run}")
            runs.append(dict(tokens_s=s["output_tokens_per_second"], requests_s=32/s["wall_seconds"],
                             peak_kv=s["peak_kv_cache_usage"], **gpu_stats, **s["client"]))
        medians[concurrency] = {k: statistics.median(r[k] for r in runs) if all(r[k] is not None for r in runs)
                                else None for k in runs[0]}
        dump(out / "medians.json", medians)
    print(out)


if __name__ == "__main__":
    main()
