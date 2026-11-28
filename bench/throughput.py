"""megadata_rs 吞吐量基准（可复现、可落盘）。

用法：
    # 单流（PT）
    python bench/throughput.py --index data/pt/index.json --steps 500

    # 多源混采
    python bench/throughput.py --index data/pt/index.json data/sft/index.json --mode mix

    # Tier-1 多 worker
    python bench/throughput.py --index data/pt/index.json --mode tier1 --num-workers 2

    # 落盘 JSON（供 bench/matrix.py 汇总）
    python bench/throughput.py --index ... --repeat 3 --json-out bench/out/x.json

口径：
- `--warmup` 步用于填满预取窗口/页缓存，不计入吞吐。
- `first_batch_ms` 是 loader 创建到首个 batch 的耗时（冷启动延迟）。
- `peak_rss` 是测量期间采样的峰值 RSS（不是整机内存）。
- CPU 时间是进程级 `process_time`，不含内核/子进程。
- 重复测量保留每轮原始值并给中位数，不只报最佳值。
"""
from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.request
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _metrics import dump_json, environment_metadata, percentile, rss_bytes  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_loader(args, steps_needed: int):
    mode = args.mode
    if mode == "auto":
        mode = "mix" if len(args.index) > 1 else "stream"

    common = dict(batch_size=args.batch_size, max_seq_len=args.max_seq_len,
                  world_size=1, rank=0)
    if mode == "tier1":
        from megadata import MegadataDataLoader, StreamingDataset

        ds = StreamingDataset(index_json_path=args.index[0], **common)
        return MegadataDataLoader(ds, num_workers=args.num_workers), ds

    if mode == "mix":
        from megadata import MixBatchStream

        loader = MixBatchStream(
            [{"path": p, "weight": 1.0} for p in args.index],
            steps_per_epoch=max(steps_needed, 1), **common,
        )
        return loader, loader

    if mode == "stream":
        from megadata import BatchStream

        loader = BatchStream(index_json_path=args.index[0], **common)
        return loader, loader

    raise ValueError(f"unsupported mode: {args.mode}")


def run_once(args, *, steps_needed: int) -> Dict[str, Any]:
    # 冷启动：loader 构造（含 manifest 读取/远端拉取）到首个 batch。
    t_first = time.perf_counter()
    loader, closable = _make_loader(args, steps_needed)
    latencies: List[float] = []
    tokens = 0
    peak_rss = rss_bytes()
    try:
        it = iter(loader)
        next(it)
        first_batch_ms = (time.perf_counter() - t_first) * 1000.0

        for _ in range(max(0, args.warmup - 1)):
            try:
                next(it)
            except StopIteration:
                it = iter(loader)
                next(it)

        cpu0 = time.process_time()
        start = time.perf_counter()
        measured = 0
        for _ in range(args.steps):
            t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            tokens += batch["input_ids"].numel()
            measured += 1
            if measured % 32 == 0:
                peak_rss = max(peak_rss, rss_bytes())
        elapsed = time.perf_counter() - start
        cpu = time.process_time() - cpu0
        peak_rss = max(peak_rss, rss_bytes())
    finally:
        try:
            closable.close()
        except Exception:  # noqa: BLE001 - 关闭失败不应掩盖基准结果
            pass

    return {
        "measured_steps": measured,
        "elapsed_s": elapsed,
        "batches_per_sec": measured / elapsed if elapsed > 0 else 0.0,
        "tokens_per_sec": tokens / elapsed if elapsed > 0 else 0.0,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p99_ms": percentile(latencies, 99),
        "latency_max_ms": max(latencies) if latencies else 0.0,
        "first_batch_ms": first_batch_ms,
        "cpu_seconds": cpu,
        "peak_rss_bytes": peak_rss,
    }


def _download_counts(url: str) -> Dict[str, int]:
    import json

    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def _isolated_run(args) -> Dict[str, Any]:
    import json

    with tempfile.TemporaryDirectory(prefix="megadata-bench-") as tmp:
        result_path = os.path.join(tmp, "run.json")
        cmd = [sys.executable, os.path.abspath(__file__),
               "--index", *args.index, "--mode", args.mode,
               "--steps", str(args.steps), "--warmup", str(args.warmup),
               "--batch-size", str(args.batch_size),
               "--max-seq-len", str(args.max_seq_len),
               "--num-workers", str(args.num_workers),
               "--cache-dir", args.cache_dir, "--run-out", result_path]
        subprocess.run(cmd, check=True)
        with open(result_path, encoding="utf-8") as f:
            return json.load(f)


def bench(args) -> Dict[str, Any]:
    if args.mode == "auto":
        mode = "mix" if len(args.index) > 1 else "stream"
    else:
        mode = args.mode
    runs = []
    for i in range(args.repeat):
        print(f"[run {i + 1}/{args.repeat}] {mode} warmup={args.warmup} steps={args.steps}")
        if args.cache_state == "cold":
            shutil.rmtree(args.cache_dir, ignore_errors=True)
            os.makedirs(args.cache_dir)
        before = _download_counts(args.metrics_url) if args.metrics_url else {}
        res = _isolated_run(args)
        if args.metrics_url:
            after = _download_counts(args.metrics_url)
            downloads = {path: count - before.get(path, 0)
                         for path, count in after.items() if count > before.get(path, 0)}
            data_downloads = sum(count for path, count in downloads.items()
                                 if not path.split("?", 1)[0].endswith(".json"))
            res["http_downloads"] = downloads
            res["data_download_count"] = data_downloads
            res["cache_verified"] = (data_downloads > 0 if args.cache_state == "cold"
                                     else data_downloads == 0)
            if not res["cache_verified"]:
                raise RuntimeError(f"{args.cache_state} cache verification failed: {downloads}")
        runs.append(res)
        print(
            f"  {res['batches_per_sec']:.2f} batches/s  "
            f"{res['tokens_per_sec']:,.0f} tokens/s  "
            f"p50={res['latency_p50_ms']:.2f}ms p99={res['latency_p99_ms']:.2f}ms  "
            f"first={res['first_batch_ms']:.1f}ms  rss={res['peak_rss_bytes'] / 2**20:.0f}MiB"
        )

    def med(key: str) -> float:
        vals = [r[key] for r in runs]
        return statistics.median(vals)

    summary = {
        "batches_per_sec_median": med("batches_per_sec"),
        "batches_per_sec_min": min(r["batches_per_sec"] for r in runs),
        "batches_per_sec_max": max(r["batches_per_sec"] for r in runs),
        "tokens_per_sec_median": med("tokens_per_sec"),
        "tokens_per_sec_min": min(r["tokens_per_sec"] for r in runs),
        "tokens_per_sec_max": max(r["tokens_per_sec"] for r in runs),
        "latency_p50_ms_median": med("latency_p50_ms"),
        "latency_p99_ms_median": med("latency_p99_ms"),
        "first_batch_ms_median": med("first_batch_ms"),
        "cpu_seconds_median": med("cpu_seconds"),
        "peak_rss_bytes_max": max(r["peak_rss_bytes"] for r in runs),
    }
    payload = {
        "label": args.label,
        "config": {
            "mode": mode,
            "index": args.index,
            "batch_size": args.batch_size,
            "max_seq_len": args.max_seq_len,
            "steps": args.steps,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "num_workers": args.num_workers,
            "cache_dir": args.cache_dir,
            "num_epochs": args.num_epochs,
        },
        "environment": environment_metadata(REPO_ROOT),
        "runs": runs,
        "summary": summary,
        "limitations": [
            "单进程测量；不含 GPU 传输与真实云网络",
            "peak_rss 为进程 RSS 采样，不是整机内存",
            "CPU 时间不含子进程（tier1 worker 的 CPU 未计入）",
        ],
    }
    if args.json_out:
        dump_json(args.json_out, payload)
        print(f"[json] {args.json_out}")

    s = summary
    print("\n========== megadata_rs 吞吐量基准 ==========")
    print(f"配置: mode={mode} batch_size={args.batch_size} max_seq_len={args.max_seq_len} "
          f"streams={len(args.index)} repeat={args.repeat}")
    print(f"吞吐: {s['batches_per_sec_median']:.2f} batches/sec (median)")
    print(f"吞吐: {s['tokens_per_sec_median']:,.0f} tokens/sec (median)")
    print(f"延迟: p50={s['latency_p50_ms_median']:.2f}ms p99={s['latency_p99_ms_median']:.2f}ms")
    print(f"首批: {s['first_batch_ms_median']:.1f}ms  峰值 RSS: {s['peak_rss_bytes_max'] / 2**20:.0f}MiB")
    print("============================================")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="megadata_rs 吞吐量基准")
    parser.add_argument("--index", nargs="+", required=True, help="一个或多个 index.json 路径/URL")
    parser.add_argument("--mode", choices=("auto", "stream", "mix", "tier1"), default="auto")
    parser.add_argument("--steps", type=int, default=500, help="测量步数")
    parser.add_argument("--warmup", type=int, default=50, help="预热步数（不计入吞吐）")
    parser.add_argument("--repeat", type=int, default=1, help="重复测量次数")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=0, help="仅 tier1 模式生效")
    parser.add_argument("--num-epochs", type=int, default=0, help="保留兼容；0=自动续轮")
    parser.add_argument("--cache-dir", default="", help="记录/使用 MEGADATA_CACHE_DIR")
    parser.add_argument("--json-out", default="", help="结果 JSON 路径")
    parser.add_argument("--label", default="", help="结果标签（写入 JSON）")
    parser.add_argument("--cache-state", choices=("none", "cold", "warm"), default="none")
    parser.add_argument("--metrics-url", default="")
    parser.add_argument("--run-out", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.cache_state == "cold" and not args.cache_dir:
        parser.error("--cache-state cold requires an explicit --cache-dir")
    if args.repeat < 1 or args.steps < 1:
        parser.error("--repeat and --steps must be >= 1")
    if args.cache_dir:
        os.environ["MEGADATA_CACHE_DIR"] = args.cache_dir

    if args.run_out:
        dump_json(args.run_out, run_once(args, steps_needed=args.warmup + args.steps + 8))
    else:
        bench(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
