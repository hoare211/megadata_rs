"""基准矩阵编排：构建数据集 → 逐用例子进程测量 → 汇总 JSON。

用法：
    python bench/matrix.py --profile ci --out bench/out/20261121
    python bench/matrix.py --profile full --out bench/out/full --skip-build

纪律：
- 每个用例独立子进程，避免进程级缓存（VideoBlobStore/页缓存）跨用例污染。
- 远端用例在 127.0.0.1 起静态 HTTP 服务；cold 用全新缓存目录，warm 复用同一目录。
- 只汇总原始结果，不在脚本里设定吞吐阈值；阈值须在基线之后另行评审。
- 未执行的维度（真实云、GPU、跨机）在输出 JSON 的 `limitations` 中显式标注。
"""
from __future__ import annotations

import argparse
import contextlib
import http.server
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
THROUGHPUT = os.path.join(HERE, "throughput.py")
BUILD = os.path.join(HERE, "build_bench_datasets.py")


PROFILES: Dict[str, List[Dict[str, Any]]] = {
    "ci": [
        dict(name="pt_local", dataset="pt", mode="stream", steps=300, warmup=50, repeat=3),
        dict(name="sft_local", dataset="sft", mode="stream", steps=300, warmup=50, repeat=3),
        dict(name="mix_pt_sft", dataset="mix", mode="mix", steps=300, warmup=50, repeat=3),
        dict(name="vlm_local", dataset="vlm", mode="stream", steps=150, warmup=30, repeat=2),
        dict(name="pt_tier1_w2", dataset="pt", mode="tier1", steps=150, warmup=30,
             repeat=2, num_workers=2),
        dict(name="pt_remote_cold", dataset="pt", mode="stream", steps=200, warmup=30,
             repeat=2, remote=True, cold=True),
        dict(name="pt_remote_warm", dataset="pt", mode="stream", steps=200, warmup=30,
             repeat=2, remote=True, cold=False),
    ],
    "full": [
        dict(name="pt_local", dataset="pt", mode="stream", steps=400, warmup=50, repeat=3),
        dict(name="sft_local", dataset="sft", mode="stream", steps=400, warmup=50, repeat=3),
        dict(name="mix_pt_sft", dataset="mix", mode="mix", steps=400, warmup=50, repeat=3),
        dict(name="vlm_local", dataset="vlm", mode="stream", steps=200, warmup=30, repeat=2),
        dict(name="pt_tier1_w2", dataset="pt", mode="tier1", steps=200, warmup=30,
             repeat=2, num_workers=2),
        dict(name="pt_remote_cold", dataset="pt", mode="stream", steps=200, warmup=20,
             repeat=2, remote=True, cold=True),
        dict(name="pt_remote_warm", dataset="pt", mode="stream", steps=200, warmup=20,
             repeat=2, remote=True, cold=False),
    ],
}


@contextlib.contextmanager
def serve_dir(directory: str):
    counts: Dict[str, int] = {}
    lock = threading.Lock()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/__bench_metrics__":
                with lock:
                    body = json.dumps(counts).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def copyfile(self, source, outputfile):
            with lock:
                counts[self.path] = counts.get(self.path, 0) + 1
            super().copyfile(source, outputfile)

        def __init__(self, *a, **kw):
            super().__init__(*a, directory=directory, **kw)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def ensure_datasets(datasets_dir: str, *, force: bool) -> Dict[str, Any]:
    meta_path = os.path.join(datasets_dir, "manifest.json")
    if force or not os.path.exists(meta_path):
        cmd = [sys.executable, BUILD, "--out", datasets_dir]
        if force:
            cmd.append("--force")
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


#: 与 build_bench_datasets 的构建参数保持一致（batch_size, max_seq_len）。
DATASET_SHAPE = {
    "pt": (8, 512),
    "sft": (8, 512),
    "vlm": (4, 512),
    "mix": (8, 512),
}


def _case_indices(case: Dict[str, Any], datasets: Dict[str, str]) -> List[str]:
    if case["dataset"] == "mix":
        return [datasets["pt"], datasets["sft"]]
    return [datasets[case["dataset"]]]


def run_matrix(profile: str, out_dir: str, *, datasets_dir: str,
               skip_build: bool, force_build: bool = False) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(datasets_dir, "manifest.json")
    if skip_build and not os.path.exists(meta_path):
        raise SystemExit(f"--skip-build 但数据集不存在：{meta_path}")
    meta = ensure_datasets(datasets_dir, force=force_build)
    datasets = meta["datasets"]
    cases = PROFILES[profile]
    results = []

    with contextlib.ExitStack() as servers:
        remote_bases = {}
        for case in cases:
            if case.get("remote"):
                served = os.path.dirname(_case_indices(case, datasets)[0])
                if served not in remote_bases:
                    remote_bases[served] = servers.enter_context(serve_dir(served))
        return _run_cases(cases, datasets, results, out_dir, profile, remote_bases)


def _run_cases(cases, datasets, results, out_dir, profile, remote_bases):
    for case in cases:
        name = case["name"]
        indices = _case_indices(case, datasets)
        # 远端冷/热用例必须共享同一缓存目录（按数据集而非用例名），
        # 否则所谓 warm 仍是空缓存。
        cache_key = f"{case['dataset']}_remote"
        cache_dir = os.path.join(out_dir, "cache", cache_key)
        json_out = os.path.join(out_dir, f"{name}.json")
        bs, msl = DATASET_SHAPE[case["dataset"]]
        cmd = [
            sys.executable, THROUGHPUT,
            "--index", *indices,
            "--mode", case["mode"],
            "--steps", str(case["steps"]),
            "--warmup", str(case["warmup"]),
            "--repeat", str(case["repeat"]),
            "--batch-size", str(bs),
            "--max-seq-len", str(msl),
            "--json-out", json_out,
            "--label", name,
        ]
        if case.get("num_workers"):
            cmd += ["--num-workers", str(case["num_workers"])]
        env = os.environ.copy()
        if case.get("remote"):
            env["MEGADATA_CACHE_DIR"] = cache_dir
            cmd += ["--cache-dir", cache_dir]

        started = time.time()
        if case.get("remote"):
            served = os.path.dirname(indices[0])
            base = remote_bases[served]
            cmd[cmd.index("--index") + 1] = f"{base}/{os.path.basename(indices[0])}"
            cmd += ["--cache-state", "cold" if case.get("cold") else "warm",
                    "--metrics-url", f"{base}/__bench_metrics__"]
            print(f"\n=== {name} (remote, {case['steps']} steps x{case['repeat']}) ===")
            subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
        else:
            print(f"\n=== {name} ({case['mode']}, {case['steps']} steps x{case['repeat']}) ===")
            subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

        with open(json_out, encoding="utf-8") as f:
            payload = json.load(f)
        payload["wall_seconds"] = round(time.time() - started, 2)
        results.append(payload)

    matrix = {
        "profile": profile,
        "datasets": datasets,
        "cases": results,
        "limitations": [
            "单机测量：远端为 127.0.0.1 回环 HTTP，不代表真实对象存储/网络",
            "未执行 GPU 传输、真实云凭证路径与跨机拓扑",
            "tier1 用例的 worker 进程 CPU 未计入 CPU 时间",
            "吞吐阈值需在基线评审后确定，本文件不预设目标",
        ],
    }
    matrix_path = os.path.join(out_dir, "matrix.json")
    with open(matrix_path, "w", encoding="utf-8") as f:
        json.dump(matrix, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")

    print("\n================ 矩阵汇总（median） ================")
    print(f"{'case':<18}{'batch/s':>10}{'tokens/s':>14}{'p50 ms':>10}{'p99 ms':>10}")
    for case in results:
        s = case["summary"]
        print(f"{case['label']:<18}{s['batches_per_sec_median']:>10.2f}"
              f"{s['tokens_per_sec_median']:>14,.0f}{s['latency_p50_ms_median']:>10.2f}"
              f"{s['latency_p99_ms_median']:>10.2f}")
    print(f"\n[json] {matrix_path}")
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(description="benchmark matrix")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="ci")
    parser.add_argument("--out", default=os.path.join(HERE, "out", time.strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--datasets-dir", default=os.path.join(HERE, "data"))
    parser.add_argument("--skip-build", action="store_true", help="复用已有数据集")
    parser.add_argument("--force-build", action="store_true", help="删除并重建数据集")
    args = parser.parse_args()
    run_matrix(args.profile, os.path.abspath(args.out),
               datasets_dir=os.path.abspath(args.datasets_dir),
               skip_build=args.skip_build, force_build=args.force_build)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
