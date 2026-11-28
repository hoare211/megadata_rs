"""基准测试的轻量指标采集（仅标准库 + 已安装依赖）。

设计原则：
- 不引入 psutil 等额外依赖；Linux 读 `/proc/self/statm`，macOS 退化为 0。
- 峰值 RSS 与 CPU 时间取进程级累计值，重复测量时记录差值。
- 分位数用最近秩（nearest-rank），与 throughput.py 历史口径一致。
"""
from __future__ import annotations

import json
import math
import os
import statistics
import platform
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List


def percentile(values: Iterable[float], p: float) -> float:
    vals = sorted(values)
    if not vals:
        return 0.0
    if p <= 0:
        return vals[0]
    if p >= 100:
        return vals[-1]
    rank = math.ceil((p / 100.0) * len(vals))
    return vals[rank - 1]


def rss_bytes() -> int:
    """当前进程 RSS（字节）；不可用时返回 0。

    `/proc/self/statm` 字段顺序：size(虚拟)、resident(常驻)、shared…——
    必须取第 2 个字段，否则会把虚拟地址空间误报成 RSS。
    """
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def cpu_seconds() -> float:
    return time.process_time()


def dir_bytes(path: str) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    continue
    except OSError:
        pass
    return total


def _git_commit(root: str) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def environment_metadata(repo_root: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "git_commit": _git_commit(repo_root),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - 基准不因可选依赖缺失而失败
        meta["torch"] = None
    try:
        import megadata

        meta["megadata"] = getattr(megadata, "__version__", "unknown")
        try:
            from megadata import _rust

            meta["build_info"] = getattr(_rust, "__build_info__", None)
            meta["rust_extension"] = getattr(_rust, "__file__", None)
        except Exception:  # noqa: BLE001 - extension may be unavailable in pure-Python runs
            meta["build_info"] = None
            meta["rust_extension"] = None
    except Exception:  # noqa: BLE001
        meta["megadata"] = None
        meta["build_info"] = None
        meta["rust_extension"] = None
    meta["env"] = {
        k: v for k, v in os.environ.items()
        if k.startswith(("MEGADATA_", "OMP_", "MKL_", "TOKENIZERS_"))
    }
    return meta


def summarize(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """跨重复测量取中位数，并保留原始 runs。"""
    if not runs:
        return {}
    def med(key: str) -> float:
        vals = [r[key] for r in runs if key in r]
        return statistics.median(vals) if vals else 0.0

    return {
        "batches_per_sec_median": med("batches_per_sec"),
        "tokens_per_sec_median": med("tokens_per_sec"),
        "p50_ms_median": med("latency_p50_ms"),
        "p99_ms_median": med("latency_p99_ms"),
        "first_batch_ms_median": med("first_batch_ms"),
        "peak_rss_bytes_max": max((r.get("peak_rss_bytes", 0) for r in runs), default=0),
        "cpu_seconds_median": med("cpu_seconds"),
    }


def dump_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
