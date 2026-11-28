"""B2：确定性故障与并发测试。

纪律：
- 时序用屏障/计数，不依赖 sleep 偶然触发（跨进程单飞见
  `test_io_cache_env_scenarios.py::test_cross_process_single_flight_with_barrier`）。
- HTTP 故障用本地 stub，重试次数可精确断言。
- 受限内存解压见 `test_io_cache_env_scenarios.py::test_bounded_memory_*`。
- Miri 覆盖纯 Rust 路径（`bytes_into_i32_vec`、`video_ref` 引用键校验）；
  FFI / DLPack 不适用 Miri，替代验证是 Python 侧生命周期与多 worker 用例。
"""
from __future__ import annotations

import json
import os
import shutil

import pytest

from _scenario_kit import (
    BATCH_SIZE,
    MAX_SEQ_LEN,
    build_dataset,
    pt_records,
)
from test_io_cache_env_scenarios import serve_with_fault


@pytest.fixture(scope="module")
def fault_pt(tmp_path_factory):
    d = tmp_path_factory.mktemp("fault_pt")
    return build_dataset(str(d / "pt"), pt_records(40), "pt",
                         batches_per_shard=4, compression="zstd")


def _prepare_remote(fault_pt, tmp_path, monkeypatch, *, legacy_cu=False):
    root = tmp_path / "served"
    shutil.copytree(os.path.dirname(fault_pt), root)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEGADATA_CACHE_DIR", str(cache))
    monkeypatch.delenv("MEGADATA_VALIDATE_CACHE", raising=False)

    manifest = json.loads((root / "index.json").read_text(encoding="utf-8"))
    victim = f"/{os.path.splitext(manifest['shards'][0]['filename'])[0]}.cu"
    if legacy_cu:
        manifest["shards"][0]["hashes"].pop("sha256:cu", None)
        (root / victim.lstrip("/")).unlink()
        (root / "index.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, victim


def _read_all(index_url):
    from megadata import BatchStream

    loader = BatchStream(index_json_path=index_url, batch_size=BATCH_SIZE,
                         max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0,
                         shuffle=False, shard_order="sequential")
    for i, _ in enumerate(loader):
        if i > 10_000:
            pytest.fail("故障未被上报（静默空转）")


def test_http_5xx_retries_are_bounded(fault_pt, tmp_path, monkeypatch):
    """R09/B2：持续 500 时重试次数固定为 3，不得无限重试或静默成功。"""
    root, victim = _prepare_remote(fault_pt, tmp_path, monkeypatch)

    with serve_with_fault(str(root), lambda p: 500 if p == victim else None) as (base, counts):
        with pytest.raises(OSError):
            _read_all(f"{base}/index.json")

    # 下载层约定：首次 + 2 次重试（src/io.rs DOWNLOAD_ATTEMPTS = 3）。
    assert counts[victim] == 3, f"5xx 重试次数应为 3，实际 {counts[victim]}"


def test_legacy_cu_404_tolerated_but_500_is_fatal(fault_pt, tmp_path, monkeypatch):
    """R09/B2：无 hash 的旧 `.cu` 仅对 404 容忍；500 必须传播。"""
    root, victim = _prepare_remote(fault_pt, tmp_path, monkeypatch, legacy_cu=True)

    with serve_with_fault(str(root), lambda p: 404 if p == victim else None) as (base, _counts):
        _read_all(f"{base}/index.json")           # 404 + 无 hash：按裸流语义通过

    cache = tmp_path / "cache"
    for p in cache.iterdir():
        if p.is_file():
            p.unlink()

    with serve_with_fault(str(root), lambda p: 500 if p == victim else None) as (base, counts):
        with pytest.raises(OSError):
            _read_all(f"{base}/index.json")
    assert counts[victim] >= 1, "500 必须实际请求过（不能凭缓存猜）"


def test_miri_scope_is_explicit():
    """B2：Miri 覆盖范围是显式清单，避免把 FFI 路径误算作已验证。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    covered = {
        "src/runtime/stream.rs": "bytes_into_i32_vec",
        "src/runtime/video_ref.rs": "reference_read_roundtrip_and_bounds",
    }
    for rel, anchor in covered.items():
        path = os.path.join(root, rel)
        assert os.path.exists(path), f"Miri 覆盖清单指向不存在的文件：{rel}"
        with open(path, encoding="utf-8") as f:
            assert anchor in f.read(), f"{rel} 缺少 Miri 锚点 {anchor}"
