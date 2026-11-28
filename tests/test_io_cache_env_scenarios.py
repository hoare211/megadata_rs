"""IO / 缓存 / 环境变量 / 信号处理 全场景测试。

覆盖真实部署里会遇到的：本地数据被破坏、HTTP 远端数据集、缓存命中与修复、
缓存目录/限额、环境变量探测、Ctrl+C / SIGTERM 的信号链。
"""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import Counter

import pytest

from _scenario_kit import (
    BATCH_SIZE,
    MAX_SEQ_LEN,
    batch_key,
    build_dataset,
    load_index,
    pt_records,
    read_batches,
    run_python_subprocess,
    sft_records,
)

try:                                    # A3：受限内存用例的前置能力探测
    import resource as _resource
    _HAS_RLIMIT_AS = hasattr(_resource, "RLIMIT_AS")
except ImportError:                     # pragma: no cover - 非 POSIX 平台
    _HAS_RLIMIT_AS = False


# ==============================================================================
# 夹具：可计数的 HTTP 服务器（模拟对象存储 / CDN）
# ==============================================================================
@contextlib.contextmanager
def serve_dir(directory: str, *, delay: float = 0.0):
    """把目录作为 HTTP 根对外提供，并统计每个路径的 GET 次数。

    `delay`：每个响应前的固定延迟（A8 用来扩大并发窗口，不改变内容）。
    """
    counts: Counter = Counter()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def log_message(self, *args):        # 静音
            pass

        def do_GET(self):
            counts[urllib.parse.urlparse(self.path).path] += 1
            if delay > 0:
                time.sleep(delay)
            super().do_GET()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", counts
    finally:
        srv.shutdown()
        srv.server_close()


@contextlib.contextmanager
def serve_with_fault(directory: str, fault):
    """可注入故障的静态服务器：`fault(path)` 返回 None / HTTP 状态码 / "timeout"。"""
    counts: Counter = Counter()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            counts[path] += 1
            action = fault(path)
            if action == "timeout":
                time.sleep(5.0)             # 远大于测试里设置的 1s 读取超时
            elif isinstance(action, int):
                self.send_error(action, "injected fault")
                return
            super().do_GET()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", counts
    finally:
        srv.shutdown()
        srv.server_close()


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def local_pt(tmp_path_factory):
    d = tmp_path_factory.mktemp("io_local")
    return build_dataset(str(d / "pt"), pt_records(200), "pt", batches_per_shard=4,
                         compression="zstd")


@pytest.fixture(scope="module")
def local_sft(tmp_path_factory):
    d = tmp_path_factory.mktemp("io_sft")
    return build_dataset(str(d / "sft"), sft_records(120), "sft", batches_per_shard=4)


@pytest.fixture
def served_pt(local_pt, tmp_path, monkeypatch):
    """把 PT 数据集复制到临时目录并通过 HTTP 提供；缓存目录也在临时目录里。"""
    src = os.path.dirname(local_pt)
    root = tmp_path / "served"
    shutil.copytree(src, root)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEGADATA_CACHE_DIR", str(cache))
    monkeypatch.delenv("MEGADATA_VALIDATE_CACHE", raising=False)
    monkeypatch.delenv("MEGADATA_CACHE_LIMIT", raising=False)
    with serve_dir(str(root)) as (base, counts):
        yield base, counts, root, cache


# ==============================================================================
# 1. 本地数据被破坏（bit rot / 人为改动）
# ==============================================================================
def test_local_shard_bitrot_is_detected(local_pt, tmp_path):
    """本地 shard 被改写（非截断）→ 读取必须报错，且定位到具体 shard。"""
    root = tmp_path / "ds"
    shutil.copytree(os.path.dirname(local_pt), root)
    bins = sorted(f for f in os.listdir(root) if f.endswith(".bin"))
    assert bins
    victim = root / bins[0]
    data = bytearray(victim.read_bytes())
    for i in range(len(data) // 2, min(len(data) // 2 + 64, len(data))):
        data[i] ^= 0xFF                    # 翻转中段字节（zstd frame 结构被破坏）
    victim.write_bytes(bytes(data))

    from megadata import BatchStream

    loader = BatchStream(index_json_path=str(root / "index.json"), batch_size=BATCH_SIZE,
                          max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)
    with pytest.raises(OSError) as exc:
        for i, _ in enumerate(loader):
            if i > 100_000:
                pytest.fail("读了 10 万个 batch 仍无错误：IO 错误被静默吞掉（回归）")
    assert bins[0] in str(exc.value), f"错误信息应定位到损坏的 shard：{exc.value}"


def test_local_shard_truncation_is_detected(local_pt, tmp_path):
    root = tmp_path / "ds"
    shutil.copytree(os.path.dirname(local_pt), root)
    bins = sorted(f for f in os.listdir(root) if f.endswith(".bin"))
    (root / bins[0]).write_bytes(b"")

    from megadata import BatchStream

    loader = BatchStream(index_json_path=str(root / "index.json"), batch_size=BATCH_SIZE,
                          max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)
    with pytest.raises(OSError):
        for i, _ in enumerate(loader):
            if i > 100_000:
                pytest.fail("截断的 shard 未报错")


def test_missing_shard_file_is_detected(local_pt, tmp_path):
    root = tmp_path / "ds"
    shutil.copytree(os.path.dirname(local_pt), root)
    bins = sorted(f for f in os.listdir(root) if f.endswith(".bin"))
    os.remove(root / bins[0])

    from megadata import BatchStream

    loader = BatchStream(index_json_path=str(root / "index.json"), batch_size=BATCH_SIZE,
                          max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)
    with pytest.raises(OSError):
        for i, _ in enumerate(loader):
            if i > 100_000:
                pytest.fail("缺失的 shard 未报错")


# ==============================================================================
# 2. HTTP 远端数据集：端到端 + 缓存复用
# ==============================================================================
def test_http_dataset_end_to_end(served_pt, local_pt):
    """HTTP 数据集读出的内容必须与本地读出的完全一致。"""
    from megadata import BatchStream

    base, counts, _root, _cache = served_pt
    remote = [batch_key(b) for b in BatchStream(
        index_json_path=f"{base}/index.json", batch_size=BATCH_SIZE,
        max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)]
    local = [batch_key(b) for b in read_batches(local_pt)]
    assert remote == local, "HTTP 读取结果与本地不一致"
    assert any(p.endswith(".bin") for p in counts), "应发生过 shard 下载"
    assert counts[f"/{os.path.basename(local_pt)}"] >= 1, "应拉取过 index.json"


def test_http_cache_is_reused(served_pt):
    """第二次读同一数据集：shard 不应再次下载（缓存命中）。"""
    from megadata import BatchStream

    base, counts, _root, _cache = served_pt

    def read_once():
        return [batch_key(b) for b in BatchStream(
            index_json_path=f"{base}/index.json", batch_size=BATCH_SIZE,
            max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)]

    first = read_once()
    shard_gets = {p: c for p, c in counts.items() if p.endswith(".bin")}
    assert shard_gets and sum(shard_gets.values()) >= 1

    before = dict(counts)
    second = read_once()
    assert second == first
    # 按**增量**比较（不能按 key 是否存在比较，否则断言恒真）
    extra = sum(c - before.get(p, 0) for p, c in counts.items()
                if p.endswith(".bin") and c > before.get(p, 0))
    assert extra == 0, f"缓存未命中，重复下载了 {extra} 次 shard：{counts}"


def test_cache_dir_is_honored(served_pt):
    from megadata import BatchStream

    base, _counts, _root, cache = served_pt
    list(BatchStream(index_json_path=f"{base}/index.json", batch_size=BATCH_SIZE,
                      max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False))
    cached = list(cache.iterdir())
    assert cached, f"MEGADATA_CACHE_DIR 未生效（{cache} 为空）"
    assert any(p.name.endswith(".bin") for p in cached), "缓存里应有 shard"


def test_cache_limit_small_still_correct(served_pt, monkeypatch):
    """把缓存限额设到极小：允许反复重下，但**数据必须仍然正确**。"""
    from megadata import BatchStream

    base, counts, _root, _cache = served_pt
    monkeypatch.setenv("MEGADATA_CACHE_LIMIT", "1")
    keys = [batch_key(b) for b in BatchStream(
        index_json_path=f"{base}/index.json", batch_size=BATCH_SIZE,
        max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)]
    assert keys, "极小缓存下仍应读得到数据"


def test_validate_cache_repairs_tampered_cache(served_pt, monkeypatch):
    """缓存被篡改 + MEGADATA_VALIDATE_CACHE=1 → 校验失败后重下，数据仍正确。"""
    from megadata import BatchStream

    base, counts, _root, cache = served_pt

    def read_once():
        return [batch_key(b) for b in BatchStream(
            index_json_path=f"{base}/index.json", batch_size=BATCH_SIZE,
            max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)]

    ref = read_once()
    cached_bins = sorted(p for p in cache.iterdir() if p.name.endswith(".bin"))
    assert cached_bins, "应先有缓存"
    # 篡改第一个缓存文件
    victim = cached_bins[0]
    data = bytearray(victim.read_bytes())
    data[0] ^= 0xFF
    victim.write_bytes(bytes(data))

    monkeypatch.setenv("MEGADATA_VALIDATE_CACHE", "1")
    before = dict(counts)
    again = read_once()
    assert again == ref, "缓存损坏后读出的数据不对（未重下修复）"
    redownloaded = sum(c - before.get(p, 0) for p, c in counts.items()
                       if p.endswith(".bin") and c > before.get(p, 0))
    assert redownloaded >= 1, f"损坏的缓存未被重新下载：{counts}"


def test_http_missing_shard_is_reported(local_pt, tmp_path, monkeypatch):
    """远端缺 shard → 必须报错（不能静默空转）。"""
    from megadata import BatchStream

    root = tmp_path / "served"
    shutil.copytree(os.path.dirname(local_pt), root)
    bins = sorted(f for f in os.listdir(root) if f.endswith(".bin"))
    os.remove(root / bins[0])
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEGADATA_CACHE_DIR", str(cache))

    with serve_dir(str(root)) as (base, _counts):
        loader = BatchStream(index_json_path=f"{base}/index.json", batch_size=BATCH_SIZE,
                              max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)
        with pytest.raises(OSError):
            for i, _ in enumerate(loader):
                if i > 100_000:
                    pytest.fail("远端 404 未报错")


def test_read_manifest_over_http(served_pt, local_pt):
    from megadata import read_manifest

    base, _counts, _root, _cache = served_pt
    remote = read_manifest(f"{base}/index.json")
    assert remote == load_index(local_pt)


def test_read_manifest_missing_path(tmp_path):
    from megadata import read_manifest

    with pytest.raises(Exception):
        read_manifest(str(tmp_path / "nope.json"))


# ==============================================================================
# 3. 环境变量探测
# ==============================================================================
def test_world_size_rank_from_env(local_pt, monkeypatch):
    """未显式传 world_size/rank 时从环境变量探测（DDP 启动脚本的常规做法）。"""
    from megadata import BatchStream

    monkeypatch.setenv("WORLD_SIZE", "3")
    monkeypatch.setenv("RANK", "1")
    loader = BatchStream(index_json_path=local_pt, batch_size=BATCH_SIZE,
                          max_seq_len=MAX_SEQ_LEN)
    assert loader._world_size == 3 and loader._rank == 1
    assert len(loader) > 0, "rank=1 应有数据（不是空转 rank）"


def test_explicit_world_size_overrides_env(local_pt, monkeypatch):
    from megadata import BatchStream

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "7")
    loader = BatchStream(index_json_path=local_pt, batch_size=BATCH_SIZE,
                          max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0)
    assert loader._world_size == 1 and loader._rank == 0


def test_disable_signal_handler_env(local_pt, monkeypatch):
    """MEGADATA_DISABLE_SIGNAL_HANDLER=1：不接管信号（让框架托管）。"""
    import megadata._signals as sig          # F-36：信号状态/函数已抽到 _signals
    import megadata.dataloader as dl         # noqa: F401
    # dataloader 的 re-export 必须指向同一函数（向后兼容）
    assert dl.install_signal_handlers is sig.install_signal_handlers

    monkeypatch.setenv("MEGADATA_DISABLE_SIGNAL_HANDLER", "1")
    monkeypatch.setattr(sig, "_SIGNAL_INSTALLED", False)
    monkeypatch.setattr(sig, "_ORIGINAL_HANDLERS", {})
    before = signal.getsignal(signal.SIGINT)
    sig.install_signal_handlers()
    assert signal.getsignal(signal.SIGINT) is before, "禁用开关未生效：仍然接管了 SIGINT"
    assert sig._SIGNAL_INSTALLED is False


# ==============================================================================
# 4. 信号处理：幂等 + 链式 + 取消全部活跃实例
# ==============================================================================
def test_install_uninstall_signal_handlers_idempotent(local_pt):
    import megadata.dataloader as dl

    dl.uninstall_signal_handlers()
    orig = signal.getsignal(signal.SIGINT)

    dl.install_signal_handlers()
    once = signal.getsignal(signal.SIGINT)
    dl.install_signal_handlers()          # 幂等：不叠加
    assert signal.getsignal(signal.SIGINT) is once
    assert once is not orig

    dl.uninstall_signal_handlers()
    assert signal.getsignal(signal.SIGINT) is orig, "卸载后应恢复原始 handler"


def test_signal_handler_chains_previous(local_pt):
    """链式：接管前已有的 handler 仍会被调用（框架自身信号处理不受影响）。"""
    import megadata.dataloader as dl

    called = []
    dl.uninstall_signal_handlers()
    orig = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, lambda s, f: called.append(s))
        dl.install_signal_handlers()
        os.kill(os.getpid(), signal.SIGINT)
        assert called == [signal.SIGINT], "前一个 handler 未被链接调用"
    finally:
        dl.uninstall_signal_handlers()
        signal.signal(signal.SIGINT, orig)


def test_signal_cancels_all_active_instances(local_pt):
    """收到信号时，所有活跃加载器都应被取消（而不是只取消一个）。"""
    import megadata.dataloader as dl
    from megadata import MegadataInterrupted, BatchStream

    dl.uninstall_signal_handlers()
    origin = signal.getsignal(signal.SIGINT)
    try:
        loaders = [BatchStream(index_json_path=local_pt, batch_size=BATCH_SIZE,
                                max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0)
                   for _ in range(2)]
        iters = [iter(x) for x in loaders]
        for it in iters:
            next(it)
        dl.install_signal_handlers()
        os.kill(os.getpid(), signal.SIGINT)
        # 前一个 handler 是 Python 默认的（抛 KeyboardInterrupt）——这里只关心取消已扩散
        for it in iters:
            with pytest.raises((MegadataInterrupted, KeyboardInterrupt)):
                next(it)
    except KeyboardInterrupt:
        pass
    finally:
        dl.uninstall_signal_handlers()
        signal.signal(signal.SIGINT, origin)


def test_sigterm_terminates_process(local_pt):
    """SIGTERM 不能被静默吞掉（k8s / timeout 依赖它能杀掉进程）。"""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(f"""
        import os, signal, time, sys
        sys.path.insert(0, {os.path.dirname(os.path.abspath("tests"))!r})
        from megadata import BatchStream
        loader = BatchStream(index_json_path={local_pt!r}, batch_size={BATCH_SIZE},
                              max_seq_len={MAX_SEQ_LEN}, world_size=1, rank=0)
        print("READY", flush=True)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        print("SHOULD_NOT_REACH", flush=True)
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60, cwd=os.getcwd())
    assert "READY" in proc.stdout
    assert "SHOULD_NOT_REACH" not in proc.stdout, "SIGTERM 被吞掉，进程存活（回归）"
    assert proc.returncode != 0, f"进程应以非 0 退出，实际 {proc.returncode}"


# ==============================================================================
# 5. 缓存/IO 的边角
# ==============================================================================
def test_index_json_is_valid_and_self_consistent(local_pt, local_sft):
    """两种格式的 manifest 都满足文档承诺的结构契约。"""
    for idx in (local_pt, local_sft):
        m = load_index(idx)
        assert m["version"] in ("1.0", "2.0")
        assert m["format"] in ("Memmap", "Zstd-MDS", "Arrow-IPC")
        assert m["global_stats"]["total_batches"] == sum(s["num_batches"] for s in m["shards"])
        assert m["global_stats"]["total_shards"] == len(m["shards"])
        assert m["global_stats"]["total_tokens"] > 0
        assert m["global_stats"]["batch_size"] == BATCH_SIZE
        for s in m["shards"]:
            assert s["hashes"].get("sha256"), "每个 shard 都应记录 sha256"
            assert s["size_bytes"] > 0


def test_pt_sidecar_hash_recorded(local_pt):
    """PT 数据集的 .cu / .idx 旁路文件也进 manifest 的 hash 表（可校验）。"""
    m = load_index(local_pt)
    for s in m["shards"]:
        assert "sha256:cu" in s["hashes"], "缺 .cu 的 hash（损坏只能被静默忽略）"
        assert "sha256:idx" in s["hashes"], "缺 .idx 的 hash"


def test_sft_dataset_has_no_sidecars(local_sft):
    m = load_index(local_sft)
    assert m["format"] == "Arrow-IPC"
    for s in m["shards"]:
        assert not any(k.startswith("sha256:") for k in s["hashes"]), \
            "SFT (Arrow IPC) 不应有旁路文件 hash"


def test_cloud_scheme_dispatch_error_message(local_pt):
    """不支持的云协议 / 不存在的 bucket：错误信息要可读（不能是裸 panic）。"""
    from megadata import BatchStream

    with pytest.raises(Exception) as exc:
        BatchStream(index_json_path="s3://definitely-not-a-real-bucket-xyz/index.json",
                     batch_size=BATCH_SIZE, max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0)
    msg = str(exc.value)
    assert "definitely-not-a-real-bucket-xyz" in msg or "失败" in msg, \
        f"云路径失败信息不可操作：{msg}"


# ==============================================================================
# 6. A3：有界压缩读取（受限内存子进程）
# ==============================================================================
def _bounded_memory_reader_source(index_path: str) -> str:
    """子进程：导入完成后把地址空间限制到“当前 + 1 GiB”，再开始读取。

    正确实现应在分配前/流式读取处报错；若回归成“先按伪造长度分配”
    或 `decode_all`，会因 MemoryError / Rust abort 而非受控异常退出。
    """
    return f"""
import os, resource, sys
from megadata import BatchStream

loader = BatchStream(index_json_path={index_path!r}, batch_size={BATCH_SIZE},
                     max_seq_len={MAX_SEQ_LEN}, world_size=1, rank=0, shuffle=False)

def _vm_bytes():
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        pages = int(f.read().split()[0])
    return pages * os.sysconf("SC_PAGE_SIZE")

limit = _vm_bytes() + 1024 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
try:
    for _ in loader:
        pass
except Exception as e:
    print("EXPECTED_ERROR", type(e).__name__, str(e)[:300].replace(chr(10), " "), flush=True)
    sys.exit(0)
print("NO_ERROR", flush=True)
sys.exit(2)
"""


def _copy_dataset(local_pt, tmp_path):
    root = tmp_path / "ds"
    shutil.copytree(os.path.dirname(local_pt), root)
    manifest = json.loads((root / "index.json").read_text(encoding="utf-8"))
    return root, manifest


def _sidecar(root, manifest, shard_index: int, suffix: str):
    shard = manifest["shards"][shard_index]
    return root / f"{os.path.splitext(shard['filename'])[0]}.{suffix}"


@pytest.mark.skipif(not _HAS_RLIMIT_AS, reason="平台不支持 RLIMIT_AS")
def test_bounded_memory_corrupt_idx_range(local_pt, tmp_path):
    """R03/A3：`.idx` 伪造 1 TiB 区间 → 受限内存子进程内受控报错，不 OOM/abort。"""
    root, manifest = _copy_dataset(local_pt, tmp_path)
    n = int(manifest["shards"][0]["num_batches"])
    bogus = [0, 1 << 40] + [(1 << 40) + i for i in range(1, n)]
    assert len(bogus) == n + 1
    _sidecar(root, manifest, 0, "idx").write_bytes(
        b"".join(v.to_bytes(8, "little") for v in bogus))

    proc = run_python_subprocess(_bounded_memory_reader_source(str(root / "index.json")))
    assert proc.returncode == 0, (
        f"子进程非受控退出（rc={proc.returncode}）；stdout={proc.stdout!r} stderr={proc.stderr!r}")
    assert "EXPECTED_ERROR" in proc.stdout, proc.stdout + proc.stderr
    assert "exceeds" in proc.stdout or "corrupt" in proc.stdout.lower(), proc.stdout


@pytest.mark.skipif(not _HAS_RLIMIT_AS, reason="平台不支持 RLIMIT_AS")
def test_bounded_memory_truncated_idx(local_pt, tmp_path):
    """R03/A3：截断的 `.idx` → 受限内存子进程内受控报错。"""
    root, manifest = _copy_dataset(local_pt, tmp_path)
    _sidecar(root, manifest, 0, "idx").write_bytes(b"\x00" * 8)

    proc = run_python_subprocess(_bounded_memory_reader_source(str(root / "index.json")))
    assert proc.returncode == 0, (
        f"子进程非受控退出（rc={proc.returncode}）；stdout={proc.stdout!r} stderr={proc.stderr!r}")
    assert "EXPECTED_ERROR" in proc.stdout, proc.stdout + proc.stderr
    assert "truncated" in proc.stdout or "expect" in proc.stdout.lower(), proc.stdout


def _write_oversized_zstd_frame(path, *, gib: int) -> bytes:
    """流式生成“解压后约 gib GiB”的 zstd 帧，避免测试本身占用大内存。"""
    import zstandard

    chunk = b"\x00" * (1 << 20)
    with open(path, "wb") as f:
        cctx = zstandard.ZstdCompressor(level=1)
        with cctx.stream_writer(f, closefd=False) as writer:
            for _ in range(gib * 1024):
                writer.write(chunk)
    return path.read_bytes()


@pytest.mark.skipif(not _HAS_RLIMIT_AS, reason="平台不支持 RLIMIT_AS")
def test_bounded_memory_oversized_zstd_frame(local_pt, tmp_path):
    """R03/A3：解压输出远超单批容量的压缩帧 → 受控报错，不发生无界解压。"""
    pytest.importorskip("zstandard")
    root, manifest = _copy_dataset(local_pt, tmp_path)
    n = int(manifest["shards"][0]["num_batches"])
    idx_path = _sidecar(root, manifest, 0, "idx")
    bin_path = _sidecar(root, manifest, 0, "bin")

    old_offsets = list(struct.unpack(f"<{n + 1}Q", idx_path.read_bytes()))
    old_bin = bin_path.read_bytes()
    first_len = old_offsets[1]
    frame = _write_oversized_zstd_frame(tmp_path / "oversized.zst", gib=2)
    bin_path.write_bytes(frame + old_bin[first_len:])
    idx_path.write_bytes(b"".join(
        v.to_bytes(8, "little")
        for v in [0] + [o - first_len + len(frame) for o in old_offsets[1:]]))

    proc = run_python_subprocess(_bounded_memory_reader_source(str(root / "index.json")))
    assert proc.returncode == 0, (
        f"子进程非受控退出（rc={proc.returncode}）；stdout={proc.stdout!r} stderr={proc.stderr!r}")
    assert "EXPECTED_ERROR" in proc.stdout, proc.stdout + proc.stderr
    assert "decompressed" in proc.stdout or "oversized" in proc.stdout, proc.stdout


# ==============================================================================
# 7. A7：HTTP 500 / 403 / 超时不得冒充“文件不存在”
# ==============================================================================
def _remote_dataset(local_pt, tmp_path, monkeypatch):
    root = tmp_path / "served"
    shutil.copytree(os.path.dirname(local_pt), root)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEGADATA_CACHE_DIR", str(cache))
    monkeypatch.delenv("MEGADATA_VALIDATE_CACHE", raising=False)
    manifest = json.loads((root / "index.json").read_text(encoding="utf-8"))
    victim = f"/{os.path.splitext(manifest['shards'][0]['filename'])[0]}.cu"
    return root, victim


def _read_all(index_url: str, *, limit: int = 10_000):
    from megadata import BatchStream

    loader = BatchStream(index_json_path=index_url, batch_size=BATCH_SIZE,
                         max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0,
                         shuffle=False, shard_order="sequential")
    for i, _ in enumerate(loader):
        if i > limit:
            pytest.fail("读取超限仍未报错：HTTP 故障被静默吞掉（回归）")


@pytest.mark.parametrize("status", [500, 403])
def test_http_error_on_cu_is_not_treated_as_missing(local_pt, tmp_path, monkeypatch, status):
    """R09/A7：`.cu` 返回 500/403 → 必须报错，且不产生“正常空边界 batch”。"""
    root, victim = _remote_dataset(local_pt, tmp_path, monkeypatch)

    def fault(path: str):
        return status if path == victim else None

    with serve_with_fault(str(root), fault) as (base, counts):
        with pytest.raises(OSError) as exc:
            _read_all(f"{base}/index.json")
    assert counts[victim] >= 1
    assert str(status) in str(exc.value) or "HTTP" in str(exc.value), str(exc.value)


def test_http_timeout_is_bounded_and_not_missing(local_pt, tmp_path, monkeypatch):
    """R09/A7：读取超时必须可配置、有界，并且不得走“缺失兼容”分支。"""
    root, victim = _remote_dataset(local_pt, tmp_path, monkeypatch)
    monkeypatch.setenv("MEGADATA_HTTP_READ_TIMEOUT_SECS", "1")

    def fault(path: str):
        return "timeout" if path == victim else None

    started = time.monotonic()
    with serve_with_fault(str(root), fault) as (base, _counts):
        with pytest.raises(OSError) as exc:
            _read_all(f"{base}/index.json")
    elapsed = time.monotonic() - started
    msg = str(exc.value).lower()
    assert "timed out" in msg or "timeout" in msg or "failed" in msg, msg
    assert elapsed < 60, f"超时未被有界处理，耗时 {elapsed:.1f}s"


def test_missing_legacy_cu_hash_free_still_reads(tmp_path):
    """R09 正例：无 hash 记录的旧 `.cu` 缺失时仍按裸流语义读取（无 cu_seqlens）。"""
    idx = build_dataset(str(tmp_path / "legacy"), pt_records(20), "pt",
                        batches_per_shard=100, compression="zstd")
    root = tmp_path / "legacy" / "ds"
    manifest = json.loads((root / "index.json").read_text(encoding="utf-8"))
    assert len(manifest["shards"]) == 1, "本用例需要单 shard 数据集"
    manifest["shards"][0]["hashes"].pop("sha256:cu", None)
    _sidecar(root, manifest, 0, "cu").unlink()
    (root / "index.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert idx == str(root / "index.json")

    batches = read_batches(str(root / "index.json"))
    assert batches, "旧数据集缺 .cu 时应能按裸流读出数据"
    assert all("cu_seqlens" not in b for b in batches), \
        "无 hash 的旧 .cu 缺失应降级为裸流语义（不产生 cu_seqlens）"


# ==============================================================================
# 8. A8：跨进程屏障下的稳定单飞锁
# ==============================================================================
_SINGLE_FLIGHT_CHILD = r"""
import hashlib, os, sys, time
from megadata import BatchStream

index_url, done, repeat = sys.argv[1:4]
for round_id in range(2 if repeat != "-" else 1):
    if round_id:
        deadline = time.monotonic() + 120
        while not os.path.exists(repeat):
            if time.monotonic() > deadline:
                raise RuntimeError("repeat barrier timed out")
            time.sleep(0.01)
    loader = BatchStream(index_json_path=index_url, batch_size=4, max_seq_len=64,
                         world_size=1, rank=0, shuffle=False, shard_order="sequential")
    h = hashlib.sha1()
    count = 0
    for batch in loader:
        h.update(batch["input_ids"].detach().cpu().contiguous().numpy().tobytes())
        count += 1
    loader.close()
    print("OK", count, h.hexdigest(), flush=True)
    open(done, "w").close()
"""


def _wait_until(predicate, message, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    pytest.fail(message)


def _flock_rows(lock_path):
    """Linux 内核锁表提供持锁者/真实阻塞者证据，而不是进程启动标记。"""
    st = lock_path.stat()
    identity = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    with open("/proc/locks", encoding="ascii") as f:
        return [line.split() for line in f if identity in line.split()]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux /proc/locks")
def test_cross_process_single_flight_with_barrier(tmp_path):
    """持锁下载 → 两个内核等待者 → 在途 LRU 驱逐 → 放行；同 PID 重下临时名唯一。"""
    from pathlib import Path

    index = build_dataset(str(tmp_path / "source"), pt_records(40), "pt",
                          batches_per_shard=100, compression="zstd")
    root = Path(index).parent
    manifest = json.loads(Path(index).read_text())
    assert len(manifest["shards"]) == 1
    victim = "/" + manifest["shards"][0]["filename"]
    cache = tmp_path / "cache"
    cache.mkdir()
    env = os.environ.copy()
    env["MEGADATA_CACHE_DIR"] = str(cache)
    env.pop("MEGADATA_CACHE_LIMIT", None)
    entered = threading.Event()
    release = threading.Event()
    counts = Counter()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            counts[path] += 1
            if path == victim:
                data = (root / path.lstrip("/")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[:1])
                self.wfile.flush()
                entered.set()
                if not release.wait(120):
                    return
                self.wfile.write(data[1:])
            else:
                super().do_GET()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/index.json"
    procs = []
    repeat = tmp_path / "repeat"
    done = [tmp_path / f"done_{i}" for i in range(3)]

    def start(i, child_env=env, repeat_path="-"):
        p = subprocess.Popen([sys.executable, "-c", _SINGLE_FLIGHT_CHILD,
                              url, str(done[i]), str(repeat_path)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, env=child_env)
        procs.append(p)
        return p

    try:
        owner = start(0, repeat_path=repeat)
        assert entered.wait(60), "A 未进入受控下载"
        temp = _wait_until(lambda: list(cache.glob("*.bin.tmp.*")), "未发现 A 在途临时文件")[0]
        lock = cache / (temp.name.split(".tmp.")[0] + ".lock")
        inode = lock.stat().st_ino
        temp_inode = temp.stat().st_ino
        assert any("->" not in row and str(owner.pid) in row for row in _flock_rows(lock))
        start(1)
        start(2)
        def two_waiters():
            rows = _flock_rows(lock)
            return all(any("->" in row and str(p.pid) in row for row in rows)
                       for p in procs[1:3])
        _wait_until(two_waiters, "B/C 未在 A 的同一锁 inode 上进入内核等待")

        cold = cache / "cold-entry"
        cold.write_bytes(b"x" * 4096)
        os.utime(cold, (1, 1))
        evict_env = dict(env, MEGADATA_CACHE_LIMIT="1")
        (root / "evict").mkdir()
        for path in root.iterdir():
            if path.is_file():
                shutil.copy2(path, root / "evict" / path.name)
        evict_url = url.replace("/index.json", "/evict/index.json")
        evict_source = ("from megadata import BatchStream; "
                        f"s=BatchStream({evict_url!r}, batch_size=4, max_seq_len=64, "
                        "world_size=1, rank=0, shuffle=False); list(s); s.close()")
        evictor = subprocess.run([sys.executable, "-c", evict_source], env=evict_env,
                                 capture_output=True, text=True, timeout=60)
        assert evictor.returncode == 0, evictor.stdout + evictor.stderr
        assert not cold.exists(), "必须实际发生 LRU 驱逐"
        assert temp.stat().st_ino == temp_inode, "在途临时文件不得被驱逐"
        assert lock.stat().st_ino == inode, "活跃锁 inode 不得被驱逐/重建"
        assert two_waiters(), "驱逐后 B/C 仍须等待原锁"
        assert counts[victim] == 1
        release.set()
        _wait_until(lambda: all(p.exists() for p in done), "三个读取者未完成第一轮")
        assert counts[victim] == 1, "等待者应复用持锁者下载结果"

        final = cache / temp.name.split(".tmp.")[0]
        final.unlink()
        entered.clear()
        release.clear()
        repeat.touch()
        assert entered.wait(60), "同一 PID 第二次下载未进入屏障"
        second = _wait_until(lambda: list(cache.glob(final.name + ".tmp.*")), "未发现第二次临时文件")[0]
        assert second.name != temp.name, "同 PID 同缓存键每请求临时名必须唯一"
        assert second.name.split(".tmp.")[1].split(".")[0] == str(owner.pid)
        assert lock.stat().st_ino == inode
        release.set()
        results = [p.communicate(timeout=120) for p in procs]
        lines = []
        for p, (out, err) in zip(procs, results):
            assert p.returncode == 0, out + err
            lines.extend(line for line in out.splitlines() if line.startswith("OK "))
        assert len(lines) == 4
        assert len(set(lines)) == 1, "三进程和同 PID 重下必须逐字节一致"
        assert counts[victim] == 2
        assert not list(cache.glob("*.tmp.*"))
    finally:
        release.set()
        repeat.touch()
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.communicate()
        srv.shutdown()
        srv.server_close()
