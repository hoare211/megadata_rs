"""B1：核心不变量契约测试。

六类不变量（与《可靠性收敛与生产化开发计划》§五 B1 对应）：

1. 数据守恒：同语料不同 shard 聚合粒度下 batch 多重集一致，且与 manifest 计数一致。
2. 精确恢复：多个消费位置中断后逐批一致（单源）。
3. 状态分离：预取位置 / 已交付位置 / 已消费状态不得混用（整轮已预取但只消费一批）。
4. 失败保全：构建失败不破坏已有数据集，不留下半成品 manifest。
5. 生命周期：已交付 batch 在预取跨 shard 后仍可完成媒体延迟读取。
6. 错误语义：损坏输入报错，不冒充 EOF / 正常空数据。

这些用例面向公共 Python 接口（BatchStream / DataBuilder / read_video_blob），
不直接验证底层辅助函数。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import pytest

from _scenario_kit import (
    BATCH_SIZE,
    MAX_SEQ_LEN,
    batch_key,
    build_dataset,
    pt_records,
    read_batches,
    total_batches,
)


@pytest.fixture(scope="module")
def contract_pt(tmp_path_factory):
    """同一语料的两种 shard 聚合粒度（batch 组成不变，仅物理分组不同）。"""
    base = tmp_path_factory.mktemp("contract_pt")
    return {
        "one": build_dataset(str(base / "one"), pt_records(120), "pt",
                             batches_per_shard=1, compression="zstd"),
        "agg": build_dataset(str(base / "agg"), pt_records(120), "pt",
                             batches_per_shard=4, compression="zstd"),
    }


def _keys(index):
    return [batch_key(b) for b in read_batches(index)]


# ==============================================================================
# 1. 数据守恒
# ==============================================================================
def test_invariant_data_conservation(contract_pt):
    one = _keys(contract_pt["one"])
    agg = _keys(contract_pt["agg"])
    assert len(one) == len(agg) == total_batches(contract_pt["one"])
    assert len(set(one)) == len(one), "同一轮内出现重复 batch"
    assert sorted(one) == sorted(agg), "不同聚合粒度读出的 batch 多重集必须一致"


# ==============================================================================
# 2. 精确恢复（多个消费位置）
# ==============================================================================
def test_invariant_exact_resume_at_multiple_positions(contract_pt):
    from megadata import BatchStream

    index = contract_pt["agg"]
    baseline = [batch_key(b) for b in read_batches(index, shard_order="sequential")]
    total = len(baseline)
    assert total >= 4

    for pos in (1, total // 2, total - 1):
        loader = BatchStream(index_json_path=index, batch_size=BATCH_SIZE,
                             max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0,
                             seed=7, shuffle=False, shard_order="sequential")
        it = iter(loader)
        head = [batch_key(next(it)) for _ in range(pos)]
        assert head == baseline[:pos], f"中断位置 {pos} 前的数据与基线不一致"
        state = loader.state_dict()
        loader.close()

        resumed = BatchStream(index_json_path=index, batch_size=BATCH_SIZE,
                              max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0,
                              seed=7, shuffle=False, shard_order="sequential")
        resumed.load_state_dict(state)
        tail = [batch_key(b) for b in resumed]
        resumed.close()
        assert tail == baseline[pos:], f"恢复位置 {pos} 后的数据与连续运行不一致"


# ==============================================================================
# 3. 状态分离（预取完成 ≠ 消费完成）
# ==============================================================================
def test_invariant_prefetch_is_not_consumption(contract_pt):
    """整轮可能已预取到队列里；快照必须按「已消费」而非「已产出」记账。"""
    from megadata import BatchStream

    index = contract_pt["agg"]
    baseline = [batch_key(b) for b in read_batches(index, shard_order="sequential")]

    loader = BatchStream(index_json_path=index, batch_size=BATCH_SIZE,
                         max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0,
                         seed=7, shuffle=False, shard_order="sequential",
                         predownload=16)
    it = iter(loader)
    first = batch_key(next(it))
    assert first == baseline[0]
    state = loader.state_dict()
    assert state["in_epoch_pos"] == 1, "快照位置必须是已消费位置"
    loader.close()

    resumed = BatchStream(index_json_path=index, batch_size=BATCH_SIZE,
                          max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0,
                          seed=7, shuffle=False, shard_order="sequential")
    resumed.load_state_dict(state)
    tail = [batch_key(b) for b in resumed]
    resumed.close()
    assert tail == baseline[1:], "预取窗口内的 batch 不得被 checkpoint 当成已消费"


# ==============================================================================
# 4. 失败保全
# ==============================================================================
def test_invariant_failed_build_preserves_existing_dataset(tmp_path):
    out = tmp_path / "ds"
    idx = build_dataset(str(out), pt_records(40), "pt", batches_per_shard=4)
    from pathlib import Path

    root = Path(idx).parent
    def snapshot():
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    baseline = _keys(idx)
    assert "index.json" in before
    assert any(name.endswith(".bin") for name in before)
    assert baseline

    with pytest.raises(Exception, match="not empty"):
        build_dataset(str(out), pt_records(40), "pt", batches_per_shard=4)

    assert snapshot() == before, "失败构建不得改动、删除或新增数据集内任何文件"
    assert _keys(idx) == baseline, "失败后必须仍能逐批读取原数据集"


def test_invariant_mid_build_failure_never_publishes_manifest(tmp_path):
    """FIFO 暂停输入，确认真实 shard 已写出后再注入非法 UTF-8。"""
    import threading
    import time
    from megadata import DataBuilder
    from _scenario_kit import tokenizer_path

    fifo = tmp_path / "input.jsonl"
    os.mkfifo(fifo)
    out = tmp_path / "partial"
    observed = []
    errors = []

    def feed():
        try:
            with open(fifo, "wb", buffering=0) as stream:
                payload = ("\n".join(json.dumps(row) for row in pt_records(18000)) + "\n").encode()
                stream.write(payload)
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    shards = list(out.rglob("shard_*.bin")) if out.exists() else []
                    if any(p.stat().st_size > 0 for p in shards):
                        observed.extend(str(p.relative_to(out)) for p in shards)
                        assert not (out / "index.json").exists()
                        break
                    time.sleep(0.01)
                stream.write(b'{"text":"\xff\xfe"}\n')
        except BaseException as exc:
            errors.append(exc)

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    builder = DataBuilder(tokenizer_path=tokenizer_path(), max_seq_len=MAX_SEQ_LEN)
    try:
        with pytest.raises(OSError, match="Failed to read input"):
            builder.build_dataset([str(fifo)], str(out), mode="pt",
                                  batch_size=BATCH_SIZE, eos_id=2,
                                  batches_per_shard=4, compression="none")
    finally:
        writer.join(timeout=40)
    assert not writer.is_alive(), "输入线程必须完成"
    assert not errors, errors
    assert observed, "必须先观察到真实非空 shard，再触发中途失败"
    assert not list(out.rglob("index.json")), "失败不得发布任何 manifest"
    assert not list(out.rglob("shard_*")), "中途失败必须清理实际已写出的 shard"


# ==============================================================================
# 5. 生命周期（延迟媒体读取）
# ==============================================================================
def test_invariant_media_lifecycle_across_shard_switch(tmp_path):
    import test_mm_p3b_video as vid
    from megadata import BatchStream
    from megadata.engine import read_video_blob

    rows = [vid.video_row(ts=float(i), dur=1.0) for i in range(4)]
    jsonl = vid.write_jsonl(tmp_path / "v.jsonl", rows)
    out = tmp_path / "out_v"
    vid.build_video(
        vid.video_cfg(jsonl, out, bs=1, msl=512, msl_visual=512, batches_per_shard=1),
        msl=512,
    )

    loader = BatchStream(index_json_path=os.path.join(str(out), "index.json"),
                         batch_size=1, max_seq_len=512, world_size=1, rank=0,
                         shuffle=False, shard_order="sequential")
    it = iter(loader)
    first = next(it)
    assert first["videos"]
    rest = list(it)                       # 消费到轮末：预取已跨过多个 shard
    assert rest, "数据集应包含多个 batch"

    blob = read_video_blob(first["videos"][0])
    assert blob.numpy().tobytes() == vid.make_video_payload(512), \
        "已交付 batch 的媒体在 shard 切换后必须仍可读"


# ==============================================================================
# 6. 错误语义（损坏 ≠ EOF / 正常空数据）
# ==============================================================================
def test_invariant_corruption_is_not_eof(contract_pt, tmp_path):
    root = tmp_path / "corrupt"
    shutil.copytree(os.path.dirname(contract_pt["agg"]), root)
    bins = sorted(p for p in root.iterdir() if p.name.endswith(".bin"))
    assert bins
    bins[0].write_bytes(b"")

    from megadata import BatchStream

    with pytest.raises(OSError):
        for i, _ in enumerate(BatchStream(
                index_json_path=str(root / "index.json"), batch_size=BATCH_SIZE,
                max_seq_len=MAX_SEQ_LEN, world_size=1, rank=0, shuffle=False)):
            if i > 10_000:
                pytest.fail("截断 shard 被当成正常 EOF（回归）")
