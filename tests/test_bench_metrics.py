import argparse
import json
import urllib.request
from pathlib import Path

import pytest

from bench import _metrics, matrix, throughput


def _args(tmp_path, state="none"):
    return argparse.Namespace(
        mode="stream", index=["index.json"], warmup=1, steps=1, repeat=2,
        batch_size=1, max_seq_len=1, num_workers=0, num_epochs=0,
        cache_dir=str(tmp_path / "cache"), cache_state=state,
        metrics_url="metrics" if state != "none" else "",
        label="test", json_out="",
    )


def _result(first):
    return dict(batches_per_sec=first, tokens_per_sec=first,
                latency_p50_ms=first, latency_p99_ms=first,
                first_batch_ms=first, cpu_seconds=first, peak_rss_bytes=1)


def test_percentiles_are_nearest_rank():
    assert _metrics.percentile([1, 2, 3, 4], 50) == 2
    assert _metrics.percentile(range(1, 101), 99) == 99
    assert _metrics.percentile([], 50) == 0
    assert _metrics.percentile([4, 1], 0) == 1
    assert _metrics.percentile([4, 1], 100) == 4


def test_even_repeat_median(tmp_path, monkeypatch):
    results = iter([_result(1799.823), _result(2.745)])
    monkeypatch.setattr(throughput, "_isolated_run", lambda args: next(results))
    monkeypatch.setattr(throughput, "environment_metadata", lambda root: {})
    payload = throughput.bench(_args(tmp_path))
    assert payload["summary"]["first_batch_ms_median"] == pytest.approx(901.284)
    assert _metrics.summarize(payload["runs"])["first_batch_ms_median"] == pytest.approx(901.284)


@pytest.mark.parametrize("state", ["cold", "warm"])
def test_cache_reset_and_download_verification(tmp_path, monkeypatch, state):
    args = _args(tmp_path, state)
    cache = Path(args.cache_dir)
    cache.mkdir()
    marker = cache / "cached.bin"
    marker.write_text("old")
    counts = iter([{}, {"/shard.bin": 1}, {"/shard.bin": 1}, {"/shard.bin": 2}]
                  if state == "cold" else [{"/shard.bin": 1}] * 4)
    monkeypatch.setattr(throughput, "_download_counts", lambda url: next(counts))
    monkeypatch.setattr(throughput, "environment_metadata", lambda root: {})

    def run(args):
        assert marker.exists() == (state == "warm")
        marker.write_text("new")
        return _result(1)

    monkeypatch.setattr(throughput, "_isolated_run", run)
    payload = throughput.bench(args)
    assert all(run["cache_verified"] for run in payload["runs"])
    assert [run["data_download_count"] for run in payload["runs"]] == ([1, 1] if state == "cold" else [0, 0])


def test_warm_download_is_rejected(tmp_path, monkeypatch):
    counts = iter([{}, {"/shard.bin": 1}])
    monkeypatch.setattr(throughput, "_download_counts", lambda url: next(counts))
    monkeypatch.setattr(throughput, "_isolated_run", lambda args: _result(1))
    with pytest.raises(RuntimeError, match="warm cache verification failed"):
        throughput.bench(_args(tmp_path, "warm"))


def test_server_counts_actual_payload_gets(tmp_path):
    (tmp_path / "shard.bin").write_bytes(b"payload")
    with matrix.serve_dir(str(tmp_path)) as base:
        assert throughput._download_counts(base + "/__bench_metrics__") == {}
        with urllib.request.urlopen(base + "/shard.bin") as response:
            assert response.read() == b"payload"
        assert throughput._download_counts(base + "/__bench_metrics__") == {"/shard.bin": 1}


def test_matrix_cold_warm_share_url(tmp_path, monkeypatch):
    cases = [dict(name="cold", dataset="pt", mode="stream", steps=1, warmup=1,
                  repeat=2, remote=True, cold=True),
             dict(name="warm", dataset="pt", mode="stream", steps=1, warmup=1,
                  repeat=2, remote=True, cold=False)]
    monkeypatch.setitem(matrix.PROFILES, "test", cases)
    datasets = tmp_path / "data"
    datasets.mkdir()
    (datasets / "manifest.json").write_text("{}")
    monkeypatch.setattr(matrix, "ensure_datasets", lambda *a, **kw: {
        "datasets": {"pt": str(datasets / "index.json")}})
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        output = cmd[cmd.index("--json-out") + 1]
        Path(output).write_text(json.dumps({"label": cmd[-1], "summary": {
            "batches_per_sec_median": 1, "tokens_per_sec_median": 1,
            "latency_p50_ms_median": 1, "latency_p99_ms_median": 1}}))

    monkeypatch.setattr(matrix.subprocess, "run", run)
    matrix.run_matrix("test", str(tmp_path / "out"), datasets_dir=str(datasets), skip_build=True)
    assert commands[0][commands[0].index("--index") + 1] == commands[1][commands[1].index("--index") + 1]
    assert [cmd[cmd.index("--cache-state") + 1] for cmd in commands] == ["cold", "warm"]
