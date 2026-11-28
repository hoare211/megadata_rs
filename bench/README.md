# 基准测试（bench/）

目标：让性能结论**可复现、可比较、可审计**。本目录不预设吞吐目标，阈值须在基线测量后评审确定。

## 1. 组成

| 文件 | 作用 |
|---|---|
| `build_bench_datasets.py` | 构建固定语料的 PT / SFT / 多模态小数据集（需要 bbpe 分词器） |
| `throughput.py` | 单用例测量：预热、重复、延迟分位数、首批延迟、峰值 RSS、CPU 时间；可落盘 JSON |
| `matrix.py` | 矩阵编排：逐用例子进程、回环 HTTP 远端、汇总 `matrix.json` |
| `_metrics.py` | 指标与环境元数据（仅标准库） |
| `compression_bench.py` / `compare_baselines.py` / `third_party_tokenizer_bench.py` | 历史专项基准，语义未变 |

## 2. 快速开始

```bash
# 1) 构建数据集（默认 bench/data，可用 TOKENIZER_PATH 指定分词器）
python bench/build_bench_datasets.py --out bench/data

# 2) 单用例
python bench/throughput.py --index bench/data/pt/ds/index.json --steps 200 --repeat 2

# 3) 矩阵（ci 档约 1 分钟；full 档更久）
python bench/matrix.py --profile ci --out bench/out/20261121
```

## 3. 矩阵维度

| 维度 | ci 档 | full 档 |
|---|---|---|
| 工作负载 | PT、SFT、PT+SFT 混采、VLM | 同上 |
| 存储 | 本地、127.0.0.1 回环 HTTP（冷/热缓存） | 同上 |
| 拓扑 | 单流、Tier-1 `num_workers=2` | 同上（可扩展多 rank） |
| 阶段 | 持续读取 | 持续读取（构建/恢复/延迟媒体读取另测） |
| 指标 | batches/s、tokens/s、p50/p99、首批延迟、峰值 RSS、CPU 时间 | 同上 |

未执行维度（真实对象存储、GPU 传输、跨机、恢复耗时）必须在证据文档与 `matrix.json.limitations` 中标注。

## 4. 结果 schema

`throughput.py --json-out` 输出：

```json
{
  "label": "pt_local",
  "config": {"mode": "stream", "steps": 150, "repeat": 2, "...": "..."},
  "environment": {"python": "...", "torch": "...", "cpu_count": 8, "git_commit": "..."},
  "runs": [{"batches_per_sec": 0.0, "tokens_per_sec": 0.0, "latency_p50_ms": 0.0,
            "latency_p99_ms": 0.0, "first_batch_ms": 0.0, "peak_rss_bytes": 0,
            "cpu_seconds": 0.0}],
  "summary": {"batches_per_sec_median": 0.0, "tokens_per_sec_median": 0.0, "...": "..."},
  "limitations": ["..."]
}
```

`matrix.py` 额外输出 `matrix.json`（含每个用例的完整 payload 与限制清单）。

## 5. 测量纪律

- 固定硬件、软件版本、源码 commit、数据规模、随机种子与线程数；变化必须记录。
- 预热与测量分离；重复 ≥2 次，报中位数并保留每轮原始值。
- 本地与回环远端分开报告；不得把回环结果表述为真实云存储性能。
- `peak_rss` 是进程采样值（不含 worker 子进程），CPU 时间同理；需要整机口径时另测。
- 数据构建、tokenization、装箱与 padding 语义必须与对比对象一致；禁止通过少做工作获得表面优势。
