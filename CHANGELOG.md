# 更新日志

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [0.3.0] - 2026-11-28

同步上层项目 `feat/multimodal-expansion` 的可靠性收敛成果。

### Added

- **跨进程视频引用**：batch 携带可重建的视频引用，接收进程按 manifest
  重新定位并校验 sha256；文件替换、代际不符或越界时显式报错。
- **HTTP 超时控制**：新增 `MEGADATA_HTTP_CONNECT_TIMEOUT_SECS` 与
  `MEGADATA_HTTP_READ_TIMEOUT_SECS`，避免连接或 body 读取无限阻塞。
- **发布溯源与验收门**：扩展暴露源码 commit/dirty 构建信息，新增发布一致性
  检查、测试跳过门、契约不变量与确定性故障回归测试。
- **可复现基准矩阵**：新增基准数据构建、指标采集、矩阵运行脚本及对应测试。

### Changed

- 流读取、预取、取消、续训与多媒体生命周期按可靠性复审结果加固，错误不再
  被静默解释为 EOF 或空数据。
- Rust 最低工具链口径明确为 1.88；开发构建隔离 target 目录并精简调试产物。
- `bbpe_rs` 升级至 crates.io 0.5.0，保持模型格式 v1 兼容；分词器状态改经
  只读 `state()` 访问，公开仓库仍不依赖兄弟目录。
- PyPI 分发名调整为 `megadata-rs`，避免与已有项目重名；Python 导入名仍为
  `megadata`。

## [0.2.0] - 2026-11-10

首个公开版本。

### Added

- **双模打包引擎**：SFT（Document-Aware 二维装箱 + ChatML 模板渲染 + `-100` 掩码）、
  PT（Greedy Packing 无缝拼接），统一输出 `cu_seqlens` 供 varlen attention 使用。
- **零拷贝 FFI**：自研 DLPack C ABI 与 Arrow C Data Interface，Rust 堆内存在 O(1) 内
  转交 PyTorch Tensor，Python 端零字节拷贝。
- **多源温度混采**：`MixBatchStream` 按温度采样在底层并发抽样，运行时调 `update_temperature()`。
- **确定性分片与秒级续训**：确定性 PRNG + 轮询分配划分 shard；劫持 PRNG 与文件偏移，
  断点恢复可 100% 还原跨源抽取顺序（`state_dict` 仅几十字节）。
- **生产级控制面**：shard 聚合（默认按 ~128MB）、`index.json` 记录 sha256、
  云端原子下载 + 重试 + 跨进程单飞 + LRU 有界缓存、预取滑窗节流、置换表 shuffle、
  弹性扩缩容（`relaxed` + `num_canonical_nodes`）、三维 world 拓扑。
- **可选压缩**：PT 裸流 per-batch zstd frame（`Zstd-MDS`，保留 O(1) 随机寻址，默认开启）；
  SFT 走 Arrow IPC 原生 zstd/lz4。
- **Tier-1 生态接入**：`StreamingDataset(IterableDataset)` + `MegadataDataLoader(DataLoader)`，
  HF Trainer / Lightning 可直接使用。
- **多模态扩展**：图像/音频/视频 sidecar（`col_img_blob` / `col_img_rec` / `mm_cu`），
  音视频时间对齐，tar/parquet 源读取。
- **文档级旁路列**：`doc_ids` / `loss_weights` 零拷贝透出（i32 / f16）。
- **文档**：英文 `README.md` + 中文 `README.zh-CN.md`；英文上手文档
  `docs/guide/usage.md`，完整参考 `docs/guide/使用指南.md`。
- **工具链**：`tools/verify/` 九阶段端到端验收脚本、`bench/throughput.py`、
  `bench/compression_bench.py`、`bench/compare_baselines.py`、`tools/docs_lint.py`。

### Notes

- 接口协议为 **v3**（相对 v1/v2 完全重置，旧类名不保留别名）。
  迁移映射见 [MIGRATION.md](MIGRATION.md)。
- 构建依赖 `bbpe_rs` v0.1.0（crates.io），cargo 自动拉取。
