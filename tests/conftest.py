"""pytest 配置：把 tests/ 放进 sys.path，使共享工具 `_scenario_kit` 可被导入。

pytest 默认（importmode=prepend）也会插入该目录，但显式声明后不依赖 import-mode
与 rootdir 的推断，`pytest tests/xxx.py` / `pytest /abs/path/xxx.py`
（从任意 cwd 调用）都能工作。

迷你分词器兜底（二轮评审 §4.2 第 1 点）：仓库自带的 bbpe 分词器
（`../bbpe_rs/model_learn_tokenizer`）是 bbpe_rs 的训练产物、不入库——CI / 新克隆
环境下 mixer / resumption / cloud_io / s3_io / memory_leak 等核心域的测试会因
TOKENIZER_PATH 缺失整片 pytest.skip，覆盖率直接归零。这里在收集期**现训一个
几 KB 的迷你分词器**并注入 TOKENIZER_PATH，把"skip"降级为"全量执行"；仓库自带
分词器存在时优先使用（行为与历史一致），训练失败时保留原 skip 行为（不硬失败）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_TOKENIZER = os.path.join(_REPO_ROOT, "..", "bbpe_rs", "model_learn_tokenizer")

_MINI_TOKENIZER_SENTINELS = ["<|im_start|>", "<|im_end|>", "<pad>"]


def _train_mini_tokenizer():
    """用 bbpe_tokenizer 现训一个迷你分词器，返回其目录；失败返回 None。

    产物缓存于系统临时目录（按语料指纹命名）：语料不变时跨 pytest 会话复用，
    训练一次约 1 秒。
    """
    try:
        import bbpe_tokenizer
    except ImportError:
        return None

    import hashlib
    import tempfile

    corpus = "".join(
        f"mini tokenizer corpus line {i} the quick brown fox jumps over "
        f"中文测试语料内容 ab dc {i % 97} 😀\n"
        for i in range(300)
    )
    fingerprint = hashlib.sha1(corpus.encode("utf-8")).hexdigest()[:12]
    out_dir = os.path.join(tempfile.gettempdir(), f"megadata_mini_tokenizer_{fingerprint}")
    model_file = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(model_file):
        return out_dir

    try:
        os.makedirs(out_dir, exist_ok=True)
        corpus_file = os.path.join(out_dir, "corpus.txt")
        with open(corpus_file, "w", encoding="utf-8") as f:
            f.write(corpus)
        # vocab 600：ASCII 可见字符 + 常用中文 + 哨兵后留少量 merge 空间；
        # min_frequency=1 保证小语料也产出足够 merge。
        cfg = (
            bbpe_tokenizer.TrainerConfig(600)
            .with_pattern(bbpe_tokenizer.PatternFlavor.gpt4())
            .with_min_frequency(1)
            .with_special_tokens(_MINI_TOKENIZER_SENTINELS)
        )
        trainer = bbpe_tokenizer.BBPETrainer(cfg, None)
        trainer.train(bbpe_tokenizer.TextFileReader(corpus_file))
        trainer.save(model_file)
        return out_dir if os.path.exists(model_file) else None
    except Exception:  # noqa: BLE001 - 训练失败不阻塞测试收集，回退到既有 skip 行为
        return None


def _ensure_tokenizer_path() -> None:
    """TOKENIZER_PATH 未显式提供且仓库自带分词器缺失时，注入迷你分词器。"""
    explicit = os.environ.get("TOKENIZER_PATH")
    if explicit and os.path.exists(explicit):
        return
    if not explicit and os.path.isdir(_DEFAULT_TOKENIZER):
        # 与各测试文件的默认解析一致：让"仓库自带分词器"继续生效
        os.environ.setdefault("TOKENIZER_PATH", os.path.abspath(_DEFAULT_TOKENIZER))
        return
    mini = _train_mini_tokenizer()
    if mini:
        os.environ["TOKENIZER_PATH"] = mini


_ensure_tokenizer_path()


def pytest_configure(config):
    """注册自定义 marker（避免 unknown-marker 告警；CI 可 `-m "not slow"` 跳过）。"""
    config.addinivalue_line("markers", "slow: 吞吐/基线类耗时测试，可在快速 CI 跳过")
