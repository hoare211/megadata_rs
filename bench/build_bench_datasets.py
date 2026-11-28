"""构建基准矩阵所需的小数据集（PT / SFT / 多模态）。

固定语料与参数，保证同机重复构建可复现；产物只用于测量，不代表训练质量。
依赖仓库自带的 bbpe 分词器（`TOKENIZER_PATH` 或 `../bbpe_rs/model_learn_tokenizer`）。

用法：
    python bench/build_bench_datasets.py --out bench/data
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MAX_SEQ_LEN = 512
BATCH_SIZE = 8
PT_DOCS = 20000
SFT_DOCS = 10000
VLM_ROWS = 400

IMG_BASE = 32000
IMG_RANGE = (IMG_BASE, IMG_BASE + 100, "image")
VID_BASE = 34000
VID_RANGE = (VID_BASE, VID_BASE + 4096, "video")
VFRAMES = 16
VRESIZE = (64, 64)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
)


def tokenizer_path() -> str:
    path = os.path.abspath(
        os.environ.get("TOKENIZER_PATH") or os.path.join(REPO_ROOT, "..", "bbpe_rs",
                                                         "model_learn_tokenizer")
    )
    if not os.path.isdir(path):
        raise SystemExit(f"未找到分词器目录：{path}（用 TOKENIZER_PATH 指定）")
    return path


def _write_jsonl(path: str, rows) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _pt_rows(n: int):
    return [{"text": f"bench pt doc {i} 中文语料 the quick brown fox {i * 7} " * 2}
            for i in range(n)]


def _sft_rows(n: int):
    return [{"messages": [
        {"role": "user", "content": f"bench question {i}"},
        {"role": "assistant", "content": f"bench answer {i} with some content"},
    ]} for i in range(n)]


def _media_payload(n: int, seed: int) -> bytes:
    return bytes(((i * 3 + seed) % 256) for i in range(n))


def _vlm_rows(n: int):
    rows = []
    for i in range(n):
        img = base64.b64encode(_media_payload(64, i)).decode()
        if i % 2 == 0:
            rows.append({
                "image_b64": img,
                "image_meta": {"width": 16, "height": 16},
                "timestamp": float(i % 4),
                "text": f"bench image {i}",
            })
        else:
            rows.append({
                "video_b64": base64.b64encode(_media_payload(512, i)).decode(),
                "video_media_type": "video/mp4",
                "video_meta": {"fps": 30.0, "n_frames_total": 900, "duration_sec": 1.0},
                "timestamp": float(i % 4),
                "text": f"bench video {i}",
            })
    return rows


def _frame_fn(payload: bytes, indices):
    return [bytes(((i * 7 + 11) % 256) for _ in range(64)) for i in indices]


def build_all(out_root: str, *, force: bool = False) -> dict:
    from megadata import BuildConfig, DataBuilder
    from megadata.modality_adapter import make_vlm_encode_callback

    if force and os.path.isdir(out_root):
        shutil.rmtree(out_root)
    os.makedirs(out_root, exist_ok=True)
    tok = tokenizer_path()
    built = {"tokenizer": tok, "datasets": {}}

    def build(name: str, rows, cfg_kwargs, *, msl=MAX_SEQ_LEN, encoder=None):
        base = os.path.join(out_root, name)
        os.makedirs(base, exist_ok=True)
        raw = _write_jsonl(os.path.join(base, "raw.jsonl"), rows)
        out = os.path.join(base, "ds")
        cfg = BuildConfig(input_paths=[raw], output_dir=out, **cfg_kwargs)
        builder = DataBuilder(tokenizer_path=tok, max_seq_len=msl)
        builder.build_dataset(cfg, modality_encoder=encoder)
        index = os.path.join(out, "index.json")
        built["datasets"][name] = index
        print(f"[built] {name}: {index}")
        return index

    build("pt", _pt_rows(PT_DOCS), dict(
        mode="pt", batch_size=BATCH_SIZE, batches_per_shard=32, compression="zstd",
        template_str=CHAT_TEMPLATE,
    ))
    build("sft", _sft_rows(SFT_DOCS), dict(
        mode="sft", batch_size=BATCH_SIZE, batches_per_shard=16,
        compression="auto", template_str=CHAT_TEMPLATE,
    ))
    encoder = make_vlm_encode_callback(
        image_range_start=IMG_BASE, video_range_start=VID_BASE,
        video_n_frames=VFRAMES, video_resize=VRESIZE, frame_fn=_frame_fn,
    )
    build("vlm", _vlm_rows(VLM_ROWS), dict(
        mode="vlm", batch_size=4, batches_per_shard=8,
        modality_id_ranges=[IMG_RANGE, VID_RANGE],
        max_visual_tokens_per_sample=MAX_SEQ_LEN,
        video_n_frames=VFRAMES, video_resize=VRESIZE,
    ), encoder=encoder)

    meta_path = os.path.join(out_root, "manifest.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(built, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[built] {meta_path}")
    return built


def main() -> int:
    parser = argparse.ArgumentParser(description="构建基准数据集（PT/SFT/VLM）")
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "bench", "data"))
    parser.add_argument("--force", action="store_true", help="删除并重建输出目录")
    args = parser.parse_args()
    build_all(args.out, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
