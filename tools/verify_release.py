#!/usr/bin/env python3
"""发布一致性检查：版本、安装来源与构建新鲜度。

检查项：
1. `Cargo.toml` / `pyproject.toml` / 已安装 `megadata` / `megadata.__version__` 版本一致。
2. `megadata._rust` 内嵌源码 SHA/dirty 信息完整且输入洁净。
3. `--expected-commit` 与二进制内嵌完整 SHA 一致。
4. `bbpe_source` 必须为 `crates.io`，与公开仓库依赖方式一致。
5. `--strict-fresh` 时扩展 mtime 必须不早于 `src/**/*.rs` 与 `python/megadata/*.py` 的最新 mtime。

用法：
    python tools/verify_release.py  # 默认对照当前仓库 HEAD
    python tools/verify_release.py --expected-commit <完整SHA>

无法推导期望 SHA 时失败。时间戳仅为附加诊断。
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _toml_version(path: str, key: str = "version") -> str:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    m = re.search(rf'^\s*{re.escape(key)}\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1) if m else ""


def _toml_project_name(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    project = re.search(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
    if not project:
        return ""
    match = re.search(r'^\s*name\s*=\s*"([^"]+)"', project.group(1), re.MULTILINE)
    return match.group(1) if match else ""


def _git_head(root=None) -> str:
    try:
        out = subprocess.run(["git", "-C", root or ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _newest_mtime(patterns) -> tuple[float, str]:
    newest, name = 0.0, ""
    for pattern in patterns:
        for path in glob.glob(os.path.join(ROOT, pattern), recursive=True):
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if mtime > newest:
                newest, name = mtime, path
    return newest, name


def validate_build_info(build, expected_commit):
    errors = []
    if not isinstance(build, dict):
        return ["扩展缺少二进制构建溯源 __build_info__"]
    actual = build.get("source_commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", actual):
        errors.append(f"构建信息 source_commit 无效: {actual!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", expected_commit or ""):
        errors.append(f"缺少有效的期望 source_commit 完整 SHA: {expected_commit!r}")
    elif actual != expected_commit:
        errors.append(f"二进制 source_commit={actual} 与期望 {expected_commit} 不匹配")
    if build.get("source_dirty") is not False:
        errors.append("二进制构建输入不洁净或未知: source_dirty")
    if build.get("bbpe_source") != "crates.io":
        errors.append(f"构建信息 bbpe_source 无效: {build.get('bbpe_source')!r}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="发布一致性检查")
    source_default = _git_head(ROOT)
    parser.add_argument("--expected-commit", default=source_default)
    parser.add_argument("--strict-fresh", action="store_true")
    args = parser.parse_args()

    errors = []
    warnings = []
    info = {}

    cargo = _toml_version(os.path.join(ROOT, "Cargo.toml"))
    pyproject_path = os.path.join(ROOT, "pyproject.toml")
    pyproject = _toml_version(pyproject_path)
    distribution = _toml_project_name(pyproject_path)
    info["cargo_version"] = cargo
    info["pyproject_version"] = pyproject
    info["distribution"] = distribution
    if not cargo or not pyproject or cargo != pyproject:
        errors.append(f"版本不一致：Cargo.toml={cargo!r} pyproject.toml={pyproject!r}")
    if not distribution:
        errors.append("pyproject.toml 缺少 [project].name")

    try:
        import megadata
        import megadata._rust as rust_ext

        info["megadata_version"] = getattr(megadata, "__version__", "")
        info["extension"] = getattr(rust_ext, "__file__", "")
        info["build_info"] = getattr(rust_ext, "__build_info__", None)
        errors.extend(validate_build_info(info["build_info"], args.expected_commit))
        try:
            info["dist_version"] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            errors.append(f"已安装发行版元数据缺失（{distribution} 未通过 pip/maturin 安装？）")
    except Exception as e:  # noqa: BLE001 - 发布检查需要报告而非堆栈
        errors.append(f"导入 megadata 失败：{e}")
        info["extension"] = ""
        info["megadata_version"] = ""

    if info.get("megadata_version") and pyproject and info["megadata_version"] != pyproject:
        errors.append(
            f"已安装 megadata.__version__={info['megadata_version']} 与 pyproject={pyproject} 不一致")
    if info.get("dist_version") and pyproject and info["dist_version"] != pyproject:
        errors.append(
            f"发行版元数据版本 {info['dist_version']} 与 pyproject={pyproject} 不一致")

    ext = info.get("extension") or ""
    if not ext or not os.path.exists(ext):
        errors.append(f"Rust 扩展文件不存在：{ext!r}")
    elif not os.path.abspath(ext).startswith(ROOT):
        warnings.append(f"扩展不在当前源码树内：{ext}（确认它由本仓库源码构建）")

    head = _git_head()
    info["git_head"] = head
    if args.expected_commit:
        want = args.expected_commit.strip()
        if not head.startswith(want):
            errors.append(f"git HEAD={head or 'unknown'} 与期望 commit={want} 不匹配")

    if args.strict_fresh and ext and os.path.exists(ext):
        newest, newest_path = _newest_mtime((
            "src/**/*.rs", "python/megadata/*.py", "Cargo.toml", "Cargo.lock",
        ))
        if newest > os.path.getmtime(ext):
            errors.append(
                f"扩展旧于源码：{ext} mtime < {newest_path}；请重新 maturin develop --release")

    info["errors"] = errors
    info["warnings"] = warnings
    import json
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if errors:
        print(f"发布检查失败：{len(errors)} error / {len(warnings)} warning")
        return 1
    print(f"发布检查通过：0 error / {len(warnings)} warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
