#!/usr/bin/env python3
"""测试跳过门（D2）：核心测试被跳过时显式失败，并统计跳过项。

用法：
    python tools/test_gate.py                       # 跑 tests/，只允许已知可选依赖跳过
    python tools/test_gate.py --no-skips tests/test_protocol.py   # 任何 skip 都失败
    python tools/test_gate.py --extra-allow "moto" # 追加允许的跳过原因正则

规则：
- pytest 本身失败/报错 → 透传非 0。
- 跳过原因命中允许清单 → 计入 optional skips（显式打印）。
- 其它 skip → 失败（避免“全绿但核心功能长期只被 skip”）。
- `--no-skips` 用于发布门：任何 skip 都失败。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

#: 仅限“环境缺少可选依赖/外部产物”的跳过；新增项必须有明确理由。
DEFAULT_ALLOW = (
    r"needs the sibling bbpe_tokenizer",
    r"requires boto3",
    r"未找到分词器",
    r"could not import 'tokenizers'",
    r"No module named 'tokenizers'",
    r"requires the 'tokenizers' package",
    r"requires 'moto'",
)

def read_skips(path):
    root = ElementTree.parse(path).getroot()
    return [(1, case.get("file") or case.get("classname", ""),
             int(case.get("line", "0")), skipped.get("message", "") + " " + (skipped.text or ""))
            for case in root.iter("testcase") for skipped in case.findall("skipped")]


def main() -> int:
    parser = argparse.ArgumentParser(description="pytest 跳过门")
    parser.add_argument("--no-skips", action="store_true", help="任何跳过都失败（发布门）")
    parser.add_argument("--extra-allow", action="append", default=[],
                        help="追加允许的跳过原因正则（可多次）")
    parser.add_argument("paths", nargs="*", default=["tests/"], help="pytest 目标（默认 tests/）")
    parser.add_argument("--pytest-arg", action="append", default=[],
                        help="透传给 pytest 的额外参数（如 -k expr）")
    args = parser.parse_args()

    allow = [] if args.no_skips else [re.compile(p) for p in (*DEFAULT_ALLOW, *args.extra_allow)]
    with tempfile.TemporaryDirectory(prefix="megadata-gate-") as tmp:
        report = Path(tmp) / "pytest.xml"
        cmd = [sys.executable, "-m", "pytest", *args.paths, "-q", *args.pytest_arg,
               f"--junitxml={report}"]
        print(f"[gate] {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        try:
            skips = read_skips(report)
        except (OSError, ElementTree.ParseError, ValueError) as exc:
            print(f"[gate] 结构化测试报告缺失或损坏 → 失败: {exc}")
            return proc.returncode or 1

    unexpected = []
    allowed = []
    for count, path, lineno, reason in skips:
        if any(r.search(reason) for r in allow):
            allowed.append((count, path, lineno, reason))
        else:
            unexpected.append((count, path, lineno, reason))

    print(f"\n[gate] optional skips: {len(allowed)}  unexpected skips: {len(unexpected)}")
    for count, path, lineno, reason in allowed:
        print(f"  ALLOW  {path}:{lineno} x{count}: {reason}")
    for count, path, lineno, reason in unexpected:
        print(f"  FAIL   {path}:{lineno} x{count}: {reason}")

    if proc.returncode != 0:
        print(f"[gate] pytest 失败（rc={proc.returncode}）")
        return proc.returncode
    if unexpected:
        print("[gate] 核心测试被跳过且未在允许清单内 → 失败")
        return 1
    print("[gate] 通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
