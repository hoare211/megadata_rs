#!/usr/bin/env python3
"""按固定版本准备上游 `bbpe_rs`（D1：消除隐式兄弟目录假设）。

用法：
    BBPE_RS_REPO=your-org/bbpe_rs BBPE_RS_REF=<commit> \\
        python tools/bootstrap_bbpe_rs.py --dest ../bbpe_rs

    # 已存在的兄弟目录：只校验，不改动（默认）
    python tools/bootstrap_bbpe_rs.py --dest ../bbpe_rs --ref <commit>

    # 显式允许 checkout 到目标 commit
    python tools/bootstrap_bbpe_rs.py --dest ../bbpe_rs --ref <commit> --checkout

规则：
- `--repo` / `--ref` 必须显式提供（或经环境变量），不提供默认分支/默认提交。
- `--ref` 必须为完整 40 位 commit SHA；拒绝移动 branch/tag 和脏工作树。
- 已存在的目录若不是 git 仓库 → 报错；不会覆盖用户文件（除非 `--reclone`）。
- 全程不访问网络之外的隐式路径：clone 地址就是 `--repo`（支持本地路径）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys


def _run(cmd, *, cwd=None, check=True):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise SystemExit(f"命令失败: {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")
    return res


def _git(dest, *args, check=True):
    return _run(["git", "-C", dest, *args], check=check)


def resolve_commit(dest: str, ref: str) -> str:
    # 本地已有对象先解析；失败再 fetch 一次
    res = _git(dest, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if res.returncode != 0:
        _git(dest, "fetch", "--all", "--tags", check=False)
        res = _git(dest, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if res.returncode != 0:
        raise SystemExit(f"无法在 {dest} 解析 ref={ref!r}（先 fetch 或检查拼写）")
    return res.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="准备固定版本的 bbpe_rs")
    parser.add_argument("--dest", default=os.environ.get("BBPE_RS_DEST", "../bbpe_rs"))
    parser.add_argument("--repo", default=os.environ.get("BBPE_RS_REPO", ""))
    parser.add_argument("--ref", default=os.environ.get("BBPE_RS_REF", ""))
    parser.add_argument("--checkout", action="store_true",
                        help="已存在仓库时 checkout 到目标 commit（默认只校验）")
    parser.add_argument("--reclone", action="store_true",
                        help="删除目标目录后重新 clone（危险；需显式确认）")
    args = parser.parse_args()

    repo = args.repo.strip()
    ref = args.ref.strip()
    if not repo or not ref:
        parser.error("必须提供 --repo 与 --ref（或 BBPE_RS_REPO / BBPE_RS_REF）")

    if not re.fullmatch(r"[0-9a-fA-F]{40}", ref):
        parser.error("--ref 必须是完整的 40 位 commit SHA，不接受移动 branch/tag")
    ref = ref.lower()
    dest = os.path.abspath(args.dest)
    summary = {"dest": dest, "repo": repo, "ref": ref}

    if os.path.exists(dest):
        if not os.path.isdir(os.path.join(dest, ".git")):
            raise SystemExit(
                f"{dest} 已存在但不是 git 仓库；拒绝覆盖。请移走该目录或显式 --reclone。")
        if args.reclone:
            shutil.rmtree(dest)
        else:
            if _git(dest, "status", "--porcelain", "--untracked-files=all").stdout.strip():
                raise SystemExit(f"{dest} 工作树不洁净，拒绝校验或 checkout")
            commit = resolve_commit(dest, ref)
            head = _git(dest, "rev-parse", "HEAD").stdout.strip()
            summary.update({"commit": commit, "head": head, "action": "verify"})
            if head != commit:
                if not args.checkout:
                    raise SystemExit(
                        f"{dest} HEAD={head} 与 ref={ref} 解析出的 {commit} 不一致；"
                        "加 --checkout 显式切换，或改用匹配的目录。")
                _git(dest, "checkout", "--detach", commit)
                summary["action"] = "checkout"
                summary["head"] = commit
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)
    _run(["git", "clone", repo, dest])
    commit = resolve_commit(dest, ref)
    _git(dest, "checkout", "--detach", commit)
    summary.update({"commit": commit, "head": commit, "action": "clone"})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
