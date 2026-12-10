"""
Fetch pinned base-repository snapshots for BulkPR-Bench Python pools (Zero-Docker, depth=1).

Reads pinned commits from `data/external/BulkPR-Bench-Release/data/repos.json` and
shallow-fetches them into `data/external/snapshots/<repo_id>` so Layer 1.5 (base-repo
AST call graph) and Layer 2 (sandboxed differential probes) work natively on macOS and
Google Colab Linux without Docker.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent
REPOS_JSON = PAPER_DIR / "data" / "external" / "BulkPR-Bench-Release" / "data" / "repos.json"
SNAP_ROOT = PAPER_DIR / "data" / "external" / "snapshots"

PYTHON_POOLS = (
    "attrs",
    "click",
    "langgraph",
    "networkx",
    "openai-agents-python",
    "packaging",
    "python-sdk",
    "rich",
)


def fetch_snapshots(repo_ids: list[str] | None = None, *, python_only: bool = True) -> None:
    if not REPOS_JSON.is_file():
        raise FileNotFoundError(
            f"Missing {REPOS_JSON}. Clone BulkPR-Bench-Release first:\n"
            f"  git clone --depth 1 https://github.com/Eureka246/BulkPR-Bench-Release.git "
            f"{REPOS_JSON.parent.parent}"
        )

    repos = json.loads(REPOS_JSON.read_text(encoding="utf-8"))["repos"]
    target_set = set(repo_ids) if repo_ids else (set(PYTHON_POOLS) if python_only else {r["repo_id"] for r in repos})
    SNAP_ROOT.mkdir(parents=True, exist_ok=True)

    for entry in repos:
        rid = entry["repo_id"]
        if rid not in target_set:
            continue
        dst = SNAP_ROOT / rid
        if (dst / ".git").exists():
            print(f"[SKIP] {rid} already exists at {dst}")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[FETCH] {rid} @ {entry['base_commit'][:12]} ({entry['upstream_url']})", flush=True)
        subprocess.run(["git", "init", "-q"], cwd=dst, check=True)
        subprocess.run(["git", "remote", "add", "origin", entry["upstream_url"]], cwd=dst, check=True)
        subprocess.run(["git", "fetch", "--depth", "1", "origin", entry["base_commit"]], cwd=dst, check=True)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dst, check=True)
        print(f"[OK]    {rid} ready", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Shallow-fetch BulkPR-Bench pinned base snapshots")
    parser.add_argument("--repos", nargs="*", default=None, help="Specific repo IDs to fetch")
    parser.add_argument("--all-languages", action="store_true", help="Fetch Go and TypeScript repos as well")
    args = parser.parse_args()
    fetch_snapshots(repo_ids=args.repos, python_only=not args.all_languages)


if __name__ == "__main__":
    main()
