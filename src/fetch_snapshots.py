"""
Fetch pinned base-repository snapshots for BulkPR-Bench pools (Zero-Docker, depth=1).

Reads pinned commits from `data/external/BulkPR-Bench-Release/data/repos.json` and
shallow-fetches them into `data/external/snapshots/<repo_id>` across Python, Go, and
TypeScript repositories so Layer 1.5 (unified 3-language AST/Tree-sitter call graph)
and Layer 2 (sandboxed Python differential probes) work natively on macOS and
Google Colab Linux without Docker.
"""

from __future__ import annotations

import argparse
import json
import shutil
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

GO_POOLS = (
    "adk-go",
    "chi",
    "eino",
    "gin",
    "sqlc",
)

TS_POOLS = (
    "openclaw",
    "opencode",
    "vercel-ai",
    "yaml",
    "zod",
)

POOLS_BY_LANG = {
    "python": PYTHON_POOLS,
    "go": GO_POOLS,
    "typescript": TS_POOLS,
    "ts": TS_POOLS,
}


def _is_valid_snapshot(dst: Path, expected_commit: str) -> bool:
    if not (dst / ".git").exists():
        return False
    res = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=dst,
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and res.stdout.strip().startswith(expected_commit[:12])


def fetch_snapshots(
    repo_ids: list[str] | None = None,
    *,
    python_only: bool = False,
    languages: list[str] | None = None,
) -> dict[str, list[str]]:
    if not REPOS_JSON.is_file():
        raise FileNotFoundError(
            f"Missing {REPOS_JSON}. Clone BulkPR-Bench-Release first:\n"
            f"  git clone --depth 1 https://github.com/Eureka246/BulkPR-Bench-Release.git "
            f"{REPOS_JSON.parent.parent}"
        )

    repos = json.loads(REPOS_JSON.read_text(encoding="utf-8"))["repos"]
    if repo_ids:
        target_set = set(repo_ids)
    elif python_only:
        target_set = set(PYTHON_POOLS)
    elif languages:
        target_set = set()
        for lang in languages:
            key = lang.lower().strip()
            if key not in POOLS_BY_LANG:
                raise ValueError(f"Unknown language filter: {lang!r}")
            target_set.update(POOLS_BY_LANG[key])
    else:
        target_set = {r["repo_id"] for r in repos}

    SNAP_ROOT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, list[str]] = {"fetched": [], "skipped": [], "failed": []}

    for entry in repos:
        rid = entry["repo_id"]
        if rid not in target_set:
            continue
        dst = SNAP_ROOT / rid
        base_commit = entry["base_commit"]
        if _is_valid_snapshot(dst, base_commit):
            print(f"[SKIP]  {rid} already ready @ {base_commit[:12]}", flush=True)
            summary["skipped"].append(rid)
            continue

        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[FETCH] {rid} @ {base_commit[:12]} ({entry['upstream_url']})", flush=True)
        try:
            subprocess.run(["git", "init", "-q"], cwd=dst, check=True)
            subprocess.run(["git", "remote", "add", "origin", entry["upstream_url"]], cwd=dst, check=True)
            subprocess.run(
                ["git", "fetch", "--depth", "1", "origin", base_commit],
                cwd=dst,
                check=True,
                capture_output=True,
                text=True,
                timeout=300,
            )
            subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dst, check=True)
            print(f"[OK]    {rid} ready", flush=True)
            summary["fetched"].append(rid)
        except Exception as exc:  # noqa: BLE001
            err_msg = getattr(exc, "stderr", None) or repr(exc)
            print(f"[FAIL]  {rid}: {str(err_msg).strip()[:300]}", flush=True)
            shutil.rmtree(dst, ignore_errors=True)
            summary["failed"].append(f"{rid}: {str(err_msg).strip()[:200]}")

    print(
        f"[SUMMARY] fetched={len(summary['fetched'])} skipped={len(summary['skipped'])} "
        f"failed={len(summary['failed'])}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Shallow-fetch BulkPR-Bench pinned base snapshots")
    parser.add_argument("--repos", nargs="*", default=None, help="Specific repo IDs to fetch")
    parser.add_argument(
        "--languages",
        nargs="*",
        default=None,
        choices=["python", "go", "typescript", "ts"],
        help="Optional language subset (default: all 3 languages / all 18 repos)",
    )
    parser.add_argument("--python-only", action="store_true", help="Fetch only the 8 Python repos")
    parser.add_argument(
        "--all-languages",
        action="store_true",
        help="Fetch Python, Go, and TypeScript repos (default behavior)",
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any snapshot fails to fetch")
    args = parser.parse_args()
    summary = fetch_snapshots(
        repo_ids=args.repos,
        python_only=args.python_only and not args.all_languages,
        languages=args.languages,
    )
    if args.strict and summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
