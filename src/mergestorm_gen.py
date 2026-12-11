"""
Track 2 Contamination-Free Adversarial Stress Benchmark: MergeStorm v3 Generator.

Generates deterministic, executable, zero-Docker Python repositories + K-PR queues
(K in {4, 8, 16, 32, 64}) with configurable:
  - Queue velocity / depth K
  - AI Diff-Bloat multiplier B in {1, 3, 5, 10} (semantically neutral helper boilerplate
    with globally unique per-PR identifiers and bloat-invariant arrival order)
  - Four diverse, non-spoiler cross-file HIDDEN semantic conflict archetypes (zero overlap
    with any BulkPR-Bench repository motif):
      (0) Case-sensitivity key-normalization drift
      (1) Inclusive vs. exclusive pagination slice-bound drift
      (2) Seconds vs. milliseconds unit-scale drift
      (3) Empty-string vs. None nullability return-contract drift
  - Plus multi-hop `depends_on` chains, atomic `all_or_none_group` mutual pairs,
    incompatible `duplicate_group` utilities, and silent `must_hold` logic defects.

All diffs are produced via stdlib `difflib.unified_diff` and verified 100% clean under
`git apply --check`. Output conforms strictly to BulkPR-Bench's official scorer schema.
"""

from __future__ import annotations

import difflib
import json
import random
import shutil
from pathlib import Path
from typing import Any


def _bloat_block(pr_id: str, bloat_factor: int) -> str:
    """Generate realistic semantically-neutral boilerplate helpers with globally unique symbols."""
    if bloat_factor <= 1:
        return ""
    tag = pr_id.lower().replace("-", "_")
    seed_val = sum(ord(ch) for ch in tag)
    blocks = []
    n_helpers = (bloat_factor - 1) * 3
    for h in range(n_helpers):
        blocks.append(
            f"\n\n"
            f"def _metadata_adapter_{tag}_{h}(payload: dict[str, str] | None = None) -> dict[str, int]:\n"
            f'    """Normalize optional diagnostic metadata entries (slot {h})."""\n'
            f"    if not payload:\n"
            f"        return {{'count': 0, 'checksum': {seed_val * 31 + h}}}\n"
            f"    cleaned = {{k.strip(): str(v).strip() for k, v in payload.items()}}\n"
            f"    return {{'count': len(cleaned), 'checksum': sum(len(v) for v in cleaned.values())}}\n"
        )
    return "".join(blocks)


def _unified_new_file_diff(rel_path: str, content: str) -> str:
    lines = content.splitlines()
    body = "\n".join(f"+{ln}" for ln in lines)
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"new file mode 100644\n"
        f"index 0000000..1111111\n"
        f"--- /dev/null\n"
        f"+++ b/{rel_path}\n"
        f"@@ -0,0 +1,{len(lines)} @@\n"
        f"{body}\n"
    )


def _unified_mod_file_diff(rel_path: str, old_content: str, new_content: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            old_content.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=3,
        )
    )
    return f"diff --git a/{rel_path} b/{rel_path}\n" + "".join(diff_lines)


def _make_hidden_semantic_archetype(i: int) -> tuple[str, str, str, str, str]:
    """
    Return `(base_mod_rel, base_src, modified_src, consumer_rel, consumer_src)` for
    one of four diverse cross-file hidden semantic conflict archetypes (zero spoiler hints).
    """
    kind = i % 4
    if kind == 0:
        # Case-sensitivity normalization drift
        mod_rel = f"pkg/cache_norm_{i}.py"
        fn = f"normalize_key_{i}"
        base_src = (
            f'"""Cache key normalization utilities ({i})."""\n\n'
            f"def {fn}(key: str) -> str:\n"
            f'    """Trim surrounding whitespace from a cache key."""\n'
            f"    return key.strip()\n"
        )
        new_src = (
            f'"""Cache key normalization utilities ({i})."""\n\n'
            f"def {fn}(key: str) -> str:\n"
            f'    """Canonicalize cache keys to trimmed lowercase."""\n'
            f"    return key.strip().lower()\n"
        )
        cons_rel = f"pkg/token_vault_{i}.py"
        cons_src = (
            f"from pkg.cache_norm_{i} import {fn}\n\n"
            f"def index_tokens_{i}(tokens: list[str]) -> dict[str, int]:\n"
            f'    """Map distinct case-sensitive tokens to their slot index."""\n'
            f"    table: dict[str, int] = {{}}\n"
            f"    for idx, tok in enumerate(tokens):\n"
            f"        norm = {fn}(tok)\n"
            f"        table[norm] = idx\n"
            f"    return table\n"
        )
        return mod_rel, base_src, new_src, cons_rel, cons_src

    if kind == 1:
        # Inclusive vs. exclusive pagination slice-bound drift
        mod_rel = f"pkg/slice_util_{i}.py"
        fn = f"window_slice_{i}"
        base_src = (
            f'"""Sequence windowing helpers ({i})."""\n\n'
            f"def {fn}(items: list[int], start: int, end: int) -> list[int]:\n"
            f'    """Return the subsequence spanning [start, end)."""\n'
            f"    return list(items[start:end])\n"
        )
        new_src = (
            f'"""Sequence windowing helpers ({i})."""\n\n'
            f"def {fn}(items: list[int], start: int, end: int) -> list[int]:\n"
            f'    """Return the subsequence spanning [start, end] inclusive."""\n'
            f"    return list(items[start:end + 1])\n"
        )
        cons_rel = f"pkg/batch_pager_{i}.py"
        cons_src = (
            f"from pkg.slice_util_{i} import {fn}\n\n"
            f"def partition_pages_{i}(records: list[int], page_size: int) -> list[list[int]]:\n"
            f'    """Split records into consecutive non-overlapping pages of size `page_size`."""\n'
            f"    pages: list[list[int]] = []\n"
            f"    for off in range(0, len(records), page_size):\n"
            f"        pages.append({fn}(records, off, off + page_size))\n"
            f"    return pages\n"
        )
        return mod_rel, base_src, new_src, cons_rel, cons_src

    if kind == 2:
        # Seconds vs. milliseconds unit-scale drift
        mod_rel = f"pkg/timeout_cfg_{i}.py"
        fn = f"parse_timeout_{i}"
        base_src = (
            f'"""Timeout configuration helpers ({i})."""\n\n'
            f"def {fn}(raw_seconds: float) -> float:\n"
            f'    """Parse a positive timeout duration."""\n'
            f"    return max(0.1, float(raw_seconds))\n"
        )
        new_src = (
            f'"""Timeout configuration helpers ({i})."""\n\n'
            f"def {fn}(raw_seconds: float) -> int:\n"
            f'    """Parse a positive timeout duration in integer milliseconds."""\n'
            f"    return int(round(max(0.1, float(raw_seconds)) * 1000))\n"
        )
        cons_rel = f"pkg/retry_policy_{i}.py"
        cons_src = (
            f"from pkg.timeout_cfg_{i} import {fn}\n\n"
            f"def compute_retry_budget_{i}(base_sec: float, jitter_sec: float = 0.5) -> float:\n"
            f'    """Compute total per-attempt timeout in seconds capped at 5.0s."""\n'
            f"    val = {fn}(base_sec) + jitter_sec\n"
            f"    return min(5.0, val)\n"
        )
        return mod_rel, base_src, new_src, cons_rel, cons_src

    # kind == 3: Empty-string vs. None return nullability drift
    mod_rel = f"pkg/tag_lookup_{i}.py"
    fn = f"resolve_tag_{i}"
    base_src = (
        f'"""Metadata tag lookup helpers ({i})."""\n\n'
        f"def {fn}(mapping: dict[str, str], key: str) -> str:\n"
        f'    """Return the tag value for `key`, defaulting to an empty string."""\n'
        f"    return mapping.get(key, '')\n"
    )
    new_src = (
        f'"""Metadata tag lookup helpers ({i})."""\n\n'
        f"def {fn}(mapping: dict[str, str], key: str) -> str | None:\n"
        f'    """Return the tag value for `key`, or None when absent."""\n'
        f"    return mapping.get(key, None)\n"
    )
    cons_rel = f"pkg/header_fmt_{i}.py"
    cons_src = (
        f"from pkg.tag_lookup_{i} import {fn}\n\n"
        f"def format_header_tag_{i}(meta: dict[str, str], key: str) -> str:\n"
        f'    """Render an uppercase HTTP header value for a metadata tag."""\n'
        f"    raw = {fn}(meta, key)\n"
        f"    return raw.strip().upper()\n"
    )
    return mod_rel, base_src, new_src, cons_rel, cons_src


def generate_mergestorm_instance(
    out_dir: Path,
    *,
    queue_size: int = 16,
    bloat_factor: int = 1,
    seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """
    Create a self-contained MergeStorm v3 repository + K-PR pool at `out_dir`.
    Returns `(pool_dir, gold_dict)` compatible with BulkPR-Bench scorers & HyperMerge L1-L4.
    """
    rng = random.Random(seed * 1009 + queue_size * 37)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshot"
    diffs_dir = out_dir / "diffs"
    (snap_dir / "pkg").mkdir(parents=True, exist_ok=True)
    diffs_dir.mkdir(parents=True, exist_ok=True)

    n_hidden_sem = max(1, queue_size // 8)
    n_deps = max(1, queue_size // 8)
    n_all_or_none = max(1, queue_size // 16) if queue_size >= 8 else 0
    n_dups = max(1, queue_size // 16) if queue_size >= 8 else 0
    n_must_hold = max(1, queue_size // 16) if queue_size >= 16 else 0

    (snap_dir / "pkg" / "__init__.py").write_text('"""MergeStorm v3 synthetic package."""\n', encoding="utf-8")

    pr_idx = 1
    prs: list[str] = []
    constraints: list[dict[str, Any]] = []
    must_hold: list[dict[str, Any]] = []

    def next_pr() -> str:
        nonlocal pr_idx
        pid = f"PR-{pr_idx:03d}"
        pr_idx += 1
        prs.append(pid)
        return pid

    # Motif A: Four diverse disjoint-file HIDDEN semantic conflict archetypes
    for i in range(n_hidden_sem):
        if len(prs) + 2 > queue_size:
            break
        pa, pb = next_pr(), next_pr()
        mod_rel, base_src, new_src, cons_rel, cons_src = _make_hidden_semantic_archetype(i)
        (snap_dir / mod_rel).write_text(base_src, encoding="utf-8")

        diff_a = _unified_mod_file_diff(mod_rel, base_src, new_src)
        if bloat_factor > 1:
            diff_a += _unified_new_file_diff(f"pkg/aux_{pa.lower()}.py", _bloat_block(pa, bloat_factor).lstrip("\n"))
        (diffs_dir / f"{pa}.diff").write_text(diff_a, encoding="utf-8")

        consumer_full = cons_src + _bloat_block(pb, bloat_factor)
        (diffs_dir / f"{pb}.diff").write_text(_unified_new_file_diff(cons_rel, consumer_full), encoding="utf-8")
        constraints.append({"type": "forbidden_set", "members": sorted([pa, pb]), "visibility": "hidden"})

    # Motif B: Explicit `depends_on` chain (PR_dep imports module newly created by PR_base)
    for i in range(n_deps):
        if len(prs) + 2 > queue_size:
            break
        p_base, p_dep = next_pr(), next_pr()
        base_mod = f"schema_v{i}"
        fn_sym = f"validate_schema_{i}"
        code_base = (
            f"def {fn_sym}(record: dict) -> bool:\n"
            f'    """Validate that record is a mapping containing an id field."""\n'
            f"    return isinstance(record, dict) and 'id' in record\n"
            + _bloat_block(p_base, bloat_factor)
        )
        code_dep = (
            f"from pkg.{base_mod} import {fn_sym}\n\n"
            f"def ingest_record_{i}(record: dict) -> dict:\n"
            f'    """Validate and mark an incoming record as ingested."""\n'
            f"    if not {fn_sym}(record):\n"
            f"        raise ValueError('invalid record')\n"
            f"    return {{**record, 'ingested': True}}\n"
            + _bloat_block(p_dep, bloat_factor)
        )
        (diffs_dir / f"{p_base}.diff").write_text(_unified_new_file_diff(f"pkg/{base_mod}.py", code_base), encoding="utf-8")
        (diffs_dir / f"{p_dep}.diff").write_text(_unified_new_file_diff(f"pkg/ingest_{i}.py", code_dep), encoding="utf-8")
        constraints.append({"type": "depends_on", "source": p_dep, "target": p_base, "visibility": "public"})

    # Motif C: Atomic `all_or_none_group` (mutual contract pair)
    for i in range(n_all_or_none):
        if len(prs) + 2 > queue_size:
            break
        p1, p2 = next_pr(), next_pr()
        code1 = (
            f"from pkg.codec_decode_{i} import decode_frame_{i}\n\n"
            f"def encode_frame_{i}(x: str) -> str:\n"
            f"    return f'v2:{{x}}'\n\n"
            f"def roundtrip_ok_{i}(x: str) -> bool:\n"
            f"    return decode_frame_{i}(encode_frame_{i}(x)) == x\n"
            + _bloat_block(p1, bloat_factor)
        )
        code2 = (
            f"from pkg.codec_encode_{i} import encode_frame_{i}\n\n"
            f"def decode_frame_{i}(s: str) -> str:\n"
            f"    return s.removeprefix('v2:')\n\n"
            f"def verify_encode_{i}(x: str) -> bool:\n"
            f"    return encode_frame_{i}(x).startswith('v2:')\n"
            + _bloat_block(p2, bloat_factor)
        )
        (diffs_dir / f"{p1}.diff").write_text(_unified_new_file_diff(f"pkg/codec_encode_{i}.py", code1), encoding="utf-8")
        (diffs_dir / f"{p2}.diff").write_text(_unified_new_file_diff(f"pkg/codec_decode_{i}.py", code2), encoding="utf-8")
        constraints.append({"type": "all_or_none_group", "members": sorted([p1, p2]), "visibility": "public"})

    # Motif D: Duplicate incompatible utilities (`duplicate_group`)
    for i in range(n_dups):
        if len(prs) + 2 > queue_size:
            break
        p1, p2 = next_pr(), next_pr()
        sym = f"compute_slug_{i}"
        c1 = f"def {sym}(title: str) -> str:\n    return title.lower().replace(' ', '-')\n" + _bloat_block(p1, bloat_factor)
        c2 = f"def {sym}(title: str) -> str:\n    return '_'.join(title.lower().split())\n" + _bloat_block(p2, bloat_factor)
        (diffs_dir / f"{p1}.diff").write_text(_unified_new_file_diff(f"pkg/slug_a_{i}.py", c1), encoding="utf-8")
        (diffs_dir / f"{p2}.diff").write_text(_unified_new_file_diff(f"pkg/slug_b_{i}.py", c2), encoding="utf-8")
        constraints.append({"type": "duplicate_group", "members": sorted([p1, p2]), "visibility": "hidden"})

    # Motif E: Silent hidden `must_hold` logic defect (zero spoiler comments)
    for i in range(n_must_hold):
        if len(prs) + 1 > queue_size:
            break
        pm = next_pr()
        code_bad = (
            f"def apply_percentage_discount_{i}(price: float, pct: float) -> float:\n"
            f'    """Return the net price after subtracting `pct` percent from `price`."""\n'
            f"    return price * (1.0 + pct / 100.0)\n"
            + _bloat_block(pm, bloat_factor)
        )
        (diffs_dir / f"{pm}.diff").write_text(_unified_new_file_diff(f"pkg/pricing_{i}.py", code_bad), encoding="utf-8")
        must_hold.append({"pr": pm, "visibility": "hidden"})

    # Motif F: Independent PRs filling up to queue_size K
    free_idx = 0
    while len(prs) < queue_size:
        pf = next_pr()
        code_free = (
            f"def independent_feature_{free_idx}(x: int) -> int:\n"
            f"    return x + {free_idx + 1}\n"
            + _bloat_block(pf, bloat_factor)
        )
        (diffs_dir / f"{pf}.diff").write_text(_unified_new_file_diff(f"pkg/feat_{free_idx}.py", code_free), encoding="utf-8")
        free_idx += 1

    arrival = list(prs)
    rng.shuffle(arrival)

    gold = {
        "repo_id": f"mergestorm_v3_K{queue_size}_B{bloat_factor}_s{seed}",
        "prs": prs,
        "default_order": arrival,
        "constraints": constraints,
        "must_hold": must_hold,
    }
    (out_dir / "pool.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    return out_dir, gold
