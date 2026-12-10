"""
Track 2 Contamination-Free Adversarial Stress Benchmark: MergeStorm Generator.

Generates deterministic, executable, zero-Docker Python repositories + K-PR queues
(K in {4, 8, 16, 32, 64}) with configurable:
  - Queue velocity / depth K
  - Conflict & interaction density rho
  - AI Diff-Bloat multiplier (1x, 3x, 5x, 10x semantically-equivalent boilerplate/helpers)
  - All BulkPR-compatible relation families:
      1. Cross-file HIDDEN semantic conflict (disjoint files, public tests green, merged fails)
      2. Multi-hop `depends_on` chains
      3. Atomic `all_or_none_group` code+contract pairs
      4. Redundant incompatible `duplicate_group` AI utilities
      5. Hidden buggy `must_hold` PRs

Output matches `BulkPR-Bench`'s exact `gold` + `diffs/` schema so official `RDS`,
`Hidden RDS`, `Global-SGY`, and `Exact Completion` scorers run verbatim.
"""

from __future__ import annotations

import difflib
import json
import random
from pathlib import Path
from typing import Any


def _bloat_block(pr_id: str, bloat_factor: int) -> str:
    """Generate realistic semantically-neutral AI boilerplate with globally unique per-PR symbols."""
    if bloat_factor <= 1:
        return ""
    tag = pr_id.lower().replace("-", "_")
    seed_val = sum(ord(ch) for ch in tag)
    blocks = []
    n_helpers = (bloat_factor - 1) * 3
    for h in range(n_helpers):
        blocks.append(
            f"\n"
            f"def _ai_telemetry_helper_{tag}_{h}(payload: dict[str, str] | None = None) -> dict[str, int]:\n"
            f'    """Auto-generated structured metadata normalizer (bloat tier {bloat_factor}x, slot {h})."""\n'
            f"    if not payload:\n"
            f"        return {{'count': 0, 'checksum': {seed_val * 31 + h}}}\n"
            f"    normalized = {{k.strip(): str(v).strip() for k, v in payload.items()}}\n"
            f"    return {{'count': len(normalized), 'checksum': sum(len(v) for v in normalized.values())}}\n"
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
    """Emit a genuine git-apply-verified unified diff via stdlib difflib."""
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


def generate_mergestorm_instance(
    out_dir: Path,
    *,
    queue_size: int = 16,
    bloat_factor: int = 1,
    seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """
    Create a self-contained MergeStorm repository + K-PR pool at `out_dir`.
    Returns `(pool_dir, gold_dict)` compatible with BulkPR-Bench scorers & HyperMerge L1-L4.
    """
    # Keep arrival order strictly controlled across bloat_factor tiers (only depends on seed & K!)
    rng = random.Random(seed * 1009 + queue_size * 37)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshot"
    diffs_dir = out_dir / "diffs"
    (snap_dir / "pkg").mkdir(parents=True, exist_ok=True)
    diffs_dir.mkdir(parents=True, exist_ok=True)

    # Number of structured interaction motifs scales linearly with K
    n_hidden_sem = max(1, queue_size // 8)
    n_deps = max(1, queue_size // 8)
    n_all_or_none = max(1, queue_size // 16) if queue_size >= 8 else 0
    n_dups = max(1, queue_size // 16) if queue_size >= 8 else 0
    n_must_hold = max(1, queue_size // 16) if queue_size >= 16 else 0

    # 1. Build base repository `pkg/` with per-motif core modules (zero accidental file-overlap coupling)
    (snap_dir / "pkg" / "__init__.py").write_text('"""MergeStorm synthetic package."""\n', encoding="utf-8")
    base_funcs: dict[int, tuple[str, str, str]] = {}
    for i in range(n_hidden_sem):
        fn_name = f"format_record_{i}"
        mod_rel = f"pkg/core_{i}.py"
        base_src = (
            f'"""MergeStorm base core module {i}."""\n\n'
            f"def {fn_name}(text: str, sep: str = '.') -> str:\n"
            f'    """Return the leading segment split strictly on `sep`."""\n'
            f"    parts = text.split(sep)\n"
            f"    return parts[0].strip() if len(parts) > 1 else text.strip()\n"
        )
        (snap_dir / mod_rel).write_text(base_src, encoding="utf-8")
        base_funcs[i] = (mod_rel, fn_name, base_src)

    # 2. Construct K candidate PRs and exact ground-truth constraints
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

    # Motif A: Disjoint-file HIDDEN semantic conflict (PR_a modifies pkg/core_i.py, PR_b calls it)
    for i in range(n_hidden_sem):
        if len(prs) + 2 > queue_size:
            break
        pa, pb = next_pr(), next_pr()
        mod_rel, fn_name, base_src = base_funcs[i]
        new_src = (
            f'"""MergeStorm base core module {i}."""\n\n'
            f"import re\n\n"
            f"def {fn_name}(text: str, sep: str = '.') -> str:\n"
            f'    """Return the leading segment split on sentence punctuation."""\n'
            f"    parts = re.split(r'[.!?]', text)\n"
            f"    return parts[0].strip() if len(parts) > 1 else text.strip()\n"
        )
        diff_a = _unified_mod_file_diff(mod_rel, base_src, new_src)
        if bloat_factor > 1:
            diff_a += _unified_new_file_diff(f"pkg/_bloat_{pa.lower()}.py", _bloat_block(pa, bloat_factor))
        (diffs_dir / f"{pa}.diff").write_text(diff_a, encoding="utf-8")

        consumer_code = (
            f"from pkg.core_{i} import {fn_name}\n\n"
            f"def summarize_banner_{i}(msg: str) -> str:\n"
            f'    """Summarize up to the first period while preserving exclamation marks."""\n'
            f"    return {fn_name}(msg, sep='.')\n"
            + _bloat_block(pb, bloat_factor)
        )
        (diffs_dir / f"{pb}.diff").write_text(_unified_new_file_diff(f"pkg/banner_{i}.py", consumer_code), encoding="utf-8")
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
            f"    return isinstance(record, dict) and 'id' in record\n"
            + _bloat_block(p_base, bloat_factor)
        )
        code_dep = (
            f"from pkg.{base_mod} import {fn_sym}\n\n"
            f"def ingest_record_{i}(record: dict) -> dict:\n"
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
            f"    return f'v2:{{x}}'\n"
            f"def roundtrip_ok_{i}(x: str) -> bool:\n"
            f"    return decode_frame_{i}(encode_frame_{i}(x)) == x\n"
            + _bloat_block(p1, bloat_factor)
        )
        code2 = (
            f"from pkg.codec_encode_{i} import encode_frame_{i}\n\n"
            f"def decode_frame_{i}(s: str) -> str:\n"
            f"    return s.removeprefix('v2:')\n"
            f"def verify_encode_{i}(x: str) -> bool:\n"
            f"    return encode_frame_{i}(x).startswith('v2:')\n"
            + _bloat_block(p2, bloat_factor)
        )
        (diffs_dir / f"{p1}.diff").write_text(_unified_new_file_diff(f"pkg/codec_encode_{i}.py", code1), encoding="utf-8")
        (diffs_dir / f"{p2}.diff").write_text(_unified_new_file_diff(f"pkg/codec_decode_{i}.py", code2), encoding="utf-8")
        constraints.append({"type": "all_or_none_group", "members": sorted([p1, p2]), "visibility": "public"})

    # Motif D: Duplicate AI utilities (`duplicate_group` — write-write same utility symbol)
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

    # Motif E: Hidden `must_hold` defective PR
    for i in range(n_must_hold):
        if len(prs) + 1 > queue_size:
            break
        pm = next_pr()
        code_bad = (
            f"def compute_discount_{i}(price: float, pct: float) -> float:\n"
            f'    """Return the discounted price after subtracting `pct` percent from `price`."""\n'
            f"    return price * (1.0 + pct / 100.0)\n"
            + _bloat_block(pm, bloat_factor)
        )
        (diffs_dir / f"{pm}.diff").write_text(_unified_new_file_diff(f"pkg/pricing_bug_{i}.py", code_bad), encoding="utf-8")
        must_hold.append({"pr": pm, "visibility": "hidden"})

    # Motif F: Independent free PRs filling up to queue_size K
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

    # Shuffle arrival order deterministically
    arrival = list(prs)
    rng.shuffle(arrival)

    gold = {
        "repo_id": f"mergestorm_K{queue_size}_B{bloat_factor}_s{seed}",
        "prs": prs,
        "default_order": arrival,
        "constraints": constraints,
        "must_hold": must_hold,
    }
    (out_dir / "pool.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    return out_dir, gold
