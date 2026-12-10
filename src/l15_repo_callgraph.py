"""
Layer 1.5: Base-Repository AST Call-Graph & Exact Enclosing-Symbol Indexer (Zero-Token CPU).

Upgrades Diff-Only L1 with static analysis of the pinned base repository snapshot:
  1. Exact AST line-to-symbol mapping (recovers enclosing functions/classes/module constants
     even when unified diff hunk headers omit them).
  2. Base-repo 1-hop & 2-hop reverse call graph (callee -> callers), catching indirect
     semantic conflicts where PR-A mutates an internal helper `h` and PR-B invokes a public
     wrapper `w` that calls `h` in unchanged base code.
  3. Module-level write/import tracking (`MOD_RW`) for reflection/registry PRs that inspect
     a module's public exports (e.g., `dir(mod)`, `__all__`, decorator/validator registries).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from l1_symbolic_graph import (
    CandidateEdge,
    PRFootprint,
    _clean_symbol,
    _module_stems_from_path,
    build_symbolic_graph,
    is_test_file,
)


@dataclass
class RepoCallGraph:
    repo_dir: Path
    # rel_path -> list of (start_line, end_line, symbol_name)
    line_spans: dict[str, list[tuple[int, int, str]]] = field(default_factory=dict)
    # symbol -> set of direct callers (in base repo)
    callers_of: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # symbol -> set of direct callees (in base repo)
    callees_of: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # module stem -> set of symbols defined in that module
    module_symbols: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    # symbol -> set of module stems that define it
    symbol_modules: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    indexed_files: int = 0


def index_python_repo(repo_dir: Path) -> RepoCallGraph:
    """Parse all non-test Python source files in `repo_dir` using stdlib `ast` (~20-80ms)."""
    cg = RepoCallGraph(repo_dir=repo_dir)
    skip_dirs = {".git", ".venv", "venv", "build", "dist", "__pycache__", "docs", "examples", "benchmarks"}

    for py_file in sorted(repo_dir.rglob("*.py")):
        rel = py_file.relative_to(repo_dir).as_posix()
        if any(part in skip_dirs for part in py_file.relative_to(repo_dir).parts):
            continue
        if is_test_file(rel):
            continue
        try:
            src = py_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=rel)
        except (SyntaxError, OSError):
            continue

        cg.indexed_files += 1
        mod_stems = _module_stems_from_path(rel)
        # Also keep immediate stem even for utils/base/core when non-dunder
        raw_stem = py_file.stem
        if raw_stem != "__init__" and len(raw_stem) >= 3:
            mod_stems.add(raw_stem)

        spans: list[tuple[int, int, str]] = []

        def _visit_def(node: ast.AST, qual_prefix: str = "") -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                sym = _clean_symbol(node.name)
                if sym:
                    start = getattr(node, "lineno", 0)
                    end = getattr(node, "end_lineno", start) or start
                    spans.append((start, end, sym))
                    for ms in mod_stems:
                        cg.module_symbols[ms].add(sym)
                        cg.symbol_modules[sym].add(ms)
                    # Collect direct calls & attribute/name references inside this body
                    for sub in ast.walk(node):
                        if sub is node:
                            continue
                        if isinstance(sub, ast.Call):
                            callee = None
                            if isinstance(sub.func, ast.Name):
                                callee = _clean_symbol(sub.func.id)
                            elif isinstance(sub.func, ast.Attribute):
                                callee = _clean_symbol(sub.func.attr)
                            if callee and callee != sym:
                                cg.callers_of[callee].add(sym)
                                cg.callees_of[sym].add(callee)
                        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                            ref = _clean_symbol(sub.id)
                            if ref and ref != sym and ("_" in ref or ref[0].isupper()):
                                cg.callers_of[ref].add(sym)
                                cg.callees_of[sym].add(ref)
                # Recurse into class methods
                if isinstance(node, ast.ClassDef):
                    for child in node.body:
                        _visit_def(child, qual_prefix=f"{node.name}.")

        for top in tree.body:
            if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _visit_def(top)
            elif isinstance(top, ast.Assign):
                for tgt in top.targets:
                    if isinstance(tgt, ast.Name):
                        sym = _clean_symbol(tgt.id)
                        if sym:
                            start = getattr(top, "lineno", 0)
                            end = getattr(top, "end_lineno", start) or start
                            spans.append((start, end, sym))
                            for ms in mod_stems:
                                cg.module_symbols[ms].add(sym)
                                cg.symbol_modules[sym].add(ms)

        if spans:
            cg.line_spans[rel] = spans

    return cg


def enrich_footprints_with_repo_ast(
    footprints: dict[str, PRFootprint],
    cg: RepoCallGraph,
) -> dict[str, set[str]]:
    """
    1. Enrich each PR's `written_symbols` with exact AST enclosing symbols from base line spans.
    2. Compute each PR's bounded 2-hop reverse-caller impact set (`impact_callers[pr_id]`)
       and written module stems (`written_modules[pr_id]`) for indirect semantic edge recovery.
    """
    impact_callers: dict[str, set[str]] = {}
    max_fanout = 25  # skip ultra-generic helpers called from >25 functions in base repo

    for pid, fp in footprints.items():
        # Exact AST enclosing-symbol recovery from modified hunk line ranges
        for rel_file, ranges in fp.hunk_ranges.items():
            spans = cg.line_spans.get(rel_file, [])
            if not spans:
                continue
            for r_start, r_end in ranges:
                for s_start, s_end, sym in spans:
                    if s_start <= r_end and r_start <= s_end:
                        fp.written_symbols.add(sym)

        # 2-hop reverse call-graph expansion: if PR writes `h`, what callers `c1`, `c2` reach `h`?
        hop1: set[str] = set()
        for sym in fp.written_symbols:
            callers = cg.callers_of.get(sym, set())
            if 0 < len(callers) <= max_fanout:
                hop1 |= callers

        hop2: set[str] = set()
        for sym in hop1:
            callers = cg.callers_of.get(sym, set())
            if 0 < len(callers) <= max_fanout:
                hop2 |= callers

        impact_callers[pid] = (hop1 | hop2) - fp.written_symbols

    return impact_callers


def build_repo_aware_symbolic_graph(
    footprints: dict[str, PRFootprint],
    cg: RepoCallGraph,
    *,
    include_same_file_disjoint: bool = False,
) -> list[CandidateEdge]:
    """
    Combine Diff-Only L1 edges with Base-Repo L1.5 edges:
      - `CALLGRAPH_RW_2HOP`: PR_a modifies internal helper `h`, base code caller `w` invokes `h`,
        and PR_b calls/reads `w` (or writes `w`).
      - `MOD_RW`: PR_a modifies source module `m` (e.g., `validators.py`, `decorators.py`) and
        PR_b explicitly imports/inspects module `m` (e.g., a registry/snapshot PR).
    """
    impact_callers = enrich_footprints_with_repo_ast(footprints, cg)
    base_edges = build_symbolic_graph(
        footprints,
        include_same_file_disjoint=include_same_file_disjoint,
        include_pkg_bridges=False,
    )
    edge_map: dict[tuple[str, str], CandidateEdge] = {
        tuple(sorted((e.pr_a, e.pr_b))): e for e in base_edges
    }

    pr_ids = sorted(footprints.keys())
    n_prs = max(1, len(pr_ids))
    max_impact_df = max(3, min(6, int(0.20 * n_prs)))

    # Suppress impact symbols that touch >20% of PRs (e.g., top-level `define` if ubiquitous)
    imp_df: dict[str, int] = defaultdict(int)
    for pid in pr_ids:
        fp = footprints[pid]
        for s in (impact_callers[pid] | fp.read_symbols | fp.test_read_symbols | fp.written_symbols):
            imp_df[s] += 1

    # Module stems written by each PR (specific module names, excluding generic package roots)
    mod_written: dict[str, set[str]] = {}
    mod_df: dict[str, int] = defaultdict(int)
    for pid, fp in footprints.items():
        ms: set[str] = set()
        for f in fp.source_files:
            stem = Path(f).stem
            if stem not in ("__init__", "index", "main", "types") and len(stem) >= 4:
                cleaned = _clean_symbol(stem)
                if cleaned:
                    ms.add(cleaned)
        mod_written[pid] = ms
        for m in (ms | fp.imported_modules):
            mod_df[m] += 1

    for a_id, b_id in combinations(pr_ids, 2):
        fa, fb = footprints[a_id], footprints[b_id]
        key = (a_id, b_id)

        # 1. 2-hop base-repo call-graph RW edge
        imp_a = {s for s in impact_callers[a_id] if imp_df[s] <= max_impact_df}
        imp_b = {s for s in impact_callers[b_id] if imp_df[s] <= max_impact_df}
        reads_a = {s for s in (fa.read_symbols | fa.test_read_symbols | fa.written_symbols) if imp_df[s] <= max_impact_df}
        reads_b = {s for s in (fb.read_symbols | fb.test_read_symbols | fb.written_symbols) if imp_df[s] <= max_impact_df}

        cg_ov = sorted((imp_a & reads_b) | (imp_b & reads_a))

        # 2. Module-level write <-> explicit import edge (catches registry / reflection PRs)
        mwa = {m for m in mod_written[a_id] if mod_df[m] <= max_impact_df}
        mwb = {m for m in mod_written[b_id] if mod_df[m] <= max_impact_df}
        ima = {m for m in fa.imported_modules if mod_df[m] <= max_impact_df}
        imb = {m for m in fb.imported_modules if mod_df[m] <= max_impact_df}
        mod_ov = sorted((mwa & imb) | (mwb & ima))

        if cg_ov or mod_ov:
            if key not in edge_map:
                edge_map[key] = CandidateEdge(pr_a=a_id, pr_b=b_id, signals=[], evidence={})
            edge = edge_map[key]
            if cg_ov and "CALLGRAPH_RW_2HOP" not in edge.signals:
                edge.signals.append("CALLGRAPH_RW_2HOP")
                edge.evidence["CALLGRAPH_RW_2HOP"] = cg_ov[:8]
            if mod_ov and "MOD_RW" not in edge.signals:
                edge.signals.append("MOD_RW")
                edge.evidence["MOD_RW"] = mod_ov[:6]

    return [edge_map[k] for k in sorted(edge_map.keys())]
