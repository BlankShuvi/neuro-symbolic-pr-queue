"""
Phase-0 Zero-Cost Scientific Falsification Suite for Paper 03 (HyperMerge).

Runs 100% deterministically on local CPU (0 GPU, 0 API tokens, 0 Docker) across ALL 18
BulkPR-Bench v1.0.1 repositories (581 PRs, 222 gold relation atoms) to falsify or validate
core architectural hypotheses BEFORE writing any GPU/LLM code:

  Exp 0A: L1 Symbolic Graph Pruning Rate vs. Gold Relation Recall (Public, Hidden,
          Disjoint-File Hidden Semantic, per-language Python/Go/TS, and per-relation-family),
          head-to-head against file-overlap and hunk-overlap baselines, plus blind-spot dump.
  Exp 0B: L3 Exact HiGHS MILP Hypergraph Solver soundness (vs official BulkPR-Bench oracle &
          official RDS / Global-SGY / Exact Completion scorer) + synthetic scaling up to K=256.
  Exp 0C: Zero-LLM Public-Only Baseline (L1-Deps + L3-MILP + L4-CDCL) scored via official
          BulkPR-Bench rolling buffered protocol (K=32, B=4, T=16), quantifying the exact
          Public-Only ceiling vs. Hidden-Semantic Gap that L2 must bridge.

All outputs are persisted to `data/phase0_results.json` as the single source of truth.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx

# Add paper src and BulkPR-Bench release package to sys.path
PAPER_DIR = Path(__file__).resolve().parent.parent
BULKPR_ROOT = PAPER_DIR / "data" / "external" / "BulkPR-Bench-Release"
sys.path.insert(0, str(PAPER_DIR / "src"))
sys.path.insert(0, str(BULKPR_ROOT))
sys.path.insert(0, str(BULKPR_ROOT / "bulkpr"))

from l1_symbolic_graph import build_symbolic_graph, extract_pool_footprints  # noqa: E402
from l15_repo_callgraph import (  # noqa: E402
    build_repo_aware_symbolic_graph,
    index_python_repo,
    index_repo,
)
from l3_hypergraph_solver import CDCLClauseLearner, solve_hypergraph_milp  # noqa: E402

SNAPSHOTS_ROOT = PAPER_DIR / "data" / "external" / "snapshots"

import bulkpr.wbsr as wbsr  # noqa: E402
import bulkpr.rolling as rolling  # noqa: E402
from bulkpr.paper import rds as official_rds  # noqa: E402
from bulkpr.paper.baselines import pool_gold  # noqa: E402
from bulkpr.public.reference import load_public_pools  # noqa: E402


REPO_LANG = {
    "attrs": "Python", "click": "Python", "langgraph": "Python", "networkx": "Python",
    "openai-agents-python": "Python", "packaging": "Python", "python-sdk": "Python", "rich": "Python",
    "adk-go": "Go", "chi": "Go", "eino": "Go", "gin": "Go", "sqlc": "Go",
    "openclaw": "TypeScript", "opencode": "TypeScript", "vercel-ai": "TypeScript",
    "yaml": "TypeScript", "zod": "TypeScript",
}


def load_all_pools() -> list[tuple[str, Path, dict[str, Any]]]:
    pools_dir = BULKPR_ROOT / "data" / "pools"
    raw_pools = load_public_pools(pools_dir)
    pools = []
    for repo_id, raw in sorted(raw_pools.items()):
        gold = pool_gold(raw)
        gold["default_order"] = list(raw.get("default_order") or gold["prs"])
        pools.append((repo_id, pools_dir / repo_id, gold))
    return pools


def extract_gold_pairs(gold: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all multi-PR gold relation atoms projected to their member pairs."""
    pairs: list[dict[str, Any]] = []
    for c in gold.get("constraints", []):
        ctype = c.get("type")
        vis = c.get("visibility", "public")
        if ctype in ("forbidden_set", "high_order_conflict", "duplicate_group", "all_or_none_group", "require_set"):
            members = sorted(c["members"])
            for a, b in combinations(members, 2):
                pairs.append({"pair": (a, b), "type": ctype, "visibility": vis, "arity": len(members)})
        elif ctype == "depends_on":
            a, b = sorted((c["source"], c["target"]))
            pairs.append({
                "pair": (a, b),
                "type": "depends_on",
                "visibility": vis,
                "arity": 2,
                "directed": (c["source"], c["target"]),
            })
        elif ctype == "supersedes":
            a, b = sorted((c["new"], c["old"]))
            pairs.append({
                "pair": (a, b),
                "type": "supersedes",
                "visibility": vis,
                "arity": 2,
                "directed": (c["new"], c["old"]),
            })
    return pairs


def _connected_component_stats(prs: list[str], edge_pairs: set[tuple[str, str]]) -> dict[str, Any]:
    g = nx.Graph()
    g.add_nodes_from(prs)
    g.add_edges_from(edge_pairs)
    comps = [sorted(c) for c in nx.connected_components(g)]
    nontrivial = [c for c in comps if len(c) >= 2]
    max_comp = max((len(c) for c in comps), default=0)
    # Cluster-level connectivity: can two gold PRs reach each other within the same sparse cluster?
    comp_id = {p: idx for idx, c in enumerate(comps) for p in c}
    return {
        "n_edges": len(edge_pairs),
        "n_nontrivial_clusters": len(nontrivial),
        "max_cluster_size": max_comp,
        "mean_nontrivial_cluster_size": round(
            sum(len(c) for c in nontrivial) / len(nontrivial), 2
        ) if nontrivial else 0.0,
        "comp_id": comp_id,
    }


def run_exp_0a_l1_pruning(pools: list[tuple[str, Path, dict[str, Any]]]) -> dict[str, Any]:
    """Exp 0A: Measure L1 & L1.5 pruning rate vs. gold relation recall across all 18 repos."""
    modes = {
        "text_hunk_only": "text_hunk_only",
        "file_overlap_only": "file_overlap_only",
        "l1_symbolic_core": "l1_symbolic_core",
        "l15_python_only": "l15_python_only",
        "l15_unified_3lang": "l15_unified_3lang",
        "l1_symbolic_pkg_bridges": "l1_symbolic_pkg_bridges",
        "l1_symbolic_plus_file": "l1_symbolic_plus_file",
    }

    # Pre-index snapshots once per repo so timing reflects per-mode graph construction
    # while also recording exact snapshot indexing latency by language.
    py_cgs: dict[str, Any] = {}
    uni_cgs: dict[str, Any] = {}
    index_ms_by_lang: dict[str, float] = defaultdict(float)
    indexed_files_by_lang: dict[str, int] = defaultdict(int)
    for repo, _, _ in pools:
        snap = SNAPSHOTS_ROOT / repo
        if not snap.is_dir():
            continue
        lang = REPO_LANG.get(repo, "Unknown")
        if lang == "Python":
            py_cgs[repo] = index_python_repo(snap)
        t_idx = time.perf_counter()
        cg = index_repo(snap)
        index_ms_by_lang[lang] += (time.perf_counter() - t_idx) * 1000.0
        indexed_files_by_lang[lang] += cg.indexed_files
        uni_cgs[repo] = cg

    summary_by_mode: dict[str, Any] = {}
    blind_spots: list[dict[str, Any]] = []
    l15_blind_spots: list[dict[str, Any]] = []
    dep_stats = {"gold_deps": 0, "l1_exact_dir_hit": 0, "l1_undirected_hit": 0, "l1_dep_preds": 0}
    disjoint_file_gold_total = 0
    disjoint_file_hidden_total = 0

    for mode_name in modes:
        total_possible_pairs = 0
        total_kept_pairs = 0
        gold_total = 0
        gold_direct_hit = 0
        gold_cluster_hit = 0
        hidden_total = 0
        hidden_direct_hit = 0
        hidden_cluster_hit = 0
        disjoint_hit_direct = 0
        disjoint_hit_cluster = 0
        disjoint_hidden_hit_direct = 0
        disjoint_hidden_hit_cluster = 0
        by_lang = defaultdict(lambda: {
            "gold": 0, "direct": 0, "cluster": 0,
            "hidden_gold": 0, "hidden_direct": 0, "hidden_cluster": 0,
            "pairs_total": 0, "pairs_kept": 0, "max_cluster": 0,
        })
        by_type = defaultdict(lambda: {"gold": 0, "direct": 0, "cluster": 0})
        max_clusters: list[int] = []
        runtime_ms_total = 0.0

        for repo, pdir, gold in pools:
            lang = REPO_LANG.get(repo, "Unknown")
            prs = sorted(gold["prs"])
            n = len(prs)
            possible = n * (n - 1) // 2
            total_possible_pairs += possible
            by_lang[lang]["pairs_total"] += possible

            t0 = time.perf_counter()
            fps = extract_pool_footprints(pdir)
            if mode_name == "text_hunk_only":
                raw_edges = build_symbolic_graph(
                    fps, include_same_file_disjoint=False, include_string_literals=False, include_test_symbol_bridge=False
                )
                edge_pairs = {tuple(sorted((e.pr_a, e.pr_b))) for e in raw_edges if "TEXT_OVERLAP" in e.signals}
                all_edges = raw_edges
            elif mode_name == "file_overlap_only":
                edge_pairs = set()
                for a, b in combinations(prs, 2):
                    if fps[a].source_files & fps[b].source_files:
                        edge_pairs.add((a, b))
                all_edges = []
            elif mode_name == "l1_symbolic_core":
                all_edges = build_symbolic_graph(
                    fps,
                    include_same_file_disjoint=False,
                    include_string_literals=True,
                    include_test_symbol_bridge=True,
                    include_pkg_bridges=False,
                )
                edge_pairs = {tuple(sorted((e.pr_a, e.pr_b))) for e in all_edges}
            elif mode_name == "l15_python_only":
                if repo in py_cgs:
                    all_edges = build_repo_aware_symbolic_graph(fps, py_cgs[repo], include_same_file_disjoint=False)
                else:
                    all_edges = build_symbolic_graph(
                        fps,
                        include_same_file_disjoint=False,
                        include_string_literals=True,
                        include_test_symbol_bridge=True,
                        include_pkg_bridges=False,
                    )
                edge_pairs = {tuple(sorted((e.pr_a, e.pr_b))) for e in all_edges}
            elif mode_name == "l15_unified_3lang":
                if repo in uni_cgs:
                    all_edges = build_repo_aware_symbolic_graph(fps, uni_cgs[repo], include_same_file_disjoint=False)
                else:
                    all_edges = build_symbolic_graph(
                        fps,
                        include_same_file_disjoint=False,
                        include_string_literals=True,
                        include_test_symbol_bridge=True,
                        include_pkg_bridges=False,
                    )
                edge_pairs = {tuple(sorted((e.pr_a, e.pr_b))) for e in all_edges}
            elif mode_name == "l1_symbolic_pkg_bridges":
                all_edges = build_symbolic_graph(
                    fps,
                    include_same_file_disjoint=False,
                    include_string_literals=True,
                    include_test_symbol_bridge=True,
                    include_pkg_bridges=True,
                )
                edge_pairs = {tuple(sorted((e.pr_a, e.pr_b))) for e in all_edges}
            else:
                all_edges = build_symbolic_graph(
                    fps,
                    include_same_file_disjoint=True,
                    include_string_literals=True,
                    include_test_symbol_bridge=True,
                    include_pkg_bridges=True,
                )
                edge_pairs = {tuple(sorted((e.pr_a, e.pr_b))) for e in all_edges}
            runtime_ms_total += (time.perf_counter() - t0) * 1000.0

            total_kept_pairs += len(edge_pairs)
            by_lang[lang]["pairs_kept"] += len(edge_pairs)
            cstats = _connected_component_stats(prs, edge_pairs)
            max_clusters.append(cstats["max_cluster_size"])
            by_lang[lang]["max_cluster"] = max(by_lang[lang]["max_cluster"], cstats["max_cluster_size"])
            comp_id = cstats["comp_id"]

            gold_pairs = extract_gold_pairs(gold)
            if mode_name == "l1_symbolic_core":
                pred_deps = {e.directed_dep for e in all_edges if e.directed_dep is not None}
                dep_stats["l1_dep_preds"] += len(pred_deps)
                for gp in gold_pairs:
                    if gp["type"] == "depends_on":
                        dep_stats["gold_deps"] += 1
                        if gp["directed"] in pred_deps:
                            dep_stats["l1_exact_dir_hit"] += 1
                        if gp["pair"] in edge_pairs:
                            dep_stats["l1_undirected_hit"] += 1

            for gp in gold_pairs:
                a, b = gp["pair"]
                is_hidden = gp["visibility"] == "hidden"
                is_disjoint_file = not bool(fps[a].source_files & fps[b].source_files)
                in_direct = (a, b) in edge_pairs
                in_cluster = comp_id[a] == comp_id[b]

                gold_total += 1
                by_lang[lang]["gold"] += 1
                by_type[gp["type"]]["gold"] += 1

                if in_direct:
                    gold_direct_hit += 1
                    by_lang[lang]["direct"] += 1
                    by_type[gp["type"]]["direct"] += 1
                if in_cluster:
                    gold_cluster_hit += 1
                    by_lang[lang]["cluster"] += 1
                    by_type[gp["type"]]["cluster"] += 1

                if is_hidden:
                    hidden_total += 1
                    by_lang[lang]["hidden_gold"] += 1
                    if in_direct:
                        hidden_direct_hit += 1
                        by_lang[lang]["hidden_direct"] += 1
                    if in_cluster:
                        hidden_cluster_hit += 1
                        by_lang[lang]["hidden_cluster"] += 1

                if mode_name == "l1_symbolic_core":
                    if is_disjoint_file:
                        disjoint_file_gold_total += 1
                        if is_hidden:
                            disjoint_file_hidden_total += 1
                    if not in_direct:
                        blind_spots.append({
                            "repo": repo,
                            "lang": lang,
                            "pair": [a, b],
                            "type": gp["type"],
                            "visibility": gp["visibility"],
                            "in_same_cluster": in_cluster,
                            "disjoint_source_files": is_disjoint_file,
                            "a_files": sorted(fps[a].source_files),
                            "b_files": sorted(fps[b].source_files),
                            "a_written": sorted(fps[a].written_symbols)[:8],
                            "b_written": sorted(fps[b].written_symbols)[:8],
                        })
                elif mode_name == "l15_unified_3lang" and not in_direct:
                    l15_blind_spots.append({
                        "repo": repo,
                        "lang": lang,
                        "pair": [a, b],
                        "type": gp["type"],
                        "visibility": gp["visibility"],
                        "in_same_cluster": in_cluster,
                    })

                if is_disjoint_file:
                    if in_direct:
                        disjoint_hit_direct += 1
                    if in_cluster:
                        disjoint_hit_cluster += 1
                    if is_hidden:
                        if in_direct:
                            disjoint_hidden_hit_direct += 1
                        if in_cluster:
                            disjoint_hidden_hit_cluster += 1

        summary_by_mode[mode_name] = {
            "total_possible_pairs": total_possible_pairs,
            "total_kept_pairs": total_kept_pairs,
            "pruning_rate_pct": round(100.0 * (1.0 - total_kept_pairs / max(1, total_possible_pairs)), 2),
            "gold_pairs_total": gold_total,
            "direct_edge_recall_pct": round(100.0 * gold_direct_hit / max(1, gold_total), 2),
            "cluster_recall_pct": round(100.0 * gold_cluster_hit / max(1, gold_total), 2),
            "hidden_pairs_total": hidden_total,
            "hidden_direct_recall_pct": round(100.0 * hidden_direct_hit / max(1, hidden_total), 2),
            "hidden_cluster_recall_pct": round(100.0 * hidden_cluster_hit / max(1, hidden_total), 2),
            "disjoint_file_direct_recall_pct": round(100.0 * disjoint_hit_direct / max(1, disjoint_file_gold_total), 2) if disjoint_file_gold_total else None,
            "disjoint_file_cluster_recall_pct": round(100.0 * disjoint_hit_cluster / max(1, disjoint_file_gold_total), 2) if disjoint_file_gold_total else None,
            "disjoint_hidden_direct_recall_pct": round(100.0 * disjoint_hidden_hit_direct / max(1, disjoint_file_hidden_total), 2) if disjoint_file_hidden_total else None,
            "max_cluster_size_across_18_repos": max(max_clusters) if max_clusters else 0,
            "median_max_cluster_size": sorted(max_clusters)[len(max_clusters) // 2] if max_clusters else 0,
            "total_cpu_ms_18_repos": round(runtime_ms_total, 2),
            "by_language": {
                lang: {
                    "pairs_total": d["pairs_total"],
                    "pairs_kept": d["pairs_kept"],
                    "pruning_rate_pct": round(100.0 * (1.0 - d["pairs_kept"] / max(1, d["pairs_total"])), 2),
                    "direct_recall_pct": round(100.0 * d["direct"] / max(1, d["gold"]), 2),
                    "cluster_recall_pct": round(100.0 * d["cluster"] / max(1, d["gold"]), 2),
                    "hidden_direct_recall_pct": round(100.0 * d["hidden_direct"] / max(1, d["hidden_gold"]), 2),
                    "hidden_cluster_recall_pct": round(100.0 * d["hidden_cluster"] / max(1, d["hidden_gold"]), 2),
                    "gold_pairs": d["gold"],
                    "hidden_gold_pairs": d["hidden_gold"],
                    "max_cluster_size": d["max_cluster"],
                }
                for lang, d in sorted(by_lang.items())
            },
            "by_relation_type": {
                rt: {
                    "gold_pairs": d["gold"],
                    "direct_recall_pct": round(100.0 * d["direct"] / max(1, d["gold"]), 2),
                    "cluster_recall_pct": round(100.0 * d["cluster"] / max(1, d["gold"]), 2),
                }
                for rt, d in sorted(by_type.items())
            },
        }

    # Recompute disjoint percentages cleanly for modes that ran before l1_symbolic_core populated counts
    if disjoint_file_gold_total > 0:
        for m in ("text_hunk_only", "file_overlap_only"):
            summary_by_mode[m]["disjoint_file_direct_recall_pct"] = 0.0
            summary_by_mode[m]["disjoint_hidden_direct_recall_pct"] = 0.0

    return {
        "modes": summary_by_mode,
        "snapshots_indexed_count": len(uni_cgs),
        "index_ms_by_lang": {k: round(v, 2) for k, v in sorted(index_ms_by_lang.items())},
        "indexed_files_by_lang": dict(sorted(indexed_files_by_lang.items())),
        "disjoint_file_gold_pairs": disjoint_file_gold_total,
        "disjoint_file_hidden_gold_pairs": disjoint_file_hidden_total,
        "directed_dependency_zero_token": dep_stats,
        "l1_core_blind_spots_count": len(blind_spots),
        "l15_unified_3lang_blind_spots_count": len(l15_blind_spots),
        "l1_core_blind_spots_sample": blind_spots[:20],
    }


def _make_partition_k32(gold: dict[str, Any], k: int = 32) -> list[list[str]]:
    order = list(gold.get("default_order") or sorted(gold["prs"]))
    return [order[i:i + k] for i in range(0, len(order), k)]


def run_exp_0b_l3_milp_and_scaling(pools: list[tuple[str, Path, dict[str, Any]]]) -> dict[str, Any]:
    """Exp 0B: Verify L3 MILP exactness vs. official oracle + benchmark scaling to K=256."""
    per_repo = []
    exact_matches = 0
    total_solve_ms = 0.0
    rolling_rds_vals = []
    rolling_sgy_vals = []
    rolling_exact = 0

    for repo, _, gold in pools:
        oracle = wbsr.solve_oracle(gold)
        plan = solve_hypergraph_milp(
            prs=gold["prs"],
            constraints=gold.get("constraints", []),
            must_hold=gold.get("must_hold", []),
        )
        total_solve_ms += plan.solve_time_ms
        # Validate with official BulkPR-Bench wbsr scorer
        submission = {
            "reviews": [{"pr_id": p, "verdict": "approve" if p in set(plan.selected) else "reject"} for p in gold["prs"]],
            "merge_plan": [{"step": i + 1, "action": "MERGE", "pr_id": p} for i, p in enumerate(plan.ordered_merge_plan)],
            "relations": [],
        }
        sc = wbsr.score_episode(gold, submission)
        matched = bool(sc["wbsr"] == 1 and len(plan.selected) == oracle["opt"])
        if matched:
            exact_matches += 1

        # Also evaluate under official buffered rolling protocol (K=32, B=4, T=16) with gold graph
        part = _make_partition_k32(gold, k=32)
        hids = official_rds.hidden_component_ids(gold)
        sel_set = set(plan.selected)
        order_pos = {p: i for i, p in enumerate(plan.ordered_merge_plan)}

        def gold_milp_policy(ctx: dict[str, Any]) -> dict[str, Any]:
            avail = list(ctx["available"])
            merged = set(ctx["merged"])
            # Filter selected PRs available now whose prerequisites are in merged | avail
            avail_set = set(avail)
            cons = gold.get("constraints", [])
            merge_now = []
            defer_now = []
            for p in avail:
                if p not in sel_set:
                    continue
                # Check if all prereqs and all-or-none partners are already merged or in avail
                ready = True
                for c in cons:
                    if c.get("type") == "depends_on" and c["source"] == p and c["target"] not in (merged | avail_set):
                        ready = False
                    if c.get("type") in ("all_or_none_group", "require_set") and p in c["members"]:
                        if not set(c["members"]) <= (merged | avail_set):
                            ready = False
                if ready:
                    merge_now.append(p)
                elif len(defer_now) < (ctx["B"] or 0):
                    defer_now.append(p)
            merge_now.sort(key=lambda x: order_pos.get(x, 1 << 30))
            return {"merge": merge_now, "defer": defer_now}

        rres = rolling.run_rolling(gold, part, gold_milp_policy, variant="buffered", B=4, T=16)
        rdict = {"per_batch": rres.per_batch, "final_merged": sorted(rres.final_merged), "merge_plan": rres.merge_plan}
        rtrial = official_rds.score_trial(
            gold=gold, rolling_result=rdict, valid=True, executor_completed=True, hidden_ids=hids
        )
        rscore = rolling.score_rolling(gold, rres)
        rolling_rds_vals.append(float(rtrial["rds"]))
        sgy = float(rscore["agent_feasible_score"]) / max(1, oracle["opt"]) if rscore["all_prefix_safe"] else 0.0
        rolling_sgy_vals.append(sgy)
        if rscore["wbsr_rolling"] == 1:
            rolling_exact += 1

        per_repo.append({
            "repo": repo,
            "opt_oracle": oracle["opt"],
            "milp_selected": len(plan.selected),
            "offline_wbsr": sc["wbsr"],
            "rolling_k32_rds": round(100.0 * float(rtrial["rds"]), 2),
            "rolling_k32_sgy": round(100.0 * sgy, 2),
            "rolling_k32_exact": rscore["wbsr_rolling"],
            "solve_time_ms": plan.solve_time_ms,
        })

    # Synthetic scaling test: K = 32, 64, 128, 256 with dense realistic mixed hypergraph constraints
    rng = random.Random(42)
    scaling_bench = []
    for k_size in (32, 64, 128, 256):
        times = []
        for _ in range(10):
            prs_syn = [f"PR-{i:03d}" for i in range(k_size)]
            cons_syn = []
            # 25% pairwise conflicts, 10% deps, 5% all-or-none, 5% high-order 3-conflicts
            for _ in range(int(0.25 * k_size)):
                a, b = rng.sample(prs_syn, 2)
                cons_syn.append({"type": "forbidden_set", "members": [a, b]})
            for _ in range(int(0.10 * k_size)):
                i1, i2 = sorted(rng.sample(range(k_size), 2))
                cons_syn.append({"type": "depends_on", "source": prs_syn[i2], "target": prs_syn[i1]})
            for _ in range(max(1, int(0.05 * k_size))):
                a, b = rng.sample(prs_syn, 2)
                cons_syn.append({"type": "all_or_none_group", "members": [a, b]})
            for _ in range(max(1, int(0.05 * k_size))):
                a, b, c = rng.sample(prs_syn, 3)
                cons_syn.append({"type": "high_order_conflict", "members": [a, b, c]})
            p = solve_hypergraph_milp(prs_syn, cons_syn)
            times.append(p.solve_time_ms)
        scaling_bench.append({
            "queue_size_K": k_size,
            "mean_solve_ms": round(sum(times) / len(times), 2),
            "max_solve_ms": round(max(times), 2),
        })

    return {
        "offline_exact_matches": f"{exact_matches}/{len(pools)}",
        "total_solve_ms_18_repos": round(total_solve_ms, 2),
        "mean_solve_ms_per_repo": round(total_solve_ms / max(1, len(pools)), 2),
        "rolling_k32_gold_milp_rds_pct": round(100.0 * sum(rolling_rds_vals) / len(rolling_rds_vals), 2),
        "rolling_k32_gold_milp_sgy_pct": round(100.0 * sum(rolling_sgy_vals) / len(rolling_sgy_vals), 2),
        "rolling_k32_exact_completion": f"{rolling_exact}/{len(pools)}",
        "scaling_benchmark_ms": scaling_bench,
        "per_repo": per_repo,
    }


def run_exp_0c_zero_llm_cdcl(pools: list[tuple[str, Path, dict[str, Any]]]) -> dict[str, Any]:
    """
    Exp 0C: Zero-LLM Public-CI Baseline (L1-Deps + L3-MILP + L4-CDCL) on official K=32 buffered.
    Quantifies the exact ceiling achievable with 0 LLM tokens and isolates the Hidden-Semantic Gap.
    """
    rds_list, hidden_rds_list, sgy_list = [], [], []
    unsafe_runs = 0
    exact_runs = 0
    total_ci_queries = 0
    per_repo = []

    for repo, pdir, gold in pools:
        part = _make_partition_k32(gold, k=32)
        hids = official_rds.hidden_component_ids(gold)
        snap = SNAPSHOTS_ROOT / repo
        repo_cg = index_repo(snap) if snap.is_dir() else None
        diffs_dir = pdir / "diffs"
        diffs_paths = {p: diffs_dir / f"{p}.diff" for p in gold["prs"] if (diffs_dir / f"{p}.diff").is_file()}
        from l1_symbolic_graph import parse_pr_diff
        visible_fps: dict[str, Any] = {}
        seen_edge_keys: set[tuple[str, str]] = set()
        l1_deps: list[dict[str, Any]] = []
        learner = CDCLClauseLearner()

        def cdcl_policy(ctx: dict[str, Any]) -> dict[str, Any]:
            avail = list(ctx["available"])
            merged = set(ctx["merged"])
            seen_prs = sorted(set(avail) | merged)
            for pid in seen_prs:
                if pid not in visible_fps:
                    dtxt = diffs_paths[pid].read_text(encoding="utf-8", errors="replace") if pid in diffs_paths else ""
                    visible_fps[pid] = parse_pr_diff(pid, dtxt)
            edges = (
                build_repo_aware_symbolic_graph(dict(visible_fps), repo_cg)
                if repo_cg is not None
                else build_symbolic_graph(dict(visible_fps))
            )
            for e in edges:
                if (e.pr_a, e.pr_b) not in seen_edge_keys:
                    seen_edge_keys.add((e.pr_a, e.pr_b))
                    if e.directed_dep is not None:
                        l1_deps.append({
                            "type": "depends_on",
                            "source": e.directed_dep[0],
                            "target": e.directed_dep[1],
                        })
            dag = nx.DiGraph()
            clean_deps = []
            for d in l1_deps:
                dag.add_edge(d["source"], d["target"])
                if nx.is_directed_acyclic_graph(dag):
                    clean_deps.append(d)
                else:
                    dag.remove_edge(d["source"], d["target"])
            proposal, _ = learner.solve_batch_with_cdcl(
                available=avail,
                already_merged=merged,
                base_constraints=clean_deps,
                base_must_hold=[],
                gate_fn=ctx["public_ci"],
                visible_interaction_edges=[(e.pr_a, e.pr_b) for e in edges],
            )
            return {"merge": proposal, "defer": []}

        rres = rolling.run_rolling(gold, part, cdcl_policy, variant="buffered", B=4, T=16)
        rdict = {"per_batch": rres.per_batch, "final_merged": sorted(rres.final_merged), "merge_plan": rres.merge_plan}
        rtrial = official_rds.score_trial(
            gold=gold, rolling_result=rdict, valid=True, executor_completed=True, hidden_ids=hids
        )
        rscore = rolling.score_rolling(gold, rres)
        oracle_opt = wbsr.solve_oracle(gold)["opt"]

        rds_val = float(rtrial["rds"])
        rds_list.append(rds_val)
        if rtrial["hidden_rds"] is not None:
            hidden_rds_list.append(float(rtrial["hidden_rds"]))
        sgy_val = float(rscore["agent_feasible_score"]) / max(1, oracle_opt) if rscore["all_prefix_safe"] else 0.0
        sgy_list.append(sgy_val)
        if not rscore["all_prefix_safe"]:
            unsafe_runs += 1
        if rscore["wbsr_rolling"] == 1:
            exact_runs += 1
        total_ci_queries += rres.public_ci_query_count

        per_repo.append({
            "repo": repo,
            "rds_pct": round(100.0 * rds_val, 2),
            "hidden_rds_pct": round(100.0 * float(rtrial["hidden_rds"]), 2) if rtrial["hidden_rds"] is not None else None,
            "global_sgy_pct": round(100.0 * sgy_val, 2),
            "all_prefix_safe": rscore["all_prefix_safe"],
            "hidden_violations": rolling.hidden_violation_count(gold, set(rres.final_merged)),
            "public_ci_queries": rres.public_ci_query_count,
            "learned_clauses": len(learner.learned_constraints),
        })

    return {
        "macro_rds_pct": round(100.0 * sum(rds_list) / len(rds_list), 2),
        "macro_hidden_rds_pct": round(100.0 * sum(hidden_rds_list) / len(hidden_rds_list), 2) if hidden_rds_list else None,
        "macro_global_sgy_pct": round(100.0 * sum(sgy_list) / len(sgy_list), 2),
        "exact_completion": f"{exact_runs}/{len(pools)}",
        "unsafe_runs": f"{unsafe_runs}/{len(pools)}",
        "mean_public_ci_queries": round(total_ci_queries / len(pools), 2),
        "per_repo": per_repo,
    }


def main() -> None:
    pools = load_all_pools()
    print(f"[Phase-0] Loaded {len(pools)} BulkPR-Bench pools ({sum(len(g['prs']) for _, _, g in pools)} PRs total).")

    exp0a = run_exp_0a_l1_pruning(pools)
    exp0b = run_exp_0b_l3_milp_and_scaling(pools)
    exp0c = run_exp_0c_zero_llm_cdcl(pools)

    results = {
        "benchmark": "BulkPR-Bench v1.0.1 (18 repos, 581 PRs)",
        "timestamp": int(time.time()),
        "exp_0a_l1_pruning": exp0a,
        "exp_0b_l3_milp": exp0b,
        "exp_0c_zero_llm_cdcl_public_only": exp0c,
    }

    out_path = PAPER_DIR / "data" / "phase0_results_v4.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== EXP 0A: L1 / L1.5 SYMBOLIC GRAPH PRUNING vs. GOLD RECALL (18 REPOS, 581 PRs) ===")
    for m, d in exp0a["modes"].items():
        print(
            f"  {m:23s} | Pruned={d['pruning_rate_pct']:5.2f}% (kept {d['total_kept_pairs']:4d}/{d['total_possible_pairs']}) "
            f"| DirectRec={d['direct_edge_recall_pct']:5.2f}% | ClusterRec={d['cluster_recall_pct']:5.2f}% "
            f"| HidDir={d['hidden_direct_recall_pct']:5.2f}% | HidClus={d['hidden_cluster_recall_pct']:5.2f}% "
            f"| MaxComp={d['max_cluster_size_across_18_repos']:2d} | CPU={d['total_cpu_ms_18_repos']:6.1f}ms"
        )
    print("\n  --- Per-Language Comparison: L1 Core vs L1.5 Python-Only vs L1.5 Unified 3-Lang ---")
    for m in ("l1_symbolic_core", "l15_python_only", "l15_unified_3lang"):
        print(f"  [{m}]")
        for lang, ld in exp0a["modes"][m]["by_language"].items():
            print(
                f"    {lang:10s} | Pruned={ld['pruning_rate_pct']:5.2f}% (kept {ld['pairs_kept']:4d}/{ld['pairs_total']}) "
                f"| DirectRec={ld['direct_recall_pct']:5.2f}% | ClusterRec={ld['cluster_recall_pct']:5.2f}% "
                f"| HidDir={ld['hidden_direct_recall_pct']:5.2f}% | HidClus={ld['hidden_cluster_recall_pct']:5.2f}% "
                f"| MaxComp={ld['max_cluster_size']:2d}"
            )
    print(f"  Snapshots indexed: {exp0a['snapshots_indexed_count']}/18 | Index ms by lang: {exp0a['index_ms_by_lang']}")
    print("  L1.5 Unified by Relation:", exp0a["modes"]["l15_unified_3lang"]["by_relation_type"])
    print("  Zero-Token Directed Deps:", exp0a["directed_dependency_zero_token"])
    print(f"  Blind Spots: L1 Core={exp0a['l1_core_blind_spots_count']} -> L1.5 Unified 3-Lang={exp0a['l15_unified_3lang_blind_spots_count']}")

    print("\n=== EXP 0B: L3 EXACT MILP SOLVER SOUNDNESS & SCALING ===")
    print(
        f"  Offline Exact Matches: {exp0b['offline_exact_matches']} | "
        f"Rolling K=32 Gold-MILP RDS={exp0b['rolling_k32_gold_milp_rds_pct']}% | "
        f"Global-SGY={exp0b['rolling_k32_gold_milp_sgy_pct']}% | "
        f"Exact={exp0b['rolling_k32_exact_completion']} | "
        f"Mean Solve={exp0b['mean_solve_ms_per_repo']}ms"
    )
    print("  Scaling Benchmark:", exp0b["scaling_benchmark_ms"])

    print("\n=== EXP 0C: ZERO-LLM L1+L3+L4 PUBLIC-ONLY BASELINE (K=32 BUFFERED) ===")
    print(
        f"  Macro RDS={exp0c['macro_rds_pct']}% | Hidden RDS={exp0c['macro_hidden_rds_pct']}% | "
        f"Global-SGY={exp0c['macro_global_sgy_pct']}% | Exact={exp0c['exact_completion']} | "
        f"Unsafe={exp0c['unsafe_runs']} | Mean Public CI Queries={exp0c['mean_public_ci_queries']}"
    )
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
