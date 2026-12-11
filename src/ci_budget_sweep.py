"""
Offline Public-CI Query Budget Sensitivity Sweep & Paired Statistical Significance Suite
for Paper 03 (HyperMerge v4: Unified 3-Language Tree-sitter L1.5 + Fair Budget-Adaptive L4 CDCL).

Replays saved online L2 predicted hypergraphs (`pred_graph`) under identical per-repo public-CI
query budgets B in {0, 8, 16, 24, 32, 48, 64, 96, 128, inf}, filtering constraints and L1/L1.5
edges strictly to PRs visible in each rolling batch (zero lookahead).

Applies the EXACT SAME Budget-Adaptive `CDCLClauseLearner` (isolated-PR fast-path + QuickXplain +
analytical budget-threshold fallback + strict B=0 / CIQ <= B contract) symmetrically to ALL
CDCL arms (`file_overlap`, `l1_l3_l4_zero_llm`, `hypermerge_core`, `hypermerge_full`), alongside
`fifo` and `ci_fixedpoint`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import wilcoxon

PAPER_DIR = Path(__file__).resolve().parent.parent
BULKPR_ROOT = PAPER_DIR / "data" / "external" / "BulkPR-Bench-Release"
SNAPSHOTS_ROOT = PAPER_DIR / "data" / "external" / "snapshots"
sys.path.insert(0, str(PAPER_DIR / "src"))
sys.path.insert(0, str(BULKPR_ROOT))
sys.path.insert(0, str(BULKPR_ROOT / "bulkpr"))

import bulkpr.rolling as rolling  # noqa: E402
import bulkpr.wbsr as wbsr  # noqa: E402
from bulkpr.paper import rds as official_rds  # noqa: E402
from bulkpr.paper.baselines import pool_gold  # noqa: E402
from bulkpr.public.reference import load_public_pools  # noqa: E402

from l1_symbolic_graph import PRFootprint, build_symbolic_graph, parse_pr_diff  # noqa: E402
from l15_repo_callgraph import RepoCallGraph, build_repo_aware_symbolic_graph, index_repo  # noqa: E402
from l3_hypergraph_solver import CDCLClauseLearner  # noqa: E402


DEFAULT_BUDGETS: list[int | None] = [0, 8, 16, 24, 32, 48, 64, 96, 128, None]
SWEEP_ARMS: list[str] = [
    "fifo",
    "ci_fixedpoint",
    "file_overlap",
    "l1_l3_l4_zero_llm",
    "hypermerge_core",
    "hypermerge_full",
]


def _make_partition(gold: dict[str, Any], batch_k: int = 32) -> list[list[str]]:
    order = list(gold.get("default_order") or sorted(gold["prs"]))
    return [order[i:i + batch_k] for i in range(0, len(order), batch_k)]


def _remove_dep_cycles(constraints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    dag = nx.DiGraph()
    cleaned: list[dict[str, Any]] = []
    for c in constraints:
        if c.get("type") == "depends_on":
            u, v = c.get("source"), c.get("target")
            if u and v and u != v:
                dag.add_edge(u, v)
                if nx.is_directed_acyclic_graph(dag):
                    cleaned.append(c)
                else:
                    dag.remove_edge(u, v)
        else:
            cleaned.append(c)
    return cleaned


def _filter_graph_to_visible(
    constraints: list[dict[str, Any]],
    must_hold: list[dict[str, Any]],
    seen_prs: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    vis_cons: list[dict[str, Any]] = []
    for c in constraints:
        ctype = str(c.get("type", "")).lower()
        if ctype == "depends_on":
            if c.get("source") in seen_prs and c.get("target") in seen_prs:
                vis_cons.append(c)
        elif ctype == "supersedes":
            if c.get("new") in seen_prs and c.get("old") in seen_prs:
                vis_cons.append(c)
        elif "members" in c:
            ms = c.get("members", [])
            if ms and all(m in seen_prs for m in ms):
                vis_cons.append(c)
    vis_hold = [h for h in must_hold if h.get("pr") in seen_prs]
    return vis_cons, vis_hold


def _run_budgeted_arm(
    *,
    gold: dict[str, Any],
    pool_dir: Path,
    arm: str,
    budget: int | None,
    pred_graph: dict[str, Any] | None = None,
    repo_cg: RepoCallGraph | None = None,
    batch_k: int = 32,
) -> dict[str, Any]:
    part = _make_partition(gold, batch_k=batch_k)
    hids = official_rds.hidden_component_ids(gold)
    oracle_opt = wbsr.solve_oracle(gold)["opt"]
    queries_used = 0

    prs = sorted(gold["prs"])
    diffs_dir = pool_dir / "diffs"
    diffs_paths = {p: diffs_dir / f"{p}.diff" for p in prs if (diffs_dir / f"{p}.diff").is_file()}

    if arm == "fifo":
        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            nonlocal queries_used
            merged = set(ctx["merged"])
            keep: list[str] = []
            for pid in ctx["available"]:
                if budget is not None and queries_used >= budget:
                    break
                queries_used += 1
                if ctx["public_ci"](merged | set(keep) | {pid})[0]:
                    keep.append(pid)
            return {"merge": keep, "defer": []}

    elif arm == "ci_fixedpoint":
        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            nonlocal queries_used
            merged = set(ctx["merged"])
            keep: list[str] = []
            remaining = list(ctx["available"])
            changed = True
            while changed:
                changed = False
                for pid in list(remaining):
                    if budget is not None and queries_used >= budget:
                        return {"merge": keep, "defer": []}
                    queries_used += 1
                    if ctx["public_ci"](merged | set(keep) | {pid})[0]:
                        keep.append(pid)
                        remaining.remove(pid)
                        changed = True
            return {"merge": keep, "defer": []}

    elif arm == "file_overlap":
        visible_fps: dict[str, PRFootprint] = {}
        seen_edges: set[tuple[str, str]] = set()
        fo_cons: list[dict[str, Any]] = []
        learner = CDCLClauseLearner()

        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            avail = list(ctx["available"])
            merged = set(ctx["merged"])
            seen_prs = sorted(set(avail) | merged)
            for pid in seen_prs:
                if pid not in visible_fps:
                    dtxt = diffs_paths[pid].read_text(encoding="utf-8", errors="replace") if pid in diffs_paths else ""
                    visible_fps[pid] = parse_pr_diff(pid, dtxt)
            vis_edges: list[tuple[str, str]] = []
            for a, b in combinations(seen_prs, 2):
                if visible_fps[a].source_files & visible_fps[b].source_files:
                    vis_edges.append((a, b))
                    if (a, b) not in seen_edges:
                        seen_edges.add((a, b))
                        fo_cons.append({"type": "forbidden_set", "members": [a, b]})
            proposal, _ = learner.solve_batch_with_cdcl(
                available=avail,
                already_merged=merged,
                base_constraints=fo_cons,
                base_must_hold=[],
                gate_fn=ctx["public_ci"],
                max_gate_queries=budget,
                visible_interaction_edges=vis_edges,
            )
            return {"merge": proposal, "defer": []}

    elif arm == "l1_l3_l4_zero_llm":
        visible_fps = {}
        seen_edges = set()
        l1_cons: list[dict[str, Any]] = []
        learner = CDCLClauseLearner()

        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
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
            vis_edges = [(e.pr_a, e.pr_b) for e in edges]
            for e in edges:
                if (e.pr_a, e.pr_b) not in seen_edges:
                    seen_edges.add((e.pr_a, e.pr_b))
                    if e.directed_dep is not None:
                        l1_cons.append({
                            "type": "depends_on",
                            "source": e.directed_dep[0],
                            "target": e.directed_dep[1],
                        })
            proposal, _ = learner.solve_batch_with_cdcl(
                available=avail,
                already_merged=merged,
                base_constraints=_remove_dep_cycles(l1_cons),
                base_must_hold=[],
                gate_fn=ctx["public_ci"],
                max_gate_queries=budget,
                visible_interaction_edges=vis_edges,
            )
            return {"merge": proposal, "defer": []}

    else:
        assert pred_graph is not None, f"Missing pred_graph for arm={arm}"
        all_cons = pred_graph.get("constraints", [])
        all_hold = pred_graph.get("must_hold", [])
        visible_fps = {}
        learner = CDCLClauseLearner()

        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            avail = list(ctx["available"])
            merged = set(ctx["merged"])
            seen_prs_set = set(avail) | merged
            seen_prs = sorted(seen_prs_set)
            for pid in seen_prs:
                if pid not in visible_fps:
                    dtxt = diffs_paths[pid].read_text(encoding="utf-8", errors="replace") if pid in diffs_paths else ""
                    visible_fps[pid] = parse_pr_diff(pid, dtxt)
            edges = (
                build_repo_aware_symbolic_graph(dict(visible_fps), repo_cg)
                if repo_cg is not None
                else build_symbolic_graph(dict(visible_fps))
            )
            vis_edges = [(e.pr_a, e.pr_b) for e in edges]
            vis_cons, vis_hold = _filter_graph_to_visible(all_cons, all_hold, seen_prs_set)
            proposal, _ = learner.solve_batch_with_cdcl(
                available=avail,
                already_merged=merged,
                base_constraints=vis_cons,
                base_must_hold=vis_hold,
                gate_fn=ctx["public_ci"],
                max_gate_queries=budget,
                visible_interaction_edges=vis_edges,
            )
            return {"merge": proposal, "defer": []}

    rres = rolling.run_rolling(gold, part, policy, variant="buffered", B=4, T=16)

    # Strict hard budget & contract verification on EVERY single run
    if budget is not None:
        assert rres.public_ci_query_count <= budget, (
            f"BUDGET VIOLATION arm={arm} budget={budget} used={rres.public_ci_query_count}"
        )
        if budget == 0:
            assert rres.public_ci_query_count == 0 and len(rres.final_merged) == 0, (
                f"B=0 CONTRACT VIOLATION arm={arm} ciq={rres.public_ci_query_count} merged={len(rres.final_merged)}"
            )
    assert rres.public_rejection_count == 0, (
        f"UNVERIFIED PROPOSAL REJECTED AT COMMIT GATE arm={arm} budget={budget} rej={rres.public_rejection_count}"
    )

    rdict = {
        "per_batch": rres.per_batch,
        "final_merged": sorted(rres.final_merged),
        "merge_plan": rres.merge_plan,
    }
    rtrial = official_rds.score_trial(
        gold=gold, rolling_result=rdict, valid=True, executor_completed=True, hidden_ids=hids
    )
    rscore = rolling.score_rolling(gold, rres)
    sgy = float(rscore["agent_feasible_score"]) / max(1, oracle_opt) if rscore["all_prefix_safe"] else 0.0
    return {
        "rds": round(float(rtrial["rds"]), 6),
        "hidden_rds": round(float(rtrial["hidden_rds"]), 6) if rtrial["hidden_rds"] is not None else None,
        "global_sgy": round(sgy, 6),
        "public_ci_queries": int(rres.public_ci_query_count),
        "public_rejections": int(rres.public_rejection_count),
        "merged_count": len(rres.final_merged),
    }


def paired_stats(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Compute paired delta mean, 95% bootstrap CI, Wilcoxon two-sided p-value, and Win/Tie/Loss."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    diff = xa - xb
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff < -1e-9))
    if np.all(np.abs(diff) <= 1e-9):
        p_val = 1.0
    else:
        _, p_val = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {
        "n": n,
        "mean_a": round(float(xa.mean()), 6),
        "mean_b": round(float(xb.mean()), 6),
        "delta_mean": round(float(diff.mean()), 6),
        "delta_ci95_lo": round(float(ci_lo), 6),
        "delta_ci95_hi": round(float(ci_hi), 6),
        "wilcoxon_p": round(float(p_val), 6),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def run_sweep_and_stats(jsonl_path: Path, out_dir: Path, tag: str = "v4_adaptive_on_v3graph") -> None:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("error") is None]
    print(f"[INFO] Loaded {len(rows)} clean rows from {jsonl_path.name}")

    bulkpr_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    ms_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r["track"] == "bulkpr":
            bulkpr_rows[r["arm"]][r["sample_id"]] = r
        elif r["track"] == "mergestorm":
            ms_rows[r["arm"]][r["sample_id"]] = r

    pools_dir = BULKPR_ROOT / "data" / "pools"
    pools = load_public_pools(pools_dir)
    assert len(pools) == 18, f"Expected 18 BulkPR pools, got {len(pools)}"

    # Pre-index all available 3-language snapshots ONCE (base commit R0 is public at t=0)
    repo_cgs: dict[str, RepoCallGraph | None] = {}
    for name in sorted(pools.keys()):
        snap = SNAPSHOTS_ROOT / name
        repo_cgs[name] = index_repo(snap) if snap.is_dir() else None
    indexed_n = sum(1 for v in repo_cgs.values() if v is not None)
    print(f"[INFO] Indexed {indexed_n}/18 unified 3-language base snapshots for L1.5")

    sweep_summary: dict[str, dict[str, Any]] = {arm: {} for arm in SWEEP_ARMS}
    per_budget_repo_results: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    total_budget_assertions = 0
    total_runs = 0

    for budget in DEFAULT_BUDGETS:
        bkey = "inf" if budget is None else str(budget)
        for arm in SWEEP_ARMS:
            rds_list, hrds_list, sgy_list, ciq_list, rej_list = [], [], [], [], []
            for name in sorted(pools.keys()):
                pool = pools[name]
                gold = pool_gold(pool)
                gold["default_order"] = list(pool.get("default_order") or gold["prs"])
                pool_dir = pools_dir / name
                pg = None
                if arm in ("hypermerge_core", "hypermerge_full"):
                    rec = bulkpr_rows[arm].get(name)
                    if rec is None or not rec.get("pred_graph"):
                        raise RuntimeError(f"Missing saved pred_graph for arm={arm}, repo={name}")
                    pg = rec["pred_graph"]
                res = _run_budgeted_arm(
                    gold=gold,
                    pool_dir=pool_dir,
                    arm=arm,
                    budget=budget,
                    pred_graph=pg,
                    repo_cg=repo_cgs[name],
                    batch_k=32,
                )
                total_runs += 1
                if budget is not None:
                    total_budget_assertions += 1
                per_budget_repo_results[bkey][arm][name] = res
                rds_list.append(res["rds"])
                if res["hidden_rds"] is not None:
                    hrds_list.append(res["hidden_rds"])
                sgy_list.append(res["global_sgy"])
                ciq_list.append(res["public_ci_queries"])
                rej_list.append(res["public_rejections"])

            sweep_summary[arm][bkey] = {
                "mean_rds_pct": round(100.0 * float(np.mean(rds_list)), 2),
                "mean_hidden_rds_pct": round(100.0 * float(np.mean(hrds_list)), 2) if hrds_list else None,
                "mean_global_sgy_pct": round(100.0 * float(np.mean(sgy_list)), 2),
                "mean_ciq": round(float(np.mean(ciq_list)), 2),
                "max_ciq": int(max(ciq_list)),
                "mean_rejections": round(float(np.mean(rej_list)), 2),
            }

    print(
        f"[VERIFIED] 100% hard budget & commit-gate invariants passed across "
        f"{total_runs} runs ({total_budget_assertions} finite-budget CIQ <= B checks, 0 violations)!"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_path = out_dir / f"ci_budget_sweep_{tag}.json"
    sweep_payload = {
        "source_jsonl": jsonl_path.name,
        "tag": tag,
        "snapshots_indexed": indexed_n,
        "verified_runs": total_runs,
        "verified_finite_budget_checks": total_budget_assertions,
        "budgets": [b if b is not None else "inf" for b in DEFAULT_BUDGETS],
        "arms": sweep_summary,
    }
    sweep_path.write_text(json.dumps(sweep_payload, indent=2), encoding="utf-8")
    print(f"[SAVED] {sweep_path}")

    # Paired statistical significance across all swept budgets
    repos = sorted(pools.keys())
    stats_out: dict[str, Any] = {
        "source_jsonl": jsonl_path.name,
        "tag": tag,
        "bulkpr_by_budget": {},
        "mergestorm_from_jsonl": {},
    }
    for bkey in ("8", "16", "24", "32", "48", "64", "inf"):
        b_stats: dict[str, Any] = {}
        for focus in ("hypermerge_core", "hypermerge_full"):
            for base in ("fifo", "ci_fixedpoint", "file_overlap", "l1_l3_l4_zero_llm", "hypermerge_core"):
                if base == focus:
                    continue
                key = f"{focus}_vs_{base}"
                f_res = per_budget_repo_results[bkey][focus]
                b_res = per_budget_repo_results[bkey][base]
                b_stats[key] = {
                    "rds": paired_stats([f_res[r]["rds"] * 100.0 for r in repos], [b_res[r]["rds"] * 100.0 for r in repos]),
                    "hidden_rds": paired_stats(
                        [f_res[r]["hidden_rds"] * 100.0 for r in repos if f_res[r]["hidden_rds"] is not None],
                        [b_res[r]["hidden_rds"] * 100.0 for r in repos if b_res[r]["hidden_rds"] is not None],
                    ),
                    "ciq": paired_stats(
                        [f_res[r]["public_ci_queries"] for r in repos],
                        [b_res[r]["public_ci_queries"] for r in repos],
                    ),
                }
        stats_out["bulkpr_by_budget"][bkey] = b_stats

    # Preserve MergeStorm paired stats from the source JSONL if present
    ms_ids = sorted(ms_rows.get("hypermerge_core", {}).keys())
    for focus in ("hypermerge_core", "hypermerge_full"):
        if focus not in ms_rows:
            continue
        for base in ("fifo", "ci_fixedpoint", "file_overlap", "l1_l3_l4_zero_llm", "llm_direct_generic", "hypermerge_no_cdcl", "hypermerge_unsliced", "hypermerge_core"):
            if base == focus or base not in ms_rows:
                continue
            shared = [s for s in ms_ids if s in ms_rows[focus] and s in ms_rows[base]]
            if not shared:
                continue
            key = f"{focus}_vs_{base}"
            stats_out["mergestorm_from_jsonl"][key] = {
                "global_sgy": paired_stats([ms_rows[focus][s]["global_sgy"] * 100.0 for s in shared], [ms_rows[base][s]["global_sgy"] * 100.0 for s in shared]),
                "rds": paired_stats([ms_rows[focus][s]["rds"] * 100.0 for s in shared], [ms_rows[base][s]["rds"] * 100.0 for s in shared]),
                "hidden_rds": paired_stats(
                    [ms_rows[focus][s]["hidden_rds"] * 100.0 for s in shared if ms_rows[focus][s]["hidden_rds"] is not None],
                    [ms_rows[base][s]["hidden_rds"] * 100.0 for s in shared if ms_rows[base][s]["hidden_rds"] is not None],
                ),
            }

    stats_path = out_dir / f"paired_stats_{tag}.json"
    stats_path.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(f"[SAVED] {stats_path}")

    # Print clean summary table to stdout
    print("\n=== OFFLINE BUDGET SWEEP (RDS% / HidRDS% / Mean CIQ) ===")
    header_b = ["0", "8", "16", "24", "32", "48", "64", "inf"]
    print(f"{'Arm':20s} | " + " | ".join(f"B={b:>3s} (RDS/CIQ)" for b in header_b))
    print("-" * 165)
    for arm in SWEEP_ARMS:
        cells = []
        for b in header_b:
            d = sweep_summary[arm][b]
            cells.append(f"{d['mean_rds_pct']:5.2f}/{d['mean_ciq']:5.1f}")
        print(f"{arm:20s} | " + " | ".join(f"{c:>15s}" for c in cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=PAPER_DIR / "data")
    ap.add_argument("--tag", type=str, default="v4_adaptive_on_v3graph")
    args = ap.parse_args()
    run_sweep_and_stats(args.jsonl, args.out_dir, tag=args.tag)
