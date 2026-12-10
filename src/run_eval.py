"""
Unified Resumable Evaluation Runner for Paper 03 (HyperMerge).

Follows all Colab Ultra Playbook rules:
  1. `--dry-run`: runs 5 instances on free CPU with zero GPU/API cost before any A100 run.
  2. JSONL incremental flush + automatic resume skipping completed `(track, sample_id, model, arm, seed)`.
  3. Supports Track 1 (`bulkpr`: BulkPR-Bench v1.0.1 official repos & official RDS/Global-SGY scorer)
     and Track 2 (`mergestorm`: contamination-free scaling K in {4..64} & AI diff-bloat 1x..10x).
  4. Clean ablation arms:
       - `fifo`: deterministic arrival-order public-CI queue
       - `ci_fixedpoint`: iterative public-CI fixed-point baseline
       - `file_overlap`: coarse file-overlap partitioning + MILP
       - `l1_l3_l4_zero_llm`: L1 symbolic deps + L3 MILP + L4 CDCL (0 LLM tokens)
       - `hypermerge_no_l1`: dense LLM baseline (ablation without L1 pruning)
       - `hypermerge_no_probes`: L1/L1.5 + L2 static LLM classification + L3 MILP + L4 CDCL
       - `hypermerge_no_cdcl`: L1/L1.5 + L2 + L3 MILP (open-loop, no L4 feedback)
       - `hypermerge_full`: full 4-layer HyperMerge (L1/L1.5 + L2 + Probes + L3 MILP + L4 CDCL)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx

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

from l1_symbolic_graph import CandidateEdge, build_symbolic_graph, extract_pool_footprints  # noqa: E402
from l15_repo_callgraph import build_repo_aware_symbolic_graph, index_python_repo  # noqa: E402
from l2_sparse_verifier import DryRunSymbolicBackend, LLMBackend, recover_relations_sparse  # noqa: E402
from l3_hypergraph_solver import CDCLClauseLearner, solve_hypergraph_milp  # noqa: E402
from mergestorm_gen import generate_mergestorm_instance  # noqa: E402


def load_completed_keys(output_path: Path) -> set[tuple[str, str, str, str, int]]:
    done: set[tuple[str, str, str, str, int]] = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("error") is None:
                    done.add((
                        str(rec["track"]),
                        str(rec["sample_id"]),
                        str(rec["model"]),
                        str(rec["arm"]),
                        int(rec["seed"]),
                    ))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return done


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


def _make_partition(gold: dict[str, Any], batch_k: int) -> list[list[str]]:
    order = list(gold.get("default_order") or sorted(gold["prs"]))
    return [order[i:i + batch_k] for i in range(0, len(order), batch_k)]


def evaluate_instance(
    *,
    track: str,
    sample_id: str,
    pool_dir: Path,
    gold: dict[str, Any],
    arm: str,
    backend: LLMBackend,
    batch_k: int = 32,
    snapshot_dir: Path | None = None,
    seed: int = 42,
    workers: int = 1,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one governance arm on one PR-queue instance and score with official BulkPR metrics."""
    t0 = time.perf_counter()
    # Reset per-instance usage counters
    usage_before = (
        backend.usage.input_tokens,
        backend.usage.output_tokens,
        backend.usage.calls,
        backend.usage.errors,
    )

    prs = sorted(gold["prs"])
    n_prs = len(prs)
    possible_pairs = max(1, n_prs * (n_prs - 1) // 2)
    part = _make_partition(gold, batch_k=batch_k)
    hids = official_rds.hidden_component_ids(gold)
    oracle_opt = wbsr.solve_oracle(gold)["opt"]

    diffs_dir = pool_dir / "diffs"
    diffs_paths = {p: diffs_dir / f"{p}.diff" for p in prs if (diffs_dir / f"{p}.diff").is_file()}
    diffs_map = {p: path.read_text(encoding="utf-8", errors="replace") for p, path in diffs_paths.items()}

    l1_edges_kept = 0
    l1_pruning_rate = 0.0
    probes_executed = 0
    probes_confirmed = 0
    pred_constraints: list[dict[str, Any]] = []
    pred_must_hold: list[dict[str, Any]] = []
    pred_ledger: list[dict[str, Any]] = []
    learned_clauses = 0

    if arm == "fifo":
        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            merged = set(ctx["merged"])
            keep = []
            for pid in ctx["available"]:
                if ctx["public_ci"](merged | set(keep) | {pid})[0]:
                    keep.append(pid)
            return {"merge": keep, "defer": []}

    elif arm == "ci_fixedpoint":
        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            merged = set(ctx["merged"])
            keep: list[str] = []
            remaining = list(ctx["available"])
            changed = True
            while changed:
                changed = False
                for pid in list(remaining):
                    if ctx["public_ci"](merged | set(keep) | {pid})[0]:
                        keep.append(pid)
                        remaining.remove(pid)
                        changed = True
            return {"merge": keep, "defer": []}

    else:
        # Build symbolic candidate edges according to arm
        fps = extract_pool_footprints(pool_dir)
        if arm == "file_overlap":
            edges = [
                CandidateEdge(a, b, ["FILE_OVERLAP"], {"FILE_OVERLAP": sorted(fps[a].source_files & fps[b].source_files)})
                for a, b in combinations(prs, 2)
                if fps[a].source_files & fps[b].source_files
            ]
        elif arm == "hypermerge_no_l1":
            # Dense ablation: all C(n,2) pairs (capped at 64 pairs during dry-run to stay fast)
            all_pairs = list(combinations(prs, 2))
            if isinstance(backend, DryRunSymbolicBackend):
                all_pairs = all_pairs[:64]
            edges = [CandidateEdge(a, b, ["DENSE_UNPRUNED"], {}) for a, b in all_pairs]
        else:
            if snapshot_dir is not None and snapshot_dir.is_dir():
                cg = index_python_repo(snapshot_dir)
                edges = build_repo_aware_symbolic_graph(fps, cg)
            else:
                edges = build_symbolic_graph(fps)

        l1_edges_kept = len(edges)
        l1_pruning_rate = round(100.0 * (1.0 - l1_edges_kept / possible_pairs), 2)

        if arm == "l1_l3_l4_zero_llm":
            pred_constraints = [
                {"type": "depends_on", "source": e.directed_dep[0], "target": e.directed_dep[1]}
                for e in edges
                if e.directed_dep is not None
            ]
        elif arm == "file_overlap":
            # Conservative file-level exclusion baseline (cannot merge two PRs touching same file)
            pred_constraints = [{"type": "forbidden_set", "members": sorted([e.pr_a, e.pr_b])} for e in edges]
        else:
            l2 = recover_relations_sparse(
                edges=edges,
                diffs_map=diffs_map,
                backend=backend,
                diffs_paths=diffs_paths,
                base_snapshot_dir=snapshot_dir,
                enable_probes=(arm in ("hypermerge_full", "hypermerge_no_cdcl")),
                check_singletons=(arm == "hypermerge_full"),
                workers=workers,
            )
            pred_constraints = l2.constraints
            pred_must_hold = l2.must_hold
            pred_ledger = l2.relations_ledger
            probes_executed = l2.probes_executed
            probes_confirmed = l2.probes_confirmed_conflicts

        pred_constraints = _remove_dep_cycles(pred_constraints)
        use_cdcl = arm not in ("hypermerge_no_cdcl", "file_overlap")
        learner = CDCLClauseLearner()

        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            if use_cdcl:
                proposal, _ = learner.solve_batch_with_cdcl(
                    available=list(ctx["available"]),
                    already_merged=set(ctx["merged"]),
                    base_constraints=pred_constraints,
                    base_must_hold=pred_must_hold,
                    gate_fn=ctx["public_ci"],
                )
                return {"merge": proposal, "defer": []}
            # Open-loop MILP without L4 CDCL gate feedback
            plan = solve_hypergraph_milp(
                prs=sorted(set(ctx["available"]) | set(ctx["merged"])),
                constraints=pred_constraints,
                must_hold=pred_must_hold,
                locked_merged=set(ctx["merged"]),
            )
            prop = [p for p in plan.ordered_merge_plan if p in set(ctx["available"]) and p not in set(ctx["merged"])]
            return {"merge": prop, "defer": []}

    rres = rolling.run_rolling(gold, part, policy, variant="buffered", B=4, T=16)
    rdict = {
        "per_batch": rres.per_batch,
        "final_merged": sorted(rres.final_merged),
        "merge_plan": rres.merge_plan,
    }
    rtrial = official_rds.score_trial(
        gold=gold, rolling_result=rdict, valid=True, executor_completed=True, hidden_ids=hids
    )
    rscore = rolling.score_rolling(gold, rres)

    if arm not in ("fifo", "ci_fixedpoint"):
        learned_clauses = len(learner.learned_constraints)  # type: ignore[possibly-undefined]

    sgy = float(rscore["agent_feasible_score"]) / max(1, oracle_opt) if rscore["all_prefix_safe"] else 0.0
    in_tok = backend.usage.input_tokens - usage_before[0]
    out_tok = backend.usage.output_tokens - usage_before[1]
    llm_calls = backend.usage.calls - usage_before[2]
    llm_errs = backend.usage.errors - usage_before[3]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "track": track,
        "sample_id": sample_id,
        "model": backend.model,
        "arm": arm,
        "seed": seed,
        "n_prs": n_prs,
        "opt_n": oracle_opt,
        "merged_count": len(rres.final_merged),
        "rds": round(float(rtrial["rds"]), 6),
        "hidden_rds": round(float(rtrial["hidden_rds"]), 6) if rtrial["hidden_rds"] is not None else None,
        "global_sgy": round(sgy, 6),
        "exact_completion": int(rscore["wbsr_rolling"]),
        "all_prefix_safe": bool(rscore["all_prefix_safe"]),
        "hidden_violations": int(rolling.hidden_violation_count(gold, set(rres.final_merged))),
        "public_ci_queries": int(rres.public_ci_query_count),
        "public_rejections": int(rres.public_rejection_count),
        "l1_edges_kept": l1_edges_kept,
        "l1_pruning_rate_pct": l1_pruning_rate,
        "probes_executed": probes_executed,
        "probes_confirmed": probes_confirmed,
        "cdcl_learned_clauses": learned_clauses,
        "predicted_relations_count": len(pred_ledger),
        "llm_calls": llm_calls,
        "llm_errors": llm_errs,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_ms": latency_ms,
        "meta": meta or {},
        "error": None,
        "timestamp": int(time.time()),
    }


def load_track_instances(track: str, dry_run: bool, seed: int) -> list[dict[str, Any]]:
    instances: list[dict[str, Any]] = []
    if track == "bulkpr":
        pools_dir = BULKPR_ROOT / "data" / "pools"
        raw_pools = load_public_pools(pools_dir)
        # Prioritize Python repos with local snapshots first for dry-run
        preferred = ["attrs", "click", "packaging", "rich", "networkx"]
        ordered_ids = [r for r in preferred if r in raw_pools] + [r for r in sorted(raw_pools) if r not in preferred]
        if dry_run:
            ordered_ids = ordered_ids[:5]
        for rid in ordered_ids:
            gold = pool_gold(raw_pools[rid])
            gold["default_order"] = list(raw_pools[rid].get("default_order") or gold["prs"])
            snap = SNAPSHOTS_ROOT / rid
            instances.append({
                "sample_id": rid,
                "pool_dir": pools_dir / rid,
                "gold": gold,
                "batch_k": 32,
                "snapshot_dir": snap if snap.is_dir() else None,
                "meta": {"language_adapter": raw_pools[rid].get("language_adapter")},
            })
    elif track == "mergestorm":
        ms_root = PAPER_DIR / "data" / "sandboxes" / "mergestorm"
        configs = (
            [(8, 1), (16, 1), (16, 3), (32, 1), (32, 5)]
            if dry_run
            else [(k, b) for k in (4, 8, 16, 32, 64) for b in (1, 3, 5, 10)]
        )
        for k_val, bloat in configs:
            sid = f"K{k_val}_B{bloat}_s{seed}"
            pdir, gold = generate_mergestorm_instance(
                ms_root / sid, queue_size=k_val, bloat_factor=bloat, seed=seed
            )
            instances.append({
                "sample_id": sid,
                "pool_dir": pdir,
                "gold": gold,
                "batch_k": k_val,
                "snapshot_dir": pdir / "snapshot",
                "meta": {"queue_size_K": k_val, "bloat_factor": bloat},
            })
    else:
        raise ValueError(f"Unknown track: {track}")
    return instances


def main() -> None:
    parser = argparse.ArgumentParser(description="HyperMerge resumable evaluation runner")
    parser.add_argument("--track", choices=["bulkpr", "mergestorm"], default="bulkpr")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["fifo", "ci_fixedpoint", "file_overlap", "l1_l3_l4_zero_llm", "hypermerge_full"],
        help="Evaluation arms to execute",
    )
    parser.add_argument("--output", type=Path, default=PAPER_DIR / "data" / "eval_results.jsonl")
    parser.add_argument("--model", type=str, default="dry-run-symbolic")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP workers for vLLM batching")
    parser.add_argument("--dry-run", action="store_true", help="Run 5 samples on free CPU with zero GPU/API cost")
    args = parser.parse_args()

    random.seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(args.output)
    instances = load_track_instances(args.track, dry_run=args.dry_run, seed=args.seed)

    if args.dry_run or args.model == "dry-run-symbolic":
        backend: LLMBackend = DryRunSymbolicBackend(model=args.model)
    else:
        backend = LLMBackend(model=args.model, base_url=args.base_url, api_key=args.api_key)

    newly_ran = 0
    with args.output.open("a", encoding="utf-8") as fout:
        for inst in instances:
            for arm in args.arms:
                key = (args.track, inst["sample_id"], backend.model, arm, args.seed)
                if key in completed:
                    continue
                try:
                    rec = evaluate_instance(
                        track=args.track,
                        sample_id=inst["sample_id"],
                        pool_dir=inst["pool_dir"],
                        gold=inst["gold"],
                        arm=arm,
                        backend=backend,
                        batch_k=inst["batch_k"],
                        snapshot_dir=inst["snapshot_dir"],
                        seed=args.seed,
                        workers=args.workers,
                        meta=inst["meta"],
                    )
                except Exception as exc:  # noqa: BLE001
                    rec = {
                        "track": args.track,
                        "sample_id": inst["sample_id"],
                        "model": backend.model,
                        "arm": arm,
                        "seed": args.seed,
                        "error": repr(exc),
                        "timestamp": int(time.time()),
                    }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                newly_ran += 1
                print(
                    f"[{args.track}] {inst['sample_id']:14s} | {arm:18s} | "
                    f"RDS={100*(rec.get('rds') or 0):5.1f}% | SGY={100*(rec.get('global_sgy') or 0):5.1f}% | "
                    f"Pruned={rec.get('l1_pruning_rate_pct', 0):5.1f}% | err={rec.get('error')}",
                    flush=True,
                )

    print(f"[DONE] track={args.track} model={backend.model} newly_ran={newly_ran} output={args.output}")


if __name__ == "__main__":
    main()
