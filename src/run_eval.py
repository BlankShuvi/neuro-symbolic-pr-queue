"""
Unified Resumable Zero-Lookahead Evaluation Runner for Paper 03 (HyperMerge v3).

Anti-Leakage & Scientific Integrity Guarantees:
  1. Strict Online Visibility (Zero Lookahead): L1/L1.5 footprints, candidate edges,
     L2 LLM edge audits, and singleton checks operate ONLY over PRs already revealed
     in `ctx["available"] | ctx["merged"]` — unreleased future batches are never read.
  2. Fair Same-Model Baseline (`llm_direct_generic`): Evaluates the exact same LLM weights
     directly on visible PR diffs without L1/L2/L3/L4.
  3. Causal Ablations:
       - `fifo`, `ci_fixedpoint`, `file_overlap` (with fair QuickXplain CDCL), `l1_l3_l4_zero_llm`
       - `llm_direct_generic` (same-model unconstrained baseline)
       - `hypermerge_no_cdcl` (open-loop MILP without Layer 4 feedback)
       - `hypermerge_unsliced` (L1/L1.5 + unsliced L2 + L3 + L4 — isolates AI diff-bloat cliff)
       - `hypermerge_core` (L1/L1.5 + L1-sliced L2 + L3 + L4 QuickXplain CDCL)
       - `hypermerge_full` (+ bidirectional certification-only probes + witness-gated singletons)
  4. Saves predicted L2 constraints in JSONL to enable exact offline public-CI query budget
     sensitivity sweeps (`budget in {8, 16, 32, 64, inf}`) without re-running the LLM.
  5. `--dry-run` free-CPU smoke verification + disconnect-safe JSONL incremental resume.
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

from l1_symbolic_graph import CandidateEdge, PRFootprint, build_symbolic_graph, parse_pr_diff  # noqa: E402
from l15_repo_callgraph import RepoCallGraph, build_repo_aware_symbolic_graph, index_repo  # noqa: E402
from l2_sparse_verifier import (  # noqa: E402
    DryRunSymbolicBackend,
    LLMBackend,
    plan_batch_direct_llm,
    recover_relations_sparse,
)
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


def _infer_precision_meta(model: str, quantization: str | None, precision: str | None) -> tuple[str, str]:
    low = model.lower()
    if low == "dry-run-symbolic":
        return (quantization or "none"), (precision or "symbolic_dry_run")
    if quantization or precision:
        q = quantization or ("awq" if "awq" in low else "gptq" if "gptq" in low else "fp8" if "fp8" in low else "none")
        p = precision or ("4-bit AWQ" if "awq" in q.lower() else "4-bit GPTQ" if "gptq" in q.lower() else "FP8" if "fp8" in q.lower() else "BF16")
        return q, p
    if "awq" in low:
        return "awq", "4-bit AWQ"
    if "gptq" in low:
        return "gptq", "4-bit GPTQ"
    if "fp8" in low:
        return "fp8", "FP8"
    return "none", "BF16"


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
    ci_budget: int | None = None,
    quantization: str | None = None,
    precision: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one governance arm with strict online visibility (zero lookahead) and official BulkPR scoring."""
    t0 = time.perf_counter()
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

    # Pre-index public base repo AST once (base commit R0 is always public at t=0!)
    # Unified 3-language Tree-sitter/AST indexer supports Python, Go, and TypeScript/TSX/JS.
    repo_cg: RepoCallGraph | None = (
        index_repo(snapshot_dir)
        if (snapshot_dir is not None and snapshot_dir.is_dir() and arm not in ("fifo", "ci_fixedpoint", "file_overlap", "llm_direct_generic"))
        else None
    )
    lang_adapter = str((meta or {}).get("language_adapter") or "").lower()
    if lang_adapter:
        is_python_repo = lang_adapter.startswith("python")
    elif repo_cg is not None:
        is_python_repo = repo_cg.primary_language == "python"
    else:
        is_python_repo = True
    probe_snapshot_dir = snapshot_dir if is_python_repo else None

    # Online incremental state — NEVER peeks at unreleased future batches
    visible_diffs: dict[str, str] = {}
    visible_fps: dict[str, PRFootprint] = {}
    evaluated_edge_keys: set[tuple[str, str]] = set()
    audited_singletons: set[str] = set()
    all_pred_constraints: list[dict[str, Any]] = []
    all_pred_must_hold: list[dict[str, Any]] = []
    all_pred_ledger: list[dict[str, Any]] = []
    probes_executed = 0
    probes_confirmed = 0
    final_l1_edges_kept = 0
    queries_used = 0
    learner = CDCLClauseLearner()

    if arm == "fifo":
        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            nonlocal queries_used
            merged = set(ctx["merged"])
            keep = []
            for pid in ctx["available"]:
                if ci_budget is not None and queries_used >= ci_budget:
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
                    if ci_budget is not None and queries_used >= ci_budget:
                        return {"merge": keep, "defer": []}
                    queries_used += 1
                    if ctx["public_ci"](merged | set(keep) | {pid})[0]:
                        keep.append(pid)
                        remaining.remove(pid)
                        changed = True
            return {"merge": keep, "defer": []}

    elif arm == "llm_direct_generic":
        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            avail = list(ctx["available"])
            merged = set(ctx["merged"])
            for pid in avail:
                if pid not in visible_diffs and pid in diffs_paths:
                    visible_diffs[pid] = diffs_paths[pid].read_text(encoding="utf-8", errors="replace")
            prop = plan_batch_direct_llm(avail, merged, visible_diffs, backend)
            return {"merge": prop, "defer": []}

    else:
        use_cdcl = arm != "hypermerge_no_cdcl"
        enable_probes = arm in ("hypermerge_full", "hypermerge_no_cdcl")
        check_singletons = arm == "hypermerge_full"
        enable_slicing = arm in ("hypermerge_core", "hypermerge_full", "hypermerge_no_cdcl")
        needs_llm = arm not in ("file_overlap", "l1_l3_l4_zero_llm")

        def policy(ctx: dict[str, Any]) -> dict[str, Any]:
            nonlocal probes_executed, probes_confirmed, final_l1_edges_kept
            avail = list(ctx["available"])
            merged = set(ctx["merged"])
            seen_prs = sorted(set(avail) | merged)

            # 1. Strictly load diffs & parse L1 footprints ONLY for newly revealed PRs
            newly_revealed = [pid for pid in seen_prs if pid not in visible_fps]
            for pid in newly_revealed:
                dtxt = diffs_paths[pid].read_text(encoding="utf-8", errors="replace") if pid in diffs_paths else ""
                visible_diffs[pid] = dtxt
                visible_fps[pid] = parse_pr_diff(pid, dtxt)

            # 2. Construct L1/L1.5 edges ONLY over currently visible PRs
            if arm == "file_overlap":
                cur_edges = [
                    CandidateEdge(a, b, ["FILE_OVERLAP"], {"FILE_OVERLAP": sorted(visible_fps[a].source_files & visible_fps[b].source_files)})
                    for a, b in combinations(seen_prs, 2)
                    if visible_fps[a].source_files & visible_fps[b].source_files
                ]
            elif repo_cg is not None:
                cur_edges = build_repo_aware_symbolic_graph(dict(visible_fps), repo_cg)
            else:
                cur_edges = build_symbolic_graph(dict(visible_fps))

            final_l1_edges_kept = len(cur_edges)
            new_edges = [e for e in cur_edges if (e.pr_a, e.pr_b) not in evaluated_edge_keys]
            for e in new_edges:
                evaluated_edge_keys.add((e.pr_a, e.pr_b))

            # 3. Update predicted constraints incrementally ONLY on newly discovered edges / PRs
            if arm == "l1_l3_l4_zero_llm":
                for e in new_edges:
                    if e.directed_dep is not None:
                        all_pred_constraints.append({
                            "type": "depends_on",
                            "source": e.directed_dep[0],
                            "target": e.directed_dep[1],
                        })
            elif arm == "file_overlap":
                for e in new_edges:
                    all_pred_constraints.append({"type": "forbidden_set", "members": sorted([e.pr_a, e.pr_b])})
            elif needs_llm:
                new_singletons = [pid for pid in avail if pid not in audited_singletons] if check_singletons else []
                if new_edges or new_singletons:
                    l2 = recover_relations_sparse(
                        edges=new_edges,
                        diffs_map=visible_diffs,
                        backend=backend,
                        diffs_paths=diffs_paths,
                        base_snapshot_dir=probe_snapshot_dir,
                        enable_probes=enable_probes,
                        probe_refute=False,  # Sound certification-only mode
                        enable_slicing=enable_slicing,
                        check_singletons=bool(new_singletons),
                        singleton_candidates=new_singletons,
                        workers=workers,
                    )
                    all_pred_constraints.extend(l2.constraints)
                    all_pred_must_hold.extend(l2.must_hold)
                    all_pred_ledger.extend(l2.relations_ledger)
                    probes_executed += l2.probes_executed
                    probes_confirmed += l2.probes_confirmed_conflicts
                    audited_singletons.update(new_singletons)

            clean_cons = _remove_dep_cycles(all_pred_constraints)
            if use_cdcl:
                vis_interaction_edges = [(e.pr_a, e.pr_b) for e in cur_edges]
                proposal, _ = learner.solve_batch_with_cdcl(
                    available=avail,
                    already_merged=merged,
                    base_constraints=clean_cons,
                    base_must_hold=all_pred_must_hold,
                    gate_fn=ctx["public_ci"],
                    max_gate_queries=ci_budget,
                    visible_interaction_edges=vis_interaction_edges,
                )
                return {"merge": proposal, "defer": []}

            # Open-loop MILP without L4 CDCL gate feedback
            plan = solve_hypergraph_milp(
                prs=seen_prs,
                constraints=clean_cons,
                must_hold=all_pred_must_hold,
                locked_merged=merged,
            )
            prop = [p for p in plan.ordered_merge_plan if p in set(avail) and p not in merged]
            return {"merge": prop, "defer": []}

    rres = rolling.run_rolling(gold, part, policy, variant="buffered", B=4, T=16)
    if ci_budget is not None and arm not in ("hypermerge_no_cdcl", "llm_direct_generic"):
        assert rres.public_ci_query_count <= ci_budget, (
            f"Hard CI budget violation: arm={arm}, sample={sample_id}, "
            f"used={rres.public_ci_query_count}, cap={ci_budget}"
        )
        assert rres.public_rejection_count == 0, (
            f"Commit-gate rejection on CI-gated arm={arm}, sample={sample_id}, budget={ci_budget}"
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

    l1_pruning_rate = (
        round(100.0 * (1.0 - final_l1_edges_kept / possible_pairs), 2)
        if arm not in ("fifo", "ci_fixedpoint", "llm_direct_generic")
        else 0.0
    )
    learned_clauses = len(learner.learned_constraints) if arm not in ("fifo", "ci_fixedpoint", "llm_direct_generic") else 0

    sgy = float(rscore["agent_feasible_score"]) / max(1, oracle_opt) if rscore["all_prefix_safe"] else 0.0
    in_tok = backend.usage.input_tokens - usage_before[0]
    out_tok = backend.usage.output_tokens - usage_before[1]
    llm_calls = backend.usage.calls - usage_before[2]
    llm_errs = backend.usage.errors - usage_before[3]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Store compact predicted graph on LLM arms for zero-cost offline CI-budget sensitivity sweeps
    saved_graph = None
    if arm in ("hypermerge_core", "hypermerge_full", "hypermerge_unsliced"):
        saved_graph = {
            "constraints": _remove_dep_cycles(all_pred_constraints),
            "must_hold": all_pred_must_hold,
        }

    quant_val, prec_val = _infer_precision_meta(backend.model, quantization, precision)
    row_meta = dict(meta or {})
    row_meta["quantization"] = quant_val
    row_meta["precision"] = prec_val
    row_meta["l15_language"] = repo_cg.primary_language if repo_cg is not None else None
    row_meta["l15_indexed_files"] = repo_cg.indexed_files if repo_cg is not None else 0
    row_meta["ci_budget"] = ci_budget

    return {
        "track": track,
        "sample_id": sample_id,
        "model": backend.model,
        "quantization": quant_val,
        "precision": prec_val,
        "arm": arm,
        "seed": seed,
        "n_prs": n_prs,
        "batch_k": batch_k,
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
        "l1_edges_kept": final_l1_edges_kept,
        "l1_pruning_rate_pct": l1_pruning_rate,
        "probes_executed": probes_executed,
        "probes_confirmed": probes_confirmed,
        "cdcl_learned_clauses": learned_clauses,
        "predicted_relations_count": len(all_pred_ledger),
        "llm_calls": llm_calls,
        "llm_errors": llm_errs,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_ms": latency_ms,
        "meta": row_meta,
        "pred_graph": saved_graph,
        "error": None,
        "timestamp": int(time.time()),
    }


def load_track_instances(track: str, dry_run: bool, seed: int) -> list[dict[str, Any]]:
    instances: list[dict[str, Any]] = []
    if track == "bulkpr":
        pools_dir = BULKPR_ROOT / "data" / "pools"
        raw_pools = load_public_pools(pools_dir)
        preferred = ["attrs", "click", "chi", "eino", "zod"]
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
        ms_root = PAPER_DIR / "data" / "sandboxes" / "mergestorm_v3"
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
    parser = argparse.ArgumentParser(description="HyperMerge v3 zero-lookahead resumable evaluation runner")
    parser.add_argument("--track", choices=["bulkpr", "mergestorm"], default="bulkpr")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[
            "fifo",
            "ci_fixedpoint",
            "file_overlap",
            "l1_l3_l4_zero_llm",
            "llm_direct_generic",
            "hypermerge_no_cdcl",
            "hypermerge_core",
            "hypermerge_full",
        ],
        help="Evaluation arms to execute",
    )
    parser.add_argument("--output", type=Path, default=PAPER_DIR / "data" / "eval_results.jsonl")
    parser.add_argument("--model", type=str, default="dry-run-symbolic")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP workers for vLLM batching")
    parser.add_argument("--ci-budget", type=int, default=None, help="Optional hard cap on public_ci queries")
    parser.add_argument("--quantization", type=str, default=None, help="Explicit quantization metadata (e.g., awq, none)")
    parser.add_argument("--precision", type=str, default=None, help="Explicit precision metadata (e.g., '4-bit AWQ', 'BF16')")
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
                        ci_budget=args.ci_budget,
                        quantization=args.quantization,
                        precision=args.precision,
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
                    f"[{args.track}] {inst['sample_id']:14s} | {arm:19s} | "
                    f"RDS={100*(rec.get('rds') or 0):5.1f}% | SGY={100*(rec.get('global_sgy') or 0):5.1f}% | "
                    f"CIQ={rec.get('public_ci_queries', 0):3d} | Pruned={rec.get('l1_pruning_rate_pct', 0):5.1f}% | err={rec.get('error')}",
                    flush=True,
                )

    print(f"[DONE] track={args.track} model={backend.model} newly_ran={newly_ran} output={args.output}")


if __name__ == "__main__":
    main()
