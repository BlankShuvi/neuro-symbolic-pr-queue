"""
Layer 3 & Layer 4: Exact Hypergraph MILP Merge Planner (HiGHS via scipy) + CDCL Feedback Loop.

Encodes all 7 BulkPR-Bench relation families into an exact Mixed-Integer Linear Program:
  1. forbidden_set / high_order_conflict:  sum(x_i for i in H) <= |H| - 1
  2. duplicate_group:                      sum(x_i for i in G) <= 1
  3. depends_on (source requires target):  x_source - x_target <= 0
  4. all_or_none_group / require_set:      x_{r_0} - x_{r_k} == 0  for all k
  5. must_hold / forced_reject:            x_p == 0
  6. supersedes (new, old):                x_old == 0 (strict_obsolete) or x_new + x_old <= 1
  7. CDCL learned nogood clauses:          sum(x_i for i in F) <= |F| - 1

Returns a provably optimal safe merge subset plus a valid topological execution order.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass
class HypergraphPlan:
    selected: list[str]
    ordered_merge_plan: list[str]
    atomic_batches: list[list[str]]
    objective_value: float
    solve_time_ms: float
    status: str
    is_optimal: bool


def solve_hypergraph_milp(
    prs: list[str],
    constraints: list[dict[str, Any]],
    must_hold: list[dict[str, Any]] | None = None,
    *,
    weights: dict[str, float] | None = None,
    locked_merged: set[str] | None = None,
    locked_rejected: set[str] | None = None,
) -> HypergraphPlan:
    """
    Solve maximum-weight safe subset over typed PR relation hypergraph using HiGHS MILP.

    Deterministic tie-breaking ensures identical results across runs and Python hash seeds.
    """
    t0 = time.perf_counter()
    ordered_prs = sorted(set(prs))
    n = len(ordered_prs)
    if n == 0:
        return HypergraphPlan([], [], [], 0.0, 0.0, "empty", True)

    idx = {p: i for i, p in enumerate(ordered_prs)}
    locked_in = set(locked_merged or ())
    locked_out = set(locked_rejected or ())

    # Bounds: x_i in [0, 1] binary
    lb = np.zeros(n, dtype=float)
    ub = np.ones(n, dtype=float)

    for p in locked_in:
        if p in idx:
            lb[idx[p]] = 1.0
    for p in locked_out:
        if p in idx:
            ub[idx[p]] = 0.0
    for m in (must_hold or []):
        p = m.get("pr") if isinstance(m, dict) else m
        if p in idx:
            ub[idx[p]] = 0.0

    # Objective: maximize sum(w_i * x_i) => minimize -sum(w_i * x_i)
    # Add tiny deterministic lexicographic epsilon (<= 1e-6 total) for stable tie-breaking
    c_obj = np.zeros(n, dtype=float)
    for i, p in enumerate(ordered_prs):
        w = float(weights.get(p, 1.0)) if weights else 1.0
        c_obj[i] = -(w + 1e-7 * (n - i) / max(1, n))

    # Build sparse linear constraints row by row
    rows_A: list[np.ndarray] = []
    rows_lb: list[float] = []
    rows_ub: list[float] = []

    def add_row(coeffs: dict[int, float], row_lb: float, row_ub: float) -> None:
        if not coeffs:
            return
        row = np.zeros(n, dtype=float)
        for col, val in coeffs.items():
            row[col] += val
        rows_A.append(row)
        rows_lb.append(row_lb)
        rows_ub.append(row_ub)

    for con in constraints:
        ctype = str(con.get("type", "")).lower()
        if ctype in ("forbidden_set", "high_order_conflict", "conflict"):
            members = [m for m in con.get("members", []) if m in idx]
            unique_m = sorted(set(members))
            if unique_m:
                add_row({idx[m]: 1.0 for m in unique_m}, -np.inf, float(len(unique_m) - 1))

        elif ctype in ("duplicate_group", "duplicate"):
            members = sorted(set(m for m in con.get("members", []) if m in idx))
            if len(members) >= 2:
                add_row({idx[m]: 1.0 for m in members}, -np.inf, 1.0)

        elif ctype == "depends_on":
            src, tgt = con.get("source"), con.get("target")
            if src in idx and tgt in idx and src != tgt:
                # x_src - x_tgt <= 0  (if src merged, tgt must be merged)
                add_row({idx[src]: 1.0, idx[tgt]: -1.0}, -np.inf, 0.0)

        elif ctype in ("all_or_none_group", "require_set", "all_or_none"):
            members = sorted(set(m for m in con.get("members", []) if m in idx))
            if len(members) >= 2:
                anchor = idx[members[0]]
                for m in members[1:]:
                    add_row({anchor: 1.0, idx[m]: -1.0}, 0.0, 0.0)

        elif ctype == "supersedes":
            new_pr, old_pr = con.get("new"), con.get("old")
            mode = con.get("mode", "strict_obsolete")
            if mode == "strict_obsolete":
                if old_pr in idx:
                    ub[idx[old_pr]] = 0.0
            else:
                if new_pr in idx and old_pr in idx and new_pr != old_pr:
                    add_row({idx[new_pr]: 1.0, idx[old_pr]: 1.0}, -np.inf, 1.0)
                    c_obj[idx[new_pr]] -= 1e-5  # prefer newer PR on ties

    # Guard against infeasible lb > ub (e.g., locked_in conflicted with forced_zero)
    if np.any(lb > ub):
        dt = (time.perf_counter() - t0) * 1000.0
        return HypergraphPlan([], [], [], 0.0, round(dt, 3), "infeasible_bounds", False)

    integrality = np.ones(n, dtype=int)
    bounds = Bounds(lb=lb, ub=ub)
    lin_cons = (
        LinearConstraint(np.vstack(rows_A), lb=np.array(rows_lb), ub=np.array(rows_ub))
        if rows_A
        else None
    )

    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=lin_cons)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if not res.success or res.x is None:
        return HypergraphPlan([], [], [], 0.0, dt_ms, f"solver_failed:{res.message}", False)

    selected = [ordered_prs[i] for i in range(n) if res.x[i] >= 0.5]
    ordered, atomic_batches = order_selected_prs(selected, constraints)
    return HypergraphPlan(
        selected=selected,
        ordered_merge_plan=ordered,
        atomic_batches=atomic_batches,
        objective_value=float(len(selected)),
        solve_time_ms=dt_ms,
        status="optimal",
        is_optimal=True,
    )


def order_selected_prs(
    selected: list[str],
    constraints: list[dict[str, Any]],
) -> tuple[list[str], list[list[str]]]:
    """
    Compute an executable topological merge order over selected PRs respecting `depends_on`
    (target before source) and bundling `all_or_none_group` members into atomic batches.
    """
    sel_set = set(selected)
    if not sel_set:
        return [], []

    # 1. Union-Find to contract all_or_none groups into atomic super-nodes
    parent = {p: p for p in sel_set}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for con in constraints:
        ctype = str(con.get("type", "")).lower()
        if ctype in ("all_or_none_group", "require_set", "all_or_none"):
            ms = [m for m in con.get("members", []) if m in sel_set]
            for m in ms[1:]:
                union(ms[0], m)

    groups: dict[str, list[str]] = {}
    for p in sorted(sel_set):
        groups.setdefault(find(p), []).append(p)

    # 2. Build dependency edges between super-nodes (prereq -> dependent)
    deps_of: dict[str, set[str]] = {g: set() for g in groups}
    intra_deps: dict[str, set[str]] = {p: set() for p in sel_set}
    for con in constraints:
        if str(con.get("type", "")).lower() == "depends_on":
            src, tgt = con.get("source"), con.get("target")
            if src in sel_set and tgt in sel_set and src != tgt:
                intra_deps[src].add(tgt)
                g_src, g_tgt = find(src), find(tgt)
                if g_src != g_tgt:
                    deps_of[g_src].add(g_tgt)

    # 3. Deterministic Kahn topological sort across super-nodes
    done_groups: set[str] = set()
    pending_groups = sorted(groups.keys())
    atomic_batches: list[list[str]] = []
    linear_order: list[str] = []

    while pending_groups:
        ready = next((g for g in pending_groups if deps_of[g] <= done_groups), None)
        if ready is None:
            # Break cycle defensively (can happen only on noisy predicted edges)
            ready = pending_groups[0]
        pending_groups.remove(ready)
        done_groups.add(ready)

        # Topo-sort inside atomic group too
        members = groups[ready]
        batch_ordered: list[str] = []
        done_m: set[str] = set(linear_order)
        rem_m = sorted(members)
        while rem_m:
            m_ready = next((m for m in rem_m if (intra_deps[m] & set(members)) <= done_m), rem_m[0])
            rem_m.remove(m_ready)
            done_m.add(m_ready)
            batch_ordered.append(m_ready)
        atomic_batches.append(batch_ordered)
        linear_order.extend(batch_ordered)

    return linear_order, atomic_batches


def _incident_prs_from_graph(
    constraints: list[dict[str, Any]],
    must_hold: list[dict[str, Any]],
    visible_interaction_edges: Iterable[tuple[str, str]] | None = None,
) -> set[str]:
    """Return all PR IDs with degree >= 1 in visible predicted/learned constraints or static L1/L1.5 edges."""
    inc: set[str] = set()
    for c in constraints:
        ctype = str(c.get("type", "")).lower()
        if ctype == "depends_on":
            if c.get("source"):
                inc.add(str(c["source"]))
            if c.get("target"):
                inc.add(str(c["target"]))
        elif ctype == "supersedes":
            if c.get("new"):
                inc.add(str(c["new"]))
            if c.get("old"):
                inc.add(str(c["old"]))
        elif "members" in c:
            for m in c.get("members", []):
                inc.add(str(m))
        elif c.get("pr"):
            inc.add(str(c["pr"]))
    for h in must_hold:
        pr = h.get("pr") if isinstance(h, dict) else h
        if pr:
            inc.add(str(pr))
    if visible_interaction_edges is not None:
        for a, b in visible_interaction_edges:
            inc.add(str(a))
            inc.add(str(b))
    return inc


@dataclass
class CDCLClauseLearner:
    """
    Layer 4: Budget-Adaptive Conflict-Driven Clause Learning (CDCL) over a rolling public/probe CI gate.

    Properties:
      1. Uniform strict budget contract: when `max_gate_queries is not None`, NEVER exceeds
         `max_gate_queries` and ONLY returns PRs verified to pass `gate_fn` (so B=0 returns []).
      2. Isolated-PR fast-path (zero lookahead): tests degree-0 units in the visible interaction
         graph together in 1 query and locks them into `accepted` on pass.
      3. QuickXplain binary-split shrinking (Junker 2004) with zero-extra-query retention of
         the largest gate-certified safe subset if budget expires mid-search.
      4. Analytical budget-threshold fallback: whenever remaining budget
         `rem < ceil(log2(max(2, len(units)))) + 1`, retains already-verified `accepted` PRs
         and greedily verifies remaining MILP-ordered atomic units until budget expires.
    """
    learned_constraints: list[dict[str, Any]] = field(default_factory=list)
    gate_queries: int = 0
    replan_rounds: int = 0

    def _isolate_minimal_conflict_with_cert(
        self,
        already_merged: set[str],
        failing_batch: list[str],
        gate_fn,
        *,
        atomic_groups: list[list[str]] | None = None,
        max_gate_queries: int | None = None,
    ) -> tuple[list[str], list[str], bool]:
        """
        Sound 1-minimal failing subset isolation relative to `already_merged`
        using QuickXplain binary-split shrinking (Junker 2004), achieving
        O(k log(N/k)) gate queries instead of O(N) linear deletion.

        Returns `(minimal_bad_subset, best_passing_extra_prs, budget_exhausted)`:
          - `best_passing_extra_prs`: largest subset of `failing_batch` whose union with
            `already_merged` passed `gate_fn` during QuickXplain (zero extra queries).
          - `budget_exhausted`: True if `max_gate_queries` stopped QuickXplain early.
        """
        units: list[list[str]] = (
            [list(g) for g in atomic_groups if g]
            if atomic_groups
            else [[p] for p in failing_batch]
        )
        if len(units) <= 1:
            return [p for u in units for p in u], [], False

        best_passing: list[str] = []
        budget_hit = False

        def _is_failing(unit_subset: list[list[str]]) -> bool:
            nonlocal best_passing, budget_hit
            if max_gate_queries is not None and self.gate_queries >= max_gate_queries:
                budget_hit = True
                return False
            flat_list = [p for u in unit_subset for p in u]
            self.gate_queries += 1
            ok, _ = gate_fn(already_merged | set(flat_list))
            if ok:
                if len(flat_list) > len(best_passing):
                    best_passing = flat_list
                return False
            return True

        def _qx(bg: list[list[str]], delta: list[list[str]], cand: list[list[str]]) -> list[list[str]]:
            nonlocal budget_hit
            # Invariant: `bg ∪ cand` is failing. Returns a 1-minimal subset of `cand`
            # that still fails together with `bg`.
            if delta and _is_failing(bg):
                return []
            if budget_hit:
                return list(cand)
            if len(cand) <= 1:
                return list(cand)
            if max_gate_queries is not None and self.gate_queries >= max_gate_queries:
                budget_hit = True
                return list(cand)
            mid = len(cand) // 2
            c1, c2 = cand[:mid], cand[mid:]
            d2 = _qx(bg + c1, c1, c2)
            if budget_hit:
                return d2 + c1
            d1 = _qx(bg + d2, d2, c1)
            return d1 + d2

        core = _qx([], [], units)
        if not core:
            core = units
        return sorted(p for u in core for p in u), best_passing, budget_hit

    def isolate_minimal_conflict(
        self,
        already_merged: set[str],
        failing_batch: list[str],
        gate_fn,
        *,
        atomic_groups: list[list[str]] | None = None,
        max_gate_queries: int | None = None,
    ) -> list[str]:
        """Backwards-compatible wrapper returning the isolated minimal failing subset."""
        core, _, _ = self._isolate_minimal_conflict_with_cert(
            already_merged,
            failing_batch,
            gate_fn,
            atomic_groups=atomic_groups,
            max_gate_queries=max_gate_queries,
        )
        return core

    def solve_batch_with_cdcl(
        self,
        available: list[str],
        already_merged: set[str],
        base_constraints: list[dict[str, Any]],
        base_must_hold: list[dict[str, Any]],
        gate_fn,
        *,
        max_rounds: int = 32,
        max_gate_queries: int | None = None,
        visible_interaction_edges: Iterable[tuple[str, str]] | None = None,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """
        Iteratively plan a safe maximal subset of `available` via MILP, test against `gate_fn`,
        and learn nogood clauses on failure using isolated-PR fast-path + QuickXplain +
        analytical budget-threshold greedy fallback.

        Strict budget guarantee: when `max_gate_queries is not None`, ONLY PRs verified to pass
        `gate_fn` within `max_gate_queries` are returned (so `max_gate_queries == 0` returns `[]`).
        """
        if max_gate_queries is not None and self.gate_queries >= max_gate_queries:
            return [], self.learned_constraints

        local_cons = list(base_constraints) + [
            c for c in self.learned_constraints if c.get("type") != "must_hold"
        ]
        local_hold = list(base_must_hold) + [
            c for c in self.learned_constraints if c.get("type") == "must_hold"
        ]
        avail_set = set(available)
        universe = sorted(avail_set | set(already_merged))
        vis_edges_list = list(visible_interaction_edges) if visible_interaction_edges is not None else None

        accepted: list[str] = []
        accepted_set: set[str] = set()
        isolated_fastpath_done = False

        def _rem() -> int | None:
            if max_gate_queries is None:
                return None
            return max(0, max_gate_queries - self.gate_queries)

        def _qx_min_queries(n_units: int) -> int:
            return math.ceil(math.log2(max(2, n_units))) + 1

        def _record_clause(bad_subset: list[str]) -> None:
            if not bad_subset:
                return
            if len(bad_subset) == 1:
                clause = {"type": "must_hold", "pr": bad_subset[0], "source": "cdcl_gate"}
                local_hold.append(clause)
            else:
                clause = {"type": "forbidden_set", "members": sorted(bad_subset), "source": "cdcl_gate"}
                local_cons.append(clause)
            self.learned_constraints.append(clause)

        def _ordered_accepted() -> list[str]:
            if not accepted:
                return []
            ordered_acc, _ = order_selected_prs(accepted, local_cons)
            return [p for p in ordered_acc if p in accepted_set]

        def _greedy_verify_units(rem_units: list[list[str]]) -> list[str]:
            """Greedily verify MILP-ordered atomic units one-by-one while budget allows."""
            for unit in rem_units:
                if max_gate_queries is not None and self.gate_queries >= max_gate_queries:
                    break
                unit_new = [p for p in unit if p in avail_set and p not in already_merged and p not in accepted_set]
                if not unit_new:
                    continue
                self.gate_queries += 1
                ok_u, _ = gate_fn(already_merged | accepted_set | set(unit_new))
                if ok_u:
                    accepted.extend(unit_new)
                    accepted_set.update(unit_new)
                elif len(unit_new) == 1:
                    _record_clause(unit_new)
            return _ordered_accepted()

        for _ in range(max_rounds):
            if max_gate_queries is not None and self.gate_queries >= max_gate_queries:
                break

            self.replan_rounds += 1
            locked_now = already_merged | accepted_set
            plan = solve_hypergraph_milp(
                prs=universe,
                constraints=local_cons,
                must_hold=local_hold,
                locked_merged=locked_now,
            )
            if not plan.is_optimal:
                break

            units: list[list[str]] = []
            for batch in plan.atomic_batches:
                u = [p for p in batch if p in avail_set and p not in locked_now]
                if u:
                    units.append(u)
            if not units:
                break

            # 1. Isolated-PR fast-path: test degree-0 visible units together in 1 query first
            if not isolated_fastpath_done:
                isolated_fastpath_done = True
                incident_prs = _incident_prs_from_graph(local_cons, local_hold, vis_edges_list)
                iso_units = [u for u in units if len(u) == 1 and u[0] not in incident_prs]
                inter_units = [u for u in units if not (len(u) == 1 and u[0] not in incident_prs)]

                if iso_units and inter_units:
                    iso_prs = [u[0] for u in iso_units]
                    self.gate_queries += 1
                    ok_iso, _ = gate_fn(locked_now | set(iso_prs))
                    if ok_iso:
                        accepted.extend(iso_prs)
                        accepted_set.update(iso_prs)
                        continue

                    rem_after_iso = _rem()
                    if rem_after_iso is not None and rem_after_iso == 0:
                        break
                    if len(iso_units) == 1:
                        _record_clause(iso_prs)
                        continue
                    if rem_after_iso is not None and rem_after_iso < _qx_min_queries(len(iso_units)):
                        return _greedy_verify_units(iso_units + inter_units), self.learned_constraints

                    bad_iso, best_iso, hit = self._isolate_minimal_conflict_with_cert(
                        locked_now,
                        iso_prs,
                        gate_fn,
                        atomic_groups=iso_units,
                        max_gate_queries=max_gate_queries,
                    )
                    if hit:
                        if best_iso:
                            for p in best_iso:
                                if p not in accepted_set:
                                    accepted.append(p)
                                    accepted_set.add(p)
                        break
                    _record_clause(bad_iso)
                    isolated_fastpath_done = False
                    continue

            # 2. Main batch test + QuickXplain / analytical budget-threshold fallback
            rem_now = _rem()
            if rem_now is not None and rem_now == 0:
                break

            proposal = [p for u in units for p in u]
            self.gate_queries += 1
            ok, _ = gate_fn(locked_now | set(proposal))
            if ok:
                accepted.extend(proposal)
                accepted_set.update(proposal)
                break

            rem_after = _rem()
            if rem_after is not None and rem_after == 0:
                break
            if len(units) == 1:
                _record_clause(proposal)
                continue

            if rem_after is not None and rem_after < _qx_min_queries(len(units)):
                return _greedy_verify_units(units), self.learned_constraints

            bad_subset, best_extra, hit = self._isolate_minimal_conflict_with_cert(
                locked_now,
                proposal,
                gate_fn,
                atomic_groups=units,
                max_gate_queries=max_gate_queries,
            )
            if hit:
                if best_extra:
                    for p in best_extra:
                        if p not in accepted_set:
                            accepted.append(p)
                            accepted_set.add(p)
                break
            _record_clause(bad_subset)

        return _ordered_accepted(), self.learned_constraints
