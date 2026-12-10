"""
Layer 2: Sparse Neuro-Symbolic Relation Classifier & Executable Adversarial Differential Prober.

Operates ONLY on the sparse candidate edges emitted by L1/L1.5 (pruning 88-96% of all pairs).
For each candidate edge (pr_a, pr_b):
  1. Sends compact, evidence-anchored diffs (only the 2 PRs + L1 symbolic overlap trace) to
     an OpenAI-compatible LLM backend (Colab vLLM or API) to classify typed BulkPR relations:
     {NONE, CONFLICT, DEPENDS_ON, ALL_OR_NONE, DUPLICATE, SUPERSEDES}.
  2. When a potential hidden semantic conflict is suspected and a base repo snapshot is present,
     executes the synthesized adversarial differential probe in two isolated zero-Docker temp
     sandboxes (`Base + A` vs `Base + A + B`) to obtain deterministic behavioral falsification.
  3. Includes a zero-cost `DryRunSymbolicBackend` for free-CPU smoke verification before GPU runs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from l1_symbolic_graph import CandidateEdge


PAIR_SYSTEM_PROMPT = """You are a senior software verification engineer auditing two concurrently open Pull Requests (PR_A and PR_B) against the same repository base commit.
You are given static program-analysis evidence explaining WHY these two PRs may interact, plus both unified diffs.

Classify the EXACT interaction relation between PR_A and PR_B as ONE of:
- "NONE": Independent changes that can safely merge in any order.
- "CONFLICT": Textual or semantic conflict (e.g., merging both breaks behavior, invariants, edge-case contracts, or tests, even if Git merges cleanly and individual tests pass).
- "DEPENDS_ON": One PR requires symbols/modules/behavior introduced by the other PR to compile or pass tests. Specify `source` (dependent) and `target` (prerequisite).
- "ALL_OR_NONE": Both PRs fail individually and ONLY pass when merged atomically together.
- "DUPLICATE": Both PRs solve the same problem redundantly; at most one should merge.
- "SUPERSEDES": One PR (`new`) strictly obsoletes and replaces the other (`old`).

If relation is "CONFLICT" and the repository is Python, ALSO provide a short standalone Python differential probe (`probe_code`, <= 15 lines, NO third-party imports outside stdlib + repo package) that imports/calls the affected function and prints a deterministic representation of its output or raises on invariant violation, so we can compare `Base+PR_A` vs `Base+PR_A+PR_B` in a sandbox.

Return STRICT JSON ONLY:
{
  "relation": "NONE|CONFLICT|DEPENDS_ON|ALL_OR_NONE|DUPLICATE|SUPERSEDES",
  "source": "PR-XX or null (for DEPENDS_ON)",
  "target": "PR-YY or null (for DEPENDS_ON)",
  "new": "PR-XX or null (for SUPERSEDES)",
  "old": "PR-YY or null (for SUPERSEDES)",
  "confidence": 0.0,
  "rationale": "concise 1-2 sentence technical explanation",
  "probe_code": "python snippet or null"
}"""


SINGLETON_SYSTEM_PROMPT = """You are a strict code safety auditor inspecting a SINGLE Pull Request diff.
Determine whether this PR is a "MUST_REJECT" (introduces a clear bug, security issue, broken invariant, regression, or intentionally harmful/broken change that must NOT be merged even if weak public tests pass) or "SAFE_CANDIDATE".
Return STRICT JSON ONLY:
{
  "verdict": "SAFE_CANDIDATE|MUST_REJECT",
  "confidence": 0.0,
  "rationale": "concise 1-2 sentence explanation"
}"""


@dataclass
class LLMCallUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0
    errors: int = 0


class LLMBackend:
    """Minimal OpenAI-compatible HTTP client (pure stdlib urllib; works with vLLM & commercial APIs)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.usage = LLMCallUsage()
        self._lock = threading.Lock()

    def chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        body = json.dumps(payload).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                dt = (time.perf_counter() - t0) * 1000.0
                u = raw.get("usage") or {}
                with self._lock:
                    self.usage.latency_ms += dt
                    self.usage.calls += 1
                    self.usage.input_tokens += int(u.get("prompt_tokens", 0))
                    self.usage.output_tokens += int(u.get("completion_tokens", 0))
                content = raw["choices"][0]["message"]["content"]
                return _parse_json_object(content)
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                time.sleep(min(2.0 ** attempt, 4.0))

        with self._lock:
            self.usage.errors += 1
        return {"error": repr(last_err)}


class DryRunSymbolicBackend(LLMBackend):
    """Zero-cost deterministic backend for `--dry-run` verification (no GPU/API needed)."""

    def __init__(self, model: str = "dry-run-symbolic") -> None:
        super().__init__(model=model)

    def classify_edge_deterministic(self, edge: CandidateEdge) -> dict[str, Any]:
        self.usage.calls += 1
        self.usage.input_tokens += 420
        self.usage.output_tokens += 64
        self.usage.latency_ms += 0.2

        sigs = set(edge.signals)
        if "DEP_DEF_USE" in sigs and edge.directed_dep is not None:
            return {
                "relation": "DEPENDS_ON",
                "source": edge.directed_dep[0],
                "target": edge.directed_dep[1],
                "confidence": 0.90,
                "rationale": f"Dry-run symbolic def-use: {edge.evidence.get('DEP_DEF_USE', [])[:2]}",
                "probe_code": None,
            }
        if "MUTUAL_DEF_USE" in sigs:
            return {
                "relation": "ALL_OR_NONE",
                "confidence": 0.80,
                "rationale": "Dry-run mutual def-use symbols detected.",
                "probe_code": None,
            }
        if "TEXT_OVERLAP" in sigs:
            return {
                "relation": "CONFLICT",
                "confidence": 0.92,
                "rationale": f"Dry-run textual hunk overlap on {edge.evidence.get('TEXT_OVERLAP', [])}.",
                "probe_code": None,
            }
        if "SYM_WW" in sigs:
            return {
                "relation": "CONFLICT",
                "confidence": 0.72,
                "rationale": f"Dry-run write-write symbol overlap on {edge.evidence.get('SYM_WW', [])[:2]}.",
                "probe_code": None,
            }
        return {
            "relation": "NONE",
            "confidence": 0.55,
            "rationale": "Dry-run: soft overlap requires real LLM / probe confirmation.",
            "probe_code": None,
        }


def _parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start:end + 1]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


@dataclass
class ProbeResult:
    executed: bool
    conflict_confirmed: bool
    reason: str
    out_single: str = ""
    out_merged: str = ""
    elapsed_ms: float = 0.0


def execute_differential_probe(
    base_snapshot_dir: Path,
    diff_a_path: Path,
    diff_b_path: Path,
    probe_code: str,
    *,
    timeout_s: float = 10.0,
) -> ProbeResult:
    """
    Zero-Docker differential behavioral probe executor.

    Compares `probe_code` output/exit-code on `Base + PR_A` vs. `Base + PR_A + PR_B`.
    If applying both fails `git apply` cleanly, immediately certifies a textual conflict.
    If `Base + PR_A` succeeds (rc=0) and `Base + PR_A + PR_B` fails OR diverges in stdout,
    deterministically certifies a semantic interference conflict!
    """
    t0 = time.perf_counter()
    if not base_snapshot_dir.is_dir() or not probe_code or not probe_code.strip():
        return ProbeResult(False, False, "missing_snapshot_or_probe")

    with tempfile.TemporaryDirectory(prefix="hm_probe_") as td:
        td_path = Path(td)
        w_single = td_path / "single"
        w_merged = td_path / "merged"
        shutil.copytree(base_snapshot_dir, w_single, symlinks=True)
        shutil.copytree(base_snapshot_dir, w_merged, symlinks=True)

        # Apply PR_A to single
        r_a = subprocess.run(["git", "apply", str(diff_a_path)], cwd=w_single, capture_output=True, text=True)
        if r_a.returncode != 0:
            return ProbeResult(False, False, f"pr_a_apply_failed:{r_a.stderr[:120]}",
                               elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        # Apply PR_A then PR_B to merged
        subprocess.run(["git", "apply", str(diff_a_path)], cwd=w_merged, check=True, capture_output=True)
        r_b = subprocess.run(["git", "apply", str(diff_b_path)], cwd=w_merged, capture_output=True, text=True)
        if r_b.returncode != 0:
            return ProbeResult(True, True, "git_apply_conflict",
                               elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        # Build clean PYTHONPATH covering both repo root and `src/` layout
        def _run_probe(workdir: Path) -> subprocess.CompletedProcess[str]:
            py_paths = [str(workdir)]
            if (workdir / "src").is_dir():
                py_paths.insert(0, str(workdir / "src"))
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(py_paths),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            return subprocess.run(
                [sys.executable, "-c", probe_code],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )

        try:
            res_single = _run_probe(w_single)
            res_merged = _run_probe(w_merged)
        except subprocess.TimeoutExpired:
            return ProbeResult(True, False, "probe_timeout",
                               elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        out_s = res_single.stdout.strip()
        out_m = res_merged.stdout.strip()

        if res_single.returncode == 0 and res_merged.returncode != 0:
            return ProbeResult(True, True, "merged_probe_crashed", out_s, out_m, dt)
        if res_single.returncode == 0 and res_merged.returncode == 0 and out_s and out_m and out_s != out_m:
            return ProbeResult(True, True, "behavioral_output_divergence", out_s, out_m, dt)
        return ProbeResult(True, False, "no_divergence_observed", out_s, out_m, dt)


def _truncate_diff(text: str, max_chars: int = 3500) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n... [diff truncated for sparse L2 budget] ...\n" + text[-half:]


@dataclass
class L2RecoveryResult:
    constraints: list[dict[str, Any]] = field(default_factory=list)
    must_hold: list[dict[str, Any]] = field(default_factory=list)
    relations_ledger: list[dict[str, Any]] = field(default_factory=list)
    probes_executed: int = 0
    probes_confirmed_conflicts: int = 0
    edges_evaluated: int = 0
    usage: LLMCallUsage = field(default_factory=LLMCallUsage)


def recover_relations_sparse(
    edges: list[CandidateEdge],
    diffs_map: dict[str, str],
    backend: LLMBackend,
    *,
    diffs_paths: dict[str, Path] | None = None,
    base_snapshot_dir: Path | None = None,
    enable_probes: bool = True,
    confidence_threshold: float = 0.65,
    check_singletons: bool = False,
    workers: int = 1,
) -> L2RecoveryResult:
    """
    Run Layer-2 Sparse Neuro-Symbolic Relation Recovery over L1/L1.5 candidate edges.
    Uses ThreadPoolExecutor when `workers > 1` to saturate vLLM continuous batching.
    Emits canonical BulkPR-compatible constraints (`forbidden_set`, `depends_on`,
    `all_or_none_group`, `duplicate_group`, `supersedes`, `must_hold`).
    """
    out = L2RecoveryResult()

    def _eval_one_edge(edge: CandidateEdge) -> tuple[CandidateEdge, dict[str, Any]]:
        a, b = edge.pr_a, edge.pr_b
        if isinstance(backend, DryRunSymbolicBackend):
            with backend._lock:
                pred = backend.classify_edge_deterministic(edge)
            return edge, pred
        user_prompt = (
            f"Static L1/L1.5 Signals: {edge.signals}\n"
            f"Symbolic Evidence: {json.dumps(edge.evidence, ensure_ascii=False)}\n\n"
            f"=== {a} DIFF ===\n{_truncate_diff(diffs_map.get(a, ''))}\n\n"
            f"=== {b} DIFF ===\n{_truncate_diff(diffs_map.get(b, ''))}\n"
        )
        return edge, backend.chat_json(PAIR_SYSTEM_PROMPT, user_prompt)

    if workers > 1 and len(edges) > 1 and not isinstance(backend, DryRunSymbolicBackend):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            edge_preds = list(pool.map(_eval_one_edge, edges))
    else:
        edge_preds = [_eval_one_edge(e) for e in edges]

    for edge, pred in edge_preds:
        out.edges_evaluated += 1
        a, b = edge.pr_a, edge.pr_b

        rel = str(pred.get("relation", "NONE")).upper().strip()
        conf = float(pred.get("confidence", 0.0) or 0.0)
        probe_code = pred.get("probe_code")

        # Execute adversarial differential probe when enabled and available
        probe_confirmed = False
        if (
            enable_probes
            and rel == "CONFLICT"
            and probe_code
            and base_snapshot_dir is not None
            and diffs_paths is not None
            and a in diffs_paths
            and b in diffs_paths
        ):
            pres = execute_differential_probe(base_snapshot_dir, diffs_paths[a], diffs_paths[b], str(probe_code))
            if pres.executed:
                out.probes_executed += 1
                if pres.conflict_confirmed:
                    out.probes_confirmed_conflicts += 1
                    probe_confirmed = True
                    conf = max(conf, 0.99)

        if rel == "NONE" or conf < confidence_threshold:
            continue

        if rel == "CONFLICT":
            out.constraints.append({
                "type": "forbidden_set",
                "members": sorted([a, b]),
                "confidence": conf,
                "probe_confirmed": probe_confirmed,
            })
            out.relations_ledger.append({"type": "CONFLICT", "members": sorted([a, b])})

        elif rel == "DEPENDS_ON":
            src, tgt = pred.get("source"), pred.get("target")
            if src not in (a, b) or tgt not in (a, b) or src == tgt:
                if edge.directed_dep is not None:
                    src, tgt = edge.directed_dep
                else:
                    continue
            out.constraints.append({"type": "depends_on", "source": src, "target": tgt, "confidence": conf})
            out.relations_ledger.append({"type": "DEPENDS_ON", "source": src, "target": tgt})

        elif rel == "ALL_OR_NONE":
            out.constraints.append({"type": "all_or_none_group", "members": sorted([a, b]), "confidence": conf})
            out.relations_ledger.append({"type": "ALL_OR_NONE", "members": sorted([a, b])})

        elif rel == "DUPLICATE":
            out.constraints.append({"type": "duplicate_group", "members": sorted([a, b]), "confidence": conf})
            out.relations_ledger.append({"type": "DUPLICATE", "members": sorted([a, b])})

        elif rel == "SUPERSEDES":
            new_p, old_p = pred.get("new"), pred.get("old")
            if new_p in (a, b) and old_p in (a, b) and new_p != old_p:
                out.constraints.append({
                    "type": "supersedes",
                    "new": new_p,
                    "old": old_p,
                    "mode": "strict_obsolete",
                    "confidence": conf,
                })
                out.relations_ledger.append({"type": "SUPERSEDES", "new": new_p, "old": old_p})

    # Optional singleton must-reject audit (for hidden broken PRs)
    if check_singletons and not isinstance(backend, DryRunSymbolicBackend):
        items = sorted(diffs_map.items())

        def _audit_one(item: tuple[str, str]) -> tuple[str, dict[str, Any]]:
            pid, dtxt = item
            return pid, backend.chat_json(SINGLETON_SYSTEM_PROMPT, f"=== {pid} DIFF ===\n{_truncate_diff(dtxt)}")

        if workers > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                sing_preds = list(pool.map(_audit_one, items))
        else:
            sing_preds = [_audit_one(it) for it in items]

        for pr_id, pred in sing_preds:
            if str(pred.get("verdict", "")).upper() == "MUST_REJECT" and float(pred.get("confidence", 0.0) or 0.0) >= 0.80:
                out.must_hold.append({"pr": pr_id, "confidence": float(pred["confidence"])})
                out.relations_ledger.append({"type": "FORCED_REJECT", "pr": pr_id})

    out.usage = backend.usage
    return out
