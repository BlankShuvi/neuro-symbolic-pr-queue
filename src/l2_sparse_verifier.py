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
Static program analysis has selected (PR_A, PR_B) because their diffs share code symbols, call-graph paths, or package boundaries.

Inspect both unified diffs and the static evidence to classify the interaction relation between PR_A and PR_B as ONE of:
- "CONFLICT": Textual OR hidden cross-file semantic conflict where merging both breaks runtime behavior, contracts, invariants, or tests even if Git merges cleanly and individual PR tests pass. Check three general software-engineering interference classes:
  (1) Behavioral or Contract Interference: one PR modifies shared logic, defaults, return types/values, boundary conditions, units, error handling, or side effects relied upon by the other PR;
  (2) Interface or Export-Surface Incompatibility: one PR alters a module's public interface, exported symbols, or structural invariants consumed or checked by the other PR;
  (3) Incompatible State or Configuration: both PRs introduce conflicting invariants, keys, flags, or runtime state transitions.
- "DEPENDS_ON": One PR (`source`) requires symbols, modules, signatures, or behavior newly introduced by the other PR (`target`) to compile or pass tests.
- "ALL_OR_NONE": Both PRs fail individually (e.g., mutual dependencies or split implementation and tests) and only pass when merged atomically together.
- "DUPLICATE": Both PRs implement the same feature or utility redundantly or incompatibly; at most one should merge.
- "SUPERSEDES": One PR (`new`) strictly obsoletes and replaces the other (`old`).
- "NONE": Independent changes that can safely merge in any order.

If relation is "CONFLICT" and the repository is Python, ALSO provide a concise standalone Python differential probe (`probe_code`, <= 15 lines, stdlib + repo package only) that exercises the affected consumer/API on a concrete witness input and prints a deterministic output so we can compare `Base+PR_A`, `Base+PR_B`, and `Base+PR_A+PR_B`.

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


PROBE_REPAIR_PROMPT = """The Python differential probe you generated failed when executed on a single-PR sandbox.
Fix ONLY the import path, function signature, or syntax error using the traceback below, keeping the probe <= 15 lines and deterministic.
Return STRICT JSON ONLY: {"probe_code": "fixed python snippet"}"""


SINGLETON_SYSTEM_PROMPT = """You are a strict, high-precision code safety auditor inspecting a SINGLE Pull Request diff.
DEFAULT TO "SAFE_CANDIDATE". Output "MUST_REJECT" ONLY if the diff itself contains an unambiguous, self-contained defect:
- inverted arithmetic, boundary, or boolean logic,
- wrong constant or condition violating the function's documented contract,
- silent data corruption, crash, or security vulnerability.

CRITICAL: NEVER output "MUST_REJECT" merely because the diff imports a module or symbol not defined inside this diff (it may already exist in the base repo or come from a sibling DEPENDS_ON / ALL_OR_NONE PR), nor for style or missing-test comments.

If "MUST_REJECT" and Python, provide a <= 12-line standalone `witness_code` that asserts the documented contract (passes on Base or raises AssertionError on Base+PR).
Return STRICT JSON ONLY:
{
  "verdict": "SAFE_CANDIDATE|MUST_REJECT",
  "confidence": 0.0,
  "rationale": "concise 1-2 sentence explanation",
  "witness_code": "python snippet or null"
}"""


DIRECT_PLAN_SYSTEM_PROMPT = """You are a release engineer governing a batch of concurrently open Pull Requests against a shared repository trunk.
You are given the list of currently available PRs and concise summaries of their unified diffs.
Decide which PRs can be safely merged together and in what order (prerequisites before dependents, avoiding conflicting, duplicate, or broken PRs).

Return STRICT JSON ONLY:
{
  "merge": ["PR-01", "PR-02"],
  "rationale": "concise 1-2 sentence summary"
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
    clean_no_divergence: bool = False
    out_single: str = ""
    out_merged: str = ""
    stderr_hint: str = ""
    elapsed_ms: float = 0.0


def _run_python_in_sandbox(workdir: Path, code: str, timeout_s: float = 10.0) -> subprocess.CompletedProcess[str]:
    py_paths = [str(workdir)]
    if (workdir / "src").is_dir():
        py_paths.insert(0, str(workdir / "src"))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(py_paths),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def execute_differential_probe(
    base_snapshot_dir: Path,
    diff_a_path: Path,
    diff_b_path: Path,
    probe_code: str,
    *,
    timeout_s: float = 10.0,
) -> ProbeResult:
    """
    Bidirectional Zero-Docker differential behavioral probe executor.

    Tests BOTH directions:
      - Direction 1: `Base + PR_A` vs `Base + PR_A + PR_B`
      - Direction 2: `Base + PR_B` vs `Base + PR_A + PR_B`
    Handles asymmetric producer/consumer PRs (where only PR_A or only PR_B defines the consumer).
    Deterministically certifies a conflict if `git apply` fails in combination OR if either
    single-PR sandbox succeeds (`rc=0`) while the merged sandbox crashes (`rc!=0`) or produces
    divergent non-empty stdout. Sets `clean_no_divergence=True` only when at least one single-PR
    sandbox and the merged sandbox both succeeded cleanly with identical non-empty output.
    """
    t0 = time.perf_counter()
    if not base_snapshot_dir.is_dir() or not probe_code or not probe_code.strip():
        return ProbeResult(False, False, "missing_snapshot_or_probe")

    with tempfile.TemporaryDirectory(prefix="hm_probe_") as td:
        td_path = Path(td)
        w_a = td_path / "single_a"
        w_b = td_path / "single_b"
        w_ab = td_path / "merged_ab"
        shutil.copytree(base_snapshot_dir, w_a, symlinks=True)
        shutil.copytree(base_snapshot_dir, w_b, symlinks=True)
        shutil.copytree(base_snapshot_dir, w_ab, symlinks=True)

        ra_ok = subprocess.run(["git", "apply", str(diff_a_path)], cwd=w_a, capture_output=True, text=True).returncode == 0
        rb_ok = subprocess.run(["git", "apply", str(diff_b_path)], cwd=w_b, capture_output=True, text=True).returncode == 0
        if not ra_ok and not rb_ok:
            return ProbeResult(False, False, "both_single_apply_failed",
                               elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        # Apply A then B to merged sandbox (if either fails while both single apply ok -> git conflict)
        m1 = subprocess.run(["git", "apply", str(diff_a_path)], cwd=w_ab, capture_output=True, text=True)
        m2 = subprocess.run(["git", "apply", str(diff_b_path)], cwd=w_ab, capture_output=True, text=True) if m1.returncode == 0 else None
        if ra_ok and rb_ok and (m1.returncode != 0 or (m2 is not None and m2.returncode != 0)):
            return ProbeResult(True, True, "git_apply_conflict",
                               elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))
        if m1.returncode != 0 or m2 is None or m2.returncode != 0:
            return ProbeResult(False, False, "merged_apply_failed",
                               elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        try:
            res_a = _run_python_in_sandbox(w_a, probe_code, timeout_s) if ra_ok else None
            res_b = _run_python_in_sandbox(w_b, probe_code, timeout_s) if rb_ok else None
            res_ab = _run_python_in_sandbox(w_ab, probe_code, timeout_s)
        except subprocess.TimeoutExpired:
            return ProbeResult(True, False, "probe_timeout",
                               elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        out_ab = res_ab.stdout.strip()
        clean_matches = 0
        err_hints: list[str] = []

        for label, res_s in (("A", res_a), ("B", res_b)):
            if res_s is None:
                continue
            out_s = res_s.stdout.strip()
            if res_s.returncode == 0 and res_ab.returncode != 0:
                return ProbeResult(True, True, f"merged_probe_crashed_vs_{label}", False, out_s, out_ab, "", dt)
            if res_s.returncode == 0 and res_ab.returncode == 0:
                if out_s and out_ab and out_s != out_ab:
                    return ProbeResult(True, True, f"behavioral_divergence_vs_{label}", False, out_s, out_ab, "", dt)
                if out_s and out_s == out_ab:
                    clean_matches += 1
            elif res_s.returncode != 0 and res_s.stderr:
                err_hints.append(f"[{label}] {res_s.stderr.strip()[-250:]}")

        return ProbeResult(
            executed=True,
            conflict_confirmed=False,
            reason="clean_no_divergence" if clean_matches > 0 else "probe_inconclusive",
            clean_no_divergence=(clean_matches > 0),
            out_single=(res_a.stdout.strip() if res_a else ""),
            out_merged=out_ab,
            stderr_hint=" | ".join(err_hints)[:400],
            elapsed_ms=dt,
        )


def execute_singleton_witness(
    base_snapshot_dir: Path,
    diff_path: Path,
    witness_code: str,
    *,
    timeout_s: float = 8.0,
) -> tuple[bool, bool, str]:
    """
    Verify a singleton MUST_REJECT witness on `Base` vs `Base + PR`.
    Returns `(executed, defect_confirmed, reason)`:
      - `defect_confirmed=True` if `Base` passes (`rc=0`) and `Base+PR` fails (`rc!=0`),
        OR if `Base` raises ImportError/ModuleNotFoundError (new file PR) and `Base+PR`
        raises AssertionError (`rc!=0` with AssertionError in stderr).
      - `defect_confirmed=False` if `Base+PR` passes cleanly (`rc=0`) -> refutes false positive!
    """
    if not base_snapshot_dir.is_dir() or not witness_code or not witness_code.strip():
        return False, False, "missing_snapshot_or_witness"

    with tempfile.TemporaryDirectory(prefix="hm_sing_") as td:
        td_path = Path(td)
        w_base = td_path / "base"
        w_pr = td_path / "with_pr"
        shutil.copytree(base_snapshot_dir, w_base, symlinks=True)
        shutil.copytree(base_snapshot_dir, w_pr, symlinks=True)
        r_apply = subprocess.run(["git", "apply", str(diff_path)], cwd=w_pr, capture_output=True, text=True)
        if r_apply.returncode != 0:
            return False, False, "apply_failed"
        try:
            r_base = _run_python_in_sandbox(w_base, witness_code, timeout_s)
            r_pr = _run_python_in_sandbox(w_pr, witness_code, timeout_s)
        except subprocess.TimeoutExpired:
            return True, False, "witness_timeout"

        if r_pr.returncode == 0:
            return True, False, "witness_passed_on_pr_refuted"
        if r_base.returncode == 0 and r_pr.returncode != 0:
            return True, True, "regression_confirmed_vs_base"
        if ("ModuleNotFoundError" in r_base.stderr or "ImportError" in r_base.stderr) and "AssertionError" in r_pr.stderr:
            return True, True, "new_file_assertion_bug_confirmed"
        return True, False, "witness_inconclusive"


def _truncate_diff(text: str, max_chars: int = 8000) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n... [diff truncated for sparse L2 budget] ...\n" + text[-half:]


_DEF_HEADER_RE = re.compile(r"^\+\s*(?:async\s+)?(?:def|class|func|function|export\s+(?:async\s+)?(?:function|class|const))\s+([A-Za-z_][A-Za-z0-9_]*)")
_TOKEN_EXTRACT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def _extract_focus_tokens(edge: CandidateEdge) -> set[str]:
    """Extract pure L1/L1.5 evidence identifiers/module stems for program slicing."""
    toks: set[str] = set()
    for vals in edge.evidence.values():
        for raw in vals:
            for piece in re.split(r"[^A-Za-z0-9_]+", str(raw)):
                if len(piece) >= 3 and not piece.startswith("PR"):
                    toks.add(piece)
    return toks


def slice_diff_for_edge(diff_text: str, edge: CandidateEdge, max_chars: int = 8000) -> str:
    """
    Zero-token L1-guided program slicing for unified diffs (Weiser-style relevance filter).

    Retains:
      1. All modifications to existing files intact.
      2. For large newly added files (> 1,000 chars), keeps the import/header preamble plus
         every top-level definition referencing an L1 focus symbol (or called by a kept block
         in 1-hop intra-file closure), omitting unreferenced standalone definitions.
      3. Omits completely unreferenced auxiliary new files when the PR already has at least
         one retained file section touching focus symbols or existing files.
    Uses ZERO hardcoded naming heuristics (e.g., never inspects helper name prefixes).
    """
    if len(diff_text) <= 1000:
        return diff_text

    focus = _extract_focus_tokens(edge)
    if not focus:
        return _truncate_diff(diff_text, max_chars=max_chars)

    sections = re.split(r"(?=^diff --git )", diff_text, flags=re.MULTILINE)
    sections = [s for s in sections if s.strip()]
    if not sections:
        return _truncate_diff(diff_text, max_chars=max_chars)

    # First pass: classify existing-file edits vs new-file sections and gather referenced tokens
    parsed: list[tuple[bool, bool, str]] = []  # (is_new, hits_focus, section_text)
    for sec in sections:
        is_new = "--- /dev/null" in sec
        sec_tokens = set(_TOKEN_EXTRACT_RE.findall(sec))
        hits_focus = bool(sec_tokens & focus)
        parsed.append((is_new, hits_focus, sec))

    has_primary_section = any((not is_new) or hits_focus for is_new, hits_focus, _ in parsed)

    kept_sections: list[str] = []
    omitted_files = 0
    for is_new, hits_focus, sec in parsed:
        if not is_new:
            kept_sections.append(sec.rstrip())
            continue
        if not hits_focus and has_primary_section:
            omitted_files += 1
            continue
        if len(sec) <= 1000:
            kept_sections.append(sec.rstrip())
            continue

        # Slice large newly added file into header + top-level definition blocks
        lines = sec.splitlines()
        preamble: list[str] = []
        blocks: list[tuple[str, list[str]]] = []
        cur_name: str | None = None
        cur_lines: list[str] = []

        for ln in lines:
            m = _DEF_HEADER_RE.match(ln)
            if m and not ln.startswith("+    ") and not ln.startswith("+\t"):
                if cur_name is None:
                    cur_name = m.group(1)
                    cur_lines = [ln]
                else:
                    blocks.append((cur_name, cur_lines))
                    cur_name = m.group(1)
                    cur_lines = [ln]
            else:
                if cur_name is None:
                    preamble.append(ln)
                else:
                    cur_lines.append(ln)
        if cur_name is not None:
            blocks.append((cur_name, cur_lines))

        if len(blocks) <= 2:
            kept_sections.append(sec.rstrip())
            continue

        # Relevance seed: blocks mentioning any focus symbol (or named in preamble imports)
        kept_idx: set[int] = set()
        block_toks = [set(_TOKEN_EXTRACT_RE.findall("\n".join(bl))) for _, bl in blocks]
        for idx, (bname, _) in enumerate(blocks):
            if bname in focus or (block_toks[idx] & focus):
                kept_idx.add(idx)

        # 1-hop intra-file call closure
        changed = True
        while changed and kept_idx:
            changed = False
            called_syms = set().union(*(block_toks[i] for i in kept_idx))
            for idx, (bname, _) in enumerate(blocks):
                if idx not in kept_idx and bname in called_syms:
                    kept_idx.add(idx)
                    changed = True

        if not kept_idx:
            # Fallback: keep first 2 definitions so we never emit an empty body
            kept_idx = {0, 1}

        sliced_lines = list(preamble)
        omitted_defs = 0
        for idx, (_, bl) in enumerate(blocks):
            if idx in kept_idx:
                sliced_lines.extend(bl)
            else:
                omitted_defs += 1
        if omitted_defs > 0:
            sliced_lines.append(f"+# ... [{omitted_defs} unreferenced top-level definitions omitted by L1 slice] ...")
        kept_sections.append("\n".join(sliced_lines))

    if omitted_files > 0:
        kept_sections.append(f"# ... [{omitted_files} unreferenced newly added file(s) omitted by L1 slice] ...")

    return _truncate_diff("\n\n".join(kept_sections), max_chars=max_chars)


def plan_batch_direct_llm(
    available: list[str],
    already_merged: set[str],
    diffs_map: dict[str, str],
    backend: LLMBackend,
) -> list[str]:
    """
    Same-model unconstrained baseline (`llm_direct_generic`):
    Feeds compact diff summaries of all currently visible PRs directly to the LLM
    without L1 pruning, L2 pairwise verification, L3 MILP, or L4 CDCL.
    """
    if not available:
        return []
    if isinstance(backend, DryRunSymbolicBackend):
        backend.usage.calls += 1
        backend.usage.input_tokens += 200 * len(available)
        backend.usage.output_tokens += 64
        return list(available)

    # Budget total prompt to ~24,000 chars (~6-7K tokens) so 32-PR batches fit safely in 12K ctx
    per_pr_chars = max(250, min(900, 22000 // max(1, len(available))))
    parts = [
        f"Already merged PRs: {sorted(already_merged)}",
        f"Available candidate PRs ({len(available)}): {list(available)}",
        "",
    ]
    for pid in available:
        dtxt = diffs_map.get(pid, "")
        files = re.findall(r"^\+\+\+ b/(.+)$", dtxt, flags=re.MULTILINE)
        snippet = dtxt[:per_pr_chars] + (" ..." if len(dtxt) > per_pr_chars else "")
        parts.append(f"--- {pid} (files: {', '.join(files[:4])}) ---\n{snippet}")

    resp = backend.chat_json(DIRECT_PLAN_SYSTEM_PROMPT, "\n".join(parts))
    raw_merge = resp.get("merge")
    if not isinstance(raw_merge, list):
        return []
    avail_set = set(available) - already_merged
    seen: set[str] = set()
    ordered: list[str] = []
    for item in raw_merge:
        pid = str(item).strip()
        if pid in avail_set and pid not in seen:
            ordered.append(pid)
            seen.add(pid)
    return ordered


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
    probe_refute: bool = False,
    enable_slicing: bool = False,
    confidence_threshold: float = 0.65,
    check_singletons: bool = False,
    singleton_candidates: list[str] | None = None,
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
        da = slice_diff_for_edge(diffs_map.get(a, ""), edge) if enable_slicing else _truncate_diff(diffs_map.get(a, ""))
        db = slice_diff_for_edge(diffs_map.get(b, ""), edge) if enable_slicing else _truncate_diff(diffs_map.get(b, ""))
        user_prompt = (
            f"Static L1/L1.5 Signals: {edge.signals}\n"
            f"Symbolic Evidence: {json.dumps(edge.evidence, ensure_ascii=False)}\n\n"
            f"=== {a} DIFF ===\n{da}\n\n"
            f"=== {b} DIFF ===\n{db}\n"
        )
        return edge, backend.chat_json(PAIR_SYSTEM_PROMPT, user_prompt)

    if workers > 1 and len(edges) > 1 and not isinstance(backend, DryRunSymbolicBackend):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            edge_preds = list(pool.map(_eval_one_edge, edges))
    else:
        edge_preds = [_eval_one_edge(e) for e in edges]

    dep_or_atomic_prs: set[str] = set()

    for edge, pred in edge_preds:
        out.edges_evaluated += 1
        a, b = edge.pr_a, edge.pr_b

        rel = str(pred.get("relation", "NONE")).upper().strip()
        conf = float(pred.get("confidence", 0.0) or 0.0)
        probe_code = pred.get("probe_code")

        # Execute bidirectional adversarial differential probe for any suspected CONFLICT (conf >= 0.45)
        probe_confirmed = False
        probe_refuted = False
        if (
            enable_probes
            and rel == "CONFLICT"
            and conf >= 0.45
            and probe_code
            and base_snapshot_dir is not None
            and diffs_paths is not None
            and a in diffs_paths
            and b in diffs_paths
        ):
            pres = execute_differential_probe(base_snapshot_dir, diffs_paths[a], diffs_paths[b], str(probe_code))
            # 1-shot self-repair when probe had an import/syntax typo on single-PR sandboxes
            if (
                pres.executed
                and not pres.conflict_confirmed
                and not pres.clean_no_divergence
                and pres.stderr_hint
                and not isinstance(backend, DryRunSymbolicBackend)
            ):
                rep = backend.chat_json(
                    PROBE_REPAIR_PROMPT,
                    f"Original probe:\n```python\n{probe_code}\n```\nErrors:\n{pres.stderr_hint}\n",
                )
                repaired_code = rep.get("probe_code")
                if isinstance(repaired_code, str) and repaired_code.strip():
                    pres = execute_differential_probe(base_snapshot_dir, diffs_paths[a], diffs_paths[b], repaired_code)

            if pres.executed:
                out.probes_executed += 1
                if pres.conflict_confirmed:
                    out.probes_confirmed_conflicts += 1
                    probe_confirmed = True
                    conf = max(conf, 0.99)
                elif probe_refute and pres.clean_no_divergence and conf < 0.78:
                    # Optional refutation mode (disabled in certification-only mode)
                    probe_refuted = True

        if rel == "NONE" or probe_refuted or conf < confidence_threshold:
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
            dep_or_atomic_prs.update([src, tgt])
            out.constraints.append({"type": "depends_on", "source": src, "target": tgt, "confidence": conf})
            out.relations_ledger.append({"type": "DEPENDS_ON", "source": src, "target": tgt})

        elif rel == "ALL_OR_NONE":
            dep_or_atomic_prs.update([a, b])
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

    # High-precision singleton audit (skip PRs in DEPENDS_ON/ALL_OR_NONE whose cross-PR imports look broken in isolation)
    if check_singletons and not isinstance(backend, DryRunSymbolicBackend):
        cand_ids = sorted(singleton_candidates) if singleton_candidates is not None else sorted(diffs_map.keys())
        items = [(pid, diffs_map[pid]) for pid in cand_ids if pid in diffs_map and pid not in dep_or_atomic_prs]

        def _audit_one(item: tuple[str, str]) -> tuple[str, dict[str, Any]]:
            pid, dtxt = item
            return pid, backend.chat_json(SINGLETON_SYSTEM_PROMPT, f"=== {pid} DIFF ===\n{_truncate_diff(dtxt)}")

        if workers > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                sing_preds = list(pool.map(_audit_one, items))
        else:
            sing_preds = [_audit_one(it) for it in items]

        for pr_id, pred in sing_preds:
            verdict = str(pred.get("verdict", "")).upper().strip()
            sconf = float(pred.get("confidence", 0.0) or 0.0)
            if verdict != "MUST_REJECT" or sconf < 0.85:
                continue

            witness_code = pred.get("witness_code")
            if (
                enable_probes
                and base_snapshot_dir is not None
                and diffs_paths is not None
                and pr_id in diffs_paths
            ):
                if witness_code:
                    w_exec, w_conf, _ = execute_singleton_witness(
                        base_snapshot_dir, diffs_paths[pr_id], str(witness_code)
                    )
                    if w_exec:
                        out.probes_executed += 1
                    if w_conf:
                        out.probes_confirmed_conflicts += 1
                        out.must_hold.append({"pr": pr_id, "confidence": 0.99, "witness_confirmed": True})
                        out.relations_ledger.append({"type": "FORCED_REJECT", "pr": pr_id})
                        continue
                    # Refuted or unconfirmed on Python snapshot -> only accept ultra-high confidence >= 0.95
                    if sconf < 0.95:
                        continue
                elif sconf < 0.95:
                    continue
            elif sconf < 0.92:
                continue

            out.must_hold.append({"pr": pr_id, "confidence": sconf})
            out.relations_ledger.append({"type": "FORCED_REJECT", "pr": pr_id})

    out.usage = backend.usage
    return out
