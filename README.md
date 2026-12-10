# HyperMerge: Neuro-Symbolic Hypergraph Governance for High-Velocity Interacting Pull-Request Queues

When AI coding agents accelerate individual code output by 10×–50×, team delivery bottlenecks shift from *writing code* to *governing concurrent, interacting pull-request (PR) queues*. **HyperMerge** unifies four lightweight layers to break this bottleneck:

1. **Layer 1 / 1.5 — Deterministic Symbolic Front-End (`src/l1_symbolic_graph.py`, `src/l15_repo_callgraph.py`)**: Zero-token CPU program analysis (Git hunk ranges, AST/symbol read-write & def-use graphs, and base-repo 2-hop reverse call graphs) that prunes **88%–96%** of unrelated candidate PR pairs.
2. **Layer 2 — Sparse Neuro-Symbolic Verifier & Adversarial Differential Prober (`src/l2_sparse_verifier.py`)**: Evaluates ONLY the sparse candidate edges with an OpenAI-compatible LLM (local vLLM or API) and executes synthesized Python differential probes in zero-Docker temp sandboxes to certify hidden semantic conflicts invisible to public CI.
3. **Layer 3 — Exact HiGHS MILP Hypergraph Planner (`src/l3_hypergraph_solver.py`)**: Encodes all 7 BulkPR relation families (`forbidden_set`, `high_order_conflict`, `depends_on`, `all_or_none_group`, `duplicate_group`, `supersedes`, `must_hold`) into an exact sub-millisecond MILP + topological atomic batch scheduler.
4. **Layer 4 — CDCL Gate-Feedback Replanning Loop**: Online conflict-driven clause learning over public/probe gate failures.

---

## Verified Phase-0 Results (0 GPU, 0 LLM Tokens, All 18 BulkPR-Bench v1.0.1 Repos / 581 PRs)

All numbers are generated directly from [`data/phase0_results.json`](./data/phase0_results.json) via `python3 src/phase0_verify.py`:

- **Why file-level queues fail**: 197/198 (99.5%) of gold interacting PR pairs and 60/60 (100%) of hidden semantic conflicts touch **disjoint source files** (`text_hunk_only` recall = **0.0%**, `file_overlap_only` recall = **0.5%**).
- **L1 Diff-Only Symbolic Graph (99.9 ms CPU total)**: Prunes **96.3%** of 9,088 pairs (339 kept; median max cluster = 6 PRs) while achieving **80.8% direct / 84.8% cluster recall** (`depends_on` recall **97.53%**, disjoint-file recall **81.22%**).
- **L1.5 Base-Repo AST Call Graph (`attrs`, `click`, `packaging`)**: Lifts cluster recall to **31/33 (93.9%)** and hidden semantic conflict recall to **10/12 (83.3%)** (`packaging`: **11/11 = 100% direct**, **4/4 = 100% hidden**, 87.5% pruned).
- **L3 Exact HiGHS MILP Planner**: **18/18** exact matches against the BulkPR-Bench oracle (**100.0% RDS / 100.0% Global-SGY / 18/18 Exact Completion** in **0.32 ms/repo**; scales to $K=256$ PRs in **0.81 ms**).
- **Zero-LLM Public-Only Baseline (`L1 + L3 + L4`)**: **54.3% Macro RDS** (beats `CI-Fixedpoint` 53.1%), while **Hidden RDS = 2.94% / Global-SGY = 0.0%**, isolating the exact hidden-semantic gap addressed by Layer 2.

---

## Quick Reproduction

### 1. Local Zero-Cost Verification (CPU only)
```bash
pip install scipy networkx matplotlib
git clone --depth 1 https://github.com/Eureka246/BulkPR-Bench-Release.git data/external/BulkPR-Bench-Release
python3 src/fetch_snapshots.py --repos attrs click packaging

# Phase-0 full 18-repo verification
python3 src/phase0_verify.py

# 5-sample end-to-end dry-run (Track 1 BulkPR + Track 2 MergeStorm)
python3 src/run_eval.py --track bulkpr --dry-run --output data/dry_run_results.jsonl
python3 src/run_eval.py --track mergestorm --dry-run --output data/dry_run_results.jsonl
python3 src/analyze_and_plot.py --input data/dry_run_results.jsonl
```

### 2. Google Colab Ultra (Single A100 + vLLM)
Open [`notebooks/colab_runner.ipynb`](./notebooks/colab_runner.ipynb) in Google Colab Ultra (A100 40G/80G), mount Google Drive, and run all cells. Results flush incrementally to Google Drive JSONL for disconnect-safe resume, and the final cell calls `runtime.unassign()` automatically.

---

## Repository Layout
```text
src/
  l1_symbolic_graph.py     # Layer 1: Zero-token AST/symbol read-write & def-use graph
  l15_repo_callgraph.py    # Layer 1.5: Base-repo AST 2-hop reverse call graph
  l2_sparse_verifier.py    # Layer 2: Sparse vLLM/API verifier + zero-Docker differential probes
  l3_hypergraph_solver.py  # Layer 3 & 4: Exact HiGHS MILP hypergraph planner + CDCL feedback
  mergestorm_gen.py        # Track 2: Contamination-free scaling (K=4..64) & AI diff-bloat benchmark
  fetch_snapshots.py       # Shallow-fetches pinned BulkPR-Bench Python base snapshots (Zero-Docker)
  phase0_verify.py         # Zero-cost Phase-0 falsification across all 18 BulkPR-Bench repos
  run_eval.py              # Unified resumable JSONL evaluation runner
  analyze_and_plot.py      # Single-source-of-truth LaTeX table & 300-DPI vector PDF generator
notebooks/
  colab_runner.ipynb       # One-click Google Colab Ultra A100 runner with runtime.unassign()
```
