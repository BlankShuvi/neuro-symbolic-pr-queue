# HyperMerge: Neuro-Symbolic Hypergraph Governance for High-Velocity Interacting Pull-Request Queues

When AI coding agents accelerate individual code output by 10×–50×, team delivery bottlenecks shift from *writing code* to *governing concurrent, interacting pull-request (PR) queues*. **HyperMerge** unifies four zero-lookahead layers to break this bottleneck:

1. **Layer 1 / 1.5 — Online Symbolic Filter & L1-Guided Diff Slicing (`src/l1_symbolic_graph.py`, `src/l15_repo_callgraph.py`)**: Zero-token CPU analysis (Git hunk ranges, AST/symbol read-write & def-use graphs, package-barrel/stem bridges, and base-repo 2-hop reverse call graphs) that operates strictly on visible batches, prunes **92.2%–96.3%** of unrelated PR pairs, and slices bloated new-file diffs down to L1 focus symbols + 1-hop intra-file call closure.
2. **Layer 2 — Clean-Room Sparse Verifier & Certification-Only Differential Probes (`src/l2_sparse_verifier.py`)**: Audits surviving sliced edges with a repository-agnostic prompt on a single open-weights 14B model (`Qwen2.5-Coder-14B-Instruct`, BF16), optionally certifying Python conflicts via bidirectional zero-Docker differential probes (`Base+A`/`Base+B` vs. `Base+A+B`) with 1-shot traceback repair in sound certification-only mode (`probe_refute=False`).
3. **Layer 3 — Exact HiGHS MILP Hypergraph Planner (`src/l3_hypergraph_solver.py`)**: Encodes all 7 BulkPR relation families (`forbidden_set`, `high_order_conflict`, `depends_on`, `all_or_none_group`, `duplicate_group`, `supersedes`, `must_hold`) into an exact sub-millisecond MILP + topological atomic batch scheduler (`<1 ms` up to `K=256`).
4. **Layer 4 — QuickXplain Online CDCL Learner (`src/l3_hypergraph_solver.py`)**: Isolates 1-minimal failing cores via atomic-group-preserving QuickXplain binary splitting in `O(k log(N/k))` public-CI queries, converting gate rejections into permanent hard cuts.

---

## Clean-Room v3 Results (Single NVIDIA A100-40GB, BF16 `Qwen2.5-Coder-14B-Instruct`, 324 GPU Runs + 900 Budget Replays, 0 Errors)

All numbers are generated directly from [`data/qwen2.5_coder_14b_instruct_v3_results.jsonl`](./data/qwen2.5_coder_14b_instruct_v3_results.jsonl), [`data/ci_budget_sweep_v3.json`](./data/ci_budget_sweep_v3.json), [`data/paired_stats_v3.json`](./data/paired_stats_v3.json), and [`data/phase0_results.json`](./data/phase0_results.json) via `python3 src/ci_budget_sweep.py` and `python3 src/analyze_and_plot.py`. Full 13-page paper PDF: [`manuscript/main.pdf`](./manuscript/main.pdf).

### Track 1: Official BulkPR-Bench v1.0.1 — Fair Same-Environment Offline Evaluation (18 Real Repos, Strict Zero-Lookahead, K=32)

| Method (Identical `bulkpr.rolling` Environment) | Macro RDS (%) | Paired Δ & Wilcoxon *p* (vs. Core) | Hidden RDS (%) | Global-SGY (%) | HV (↓) | CI Queries (↓) | Probes (c/e) | Tokens / Repo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LLM-Direct (Same 14B)` | 18.49 | −43.3 (*p* < 0.001) | 0.00 | 0.85 | 1 | 0.0 | -- | 8,188 |
| `HyperMerge w/o L4 CDCL` | 19.05 | −42.8 (*p* < 0.001) | 0.00 | 0.63 | 0 | 0.0 | 19/84 | 65,808 |
| `FIFO (Merge-Queue)` | 47.77 | −14.0 (*p* = 0.003) | 5.39 | 0.00 | 61 | 32.3 | -- | 0 |
| `File-Overlap + QuickXplain` | 51.60 | −10.2 (*p* = 0.015) | 13.24 | 0.00 | 54 | 58.9 | -- | 0 |
| `CI-Fixedpoint` | 53.13 | −8.7 (*p* = 0.029) | 2.94 | 0.00 | 63 | 46.3 | -- | 0 |
| `L1+L3+L4 (Zero-LLM)` | 53.90 | −7.9 (*p* = 0.041) | 2.94 | 0.00 | 62 | 50.4 | -- | 0 |
| **`HyperMerge-Full (+Cert. Probes)`** | **60.74** | −1.1 (*p* = 0.180) | **37.25** | 0.00 | 42 | **27.7** | **18/89** | 81,545 |
| **`HyperMerge-Core (Ours)`** | **61.80** | *ref.* | **40.20** | 0.00 | **41** | **30.5** | -- | **64,892** |

- **Pareto Dominance on Both RDS and Public-CI Queries**: `HyperMerge-Core` significantly beats every deterministic and same-model baseline (*p* ≤ 0.041 across all comparisons) while using **fewer public-CI queries** (`30.5` Core, `27.7` Full) than `FIFO` (`32.3`), `CI-Fixedpoint` (`46.3`, −34.1%, *p* = 0.003), and `Zero-LLM` (`50.4`, −39.5%, *p* = 0.003), at 20.0 s mean wall-clock time per repo on A100.
- **Wins All Three Languages**: **Go** `71.6%` (+12.5 pp over CI-Fixedpoint), **TypeScript** `60.9%` (+7.6 pp), **Python** `56.3%` (+7.0 pp), with fewer CI queries than `CI-Fixedpoint` and `Zero-LLM` in every language bucket.
- **Honest Scope Notes**: Whole-queue `Global-SGY` on real 32-PR pools remains `0.0%` (1/18 globally safe runs vs. 0/18 for FIFO/CI-FP) while cutting hidden violations by 34.9% (63 → 41) and raising Hidden RDS 13.7× (2.94% → 40.20%). Published 150-turn commercial Docker models (Xiong et al., 2026) run in a non-equivalent live build environment and are kept strictly separate as reference scale in Table 2.

### Track 2: Contamination-Free MergeStorm v3 (4 Non-Click Semantic Conflict Archetypes, K ∈ {4..64} × B ∈ {1×..10×})

- **Overall (20 configs)**: `HyperMerge-Core` and `HyperMerge-Full` reach **73.39% Macro RDS / 89.58% Hidden RDS / 33.33% Global-SGY** (8/20 safe, 4/20 exact; vs. 0.00% Global-SGY for all baselines, *p* = 0.010), with **47/93 (50.5%)** deterministic bidirectional probe confirmations on `HyperMerge-Full`.
- **Linear *O*(K) Velocity Scaling**: From `K=4 → 64`, L1 pruning reaches **98.8%** and mean tokens scale strictly linearly (`2.2K → 4.3K → 6.5K → 13.0K → 26.1K`). At `K=64`, `HyperMerge-Core` holds **61.6% RDS** while same-14B `LLM-Direct` collapses to **14.3%**.
- **Causal L1-Guided Program Slicing Ablation (`HyperMerge-Core` vs. `HyperMerge w/o L1 Slicing`)**:
  - **5.69× Fewer Input Tokens at 10× Bloat**: Unsliced input tokens explode **5.95×** (`8.9K → 53.2K`), whereas L1-sliced tokens stay *O*(1)-invariant (`8.9K → 9.4K`, only **+4.6%** growth across 1×→10× bloat).
  - **Higher Accuracy**: L1 slicing simultaneously improves Macro RDS by **+4.20 pp** (`73.39%` vs. `69.20%`, Wilcoxon *p* = 0.007), cuts hidden violations by 19.6% (56 → 45), and lifts Hidden RDS by **+11.7 to +13.3 pp** across all bloated regimes (`91.7%–93.3%` vs. `80.0%`).

![HyperMerge Architecture](./figures/fig1_architecture.png)
![Track 1 Same-Environment Comparison & CI-Budget Sweep](./figures/fig3_bulkpr_main_comparison.png)
![Track 2 MergeStorm v3 Scaling & Causal L1-Slicing](./figures/fig4_mergestorm_scaling_bloat.png)

---

## Quick Reproduction

### 1. Local Zero-Cost Verification & Budget Sweep (CPU only)
```bash
pip install scipy networkx matplotlib
git clone --depth 1 https://github.com/Eureka246/BulkPR-Bench-Release.git data/external/BulkPR-Bench-Release
python3 src/fetch_snapshots.py

# Phase-0 full 18-repo verification (L1 pruning + L3 HiGHS MILP + QuickXplain CDCL)
python3 src/phase0_verify.py

# 5-sample zero-lookahead end-to-end dry-run (BulkPR + MergeStorm v3)
python3 src/run_eval.py --track bulkpr --dry-run --output data/dry_run_results.jsonl
python3 src/run_eval.py --track mergestorm --dry-run --output data/dry_run_results.jsonl

# Reproduce offline equal-budget CI sweep, paired Wilcoxon stats, figures & LaTeX tables from v3 JSONL
python3 src/ci_budget_sweep.py --jsonl data/qwen2.5_coder_14b_instruct_v3_results.jsonl
python3 src/analyze_and_plot.py
```

### 2. Google Colab Ultra (Single A100/L4 + vLLM)
Open [`notebooks/colab_runner.ipynb`](./notebooks/colab_runner.ipynb) in Google Colab Ultra, mount Google Drive, and run all cells. Results flush incrementally to Google Drive JSONL for disconnect-safe resume, and Cell 5 calls `runtime.unassign()` automatically upon completion.

---

## Repository Layout
```text
src/
  l1_symbolic_graph.py     # Layer 1: Zero-token AST/symbol read-write, def-use & pkg/stem bridges
  l15_repo_callgraph.py    # Layer 1.5: Base-repo AST 2-hop reverse call graph
  l2_sparse_verifier.py    # Layer 2: L1-guided diff slicing, clean-room verifier & cert-only probes
  l3_hypergraph_solver.py  # Layer 3 & 4: Exact HiGHS MILP planner + QuickXplain CDCL clause learner
  mergestorm_gen.py        # Track 2: 4-archetype contamination-free scaling & diff-bloat generator
  fetch_snapshots.py       # Shallow-fetches pinned BulkPR-Bench Python base snapshots (Zero-Docker)
  phase0_verify.py         # Zero-cost Phase-0 falsification across all 18 BulkPR-Bench repos
  run_eval.py              # Unified zero-lookahead resumable JSONL evaluation runner
  ci_budget_sweep.py       # Offline equal-budget Public-CI sweep & paired Wilcoxon/bootstrap tests
  analyze_and_plot.py      # Single-source-of-truth LaTeX table & 300-DPI vector PDF generator
notebooks/
  colab_runner.ipynb       # One-click Google Colab Ultra A100/L4 runner with runtime.unassign()
manuscript/
  main.tex / main.pdf      # Complete 13-page paper (0 errors, 0 warnings, 0 overfull hboxes)
  references.bib           # 28 MCP-verified BibTeX entries
```
