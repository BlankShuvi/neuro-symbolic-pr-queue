# HyperMerge: Neuro-Symbolic Hypergraph Governance for High-Velocity Interacting Pull-Request Queues

When AI coding agents accelerate individual code output, team delivery bottlenecks shift from *writing code* to *governing concurrent, interacting pull-request (PR) queues*. **HyperMerge (v4)** unifies four zero-lookahead layers to break this bottleneck:

1. **Layer 1 / 1.5 — Unified 3-Language AST Filter & L1-Guided Diff Slicing (`src/l1_symbolic_graph.py`, `src/l15_repo_callgraph.py`)**: Zero-token CPU analysis combining diff-level symbol read/write & def-use graphs with one-time base-repository AST indexing across **Python (`ast`)**, **Go (`tree-sitter-go`)**, and **TypeScript/TSX (`tree-sitter-typescript`, resolving transitive `export * from` / `export {...} from` barrel re-exports)** with zero repository-specific rules. Prunes **92.35%** of pairs online (`695/9,088` kept in `129.2 ms` CPU) at **92.42% cluster recall** and **80.00% hidden cluster recall** (lifting TypeScript hidden cluster recall `+26.31 pp` from `42.11%` to `68.42%`), and slices bloated new-file diffs down to L1 focus symbols + 1-hop intra-file call closure.
2. **Layer 2 — Clean-Room Sparse Verifier & Certification-Only Differential Probes (`src/l2_sparse_verifier.py`)**: Audits surviving candidate edges with a repository-agnostic prompt on a single open-weights 14B model (evaluated in **4-bit AWQ** `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` on a single 15 GB **Tesla T4** for v4 Track 1, and full-precision **BF16** `Qwen/Qwen2.5-Coder-14B-Instruct` on **A100-40GB** for v3 reference and Track 2), optionally certifying Python conflicts via bidirectional zero-Docker differential probes (`Base+A`/`Base+B` vs. `Base+A+B`) in sound certification-only mode (`probe_refute=False`).
3. **Layer 3 — Exact HiGHS MILP Hypergraph Planner (`src/l3_hypergraph_solver.py`)**: Encodes all 7 BulkPR relation families (`forbidden_set`, `high_order_conflict`, `depends_on`, `all_or_none_group`, `duplicate_group`, `supersedes`, `must_hold`) into an exact sub-millisecond MILP + topological atomic batch scheduler (`0.34 ms/repo`, `0.77 ms` at `K=256`, `18/18` exact oracle matches).
4. **Layer 4 — Symmetric Budget-Adaptive QuickXplain CDCL (`src/l3_hypergraph_solver.py`)**: Enforces a strict hard query cap (`CIQ <= B`, uniform `B=0` returning `[]`, `0` commit-gate rejections) via a degree-0 isolated-PR 1-query fast path, atomic-unit QuickXplain binary shrinking (`O(k log(N/k))`) with zero-extra-query passing-certificate retention, and an analytical fallback threshold (`rem < ceil(log2(max(2, |U|))) + 1`) to MILP-ordered greedy unit verification — applied symmetrically to all CDCL arms.

---

## v4 Main Results (Single Tesla T4 15 GB, 4-bit AWQ `Qwen2.5-Coder-14B-Instruct-AWQ`, 162 GPU Runs + 1,080 Budget Replays)

All numbers are generated directly from [`data/qwen2.5_coder_14b_instruct_awq_v4_results.jsonl`](./data/qwen2.5_coder_14b_instruct_awq_v4_results.jsonl) (`162/162` rows, `0` row errors, `3/3,254 = 0.092%` single-call JSON formatting errors all on `packaging`), [`data/online_stats_v4_14b_awq.json`](./data/online_stats_v4_14b_awq.json), [`data/ci_budget_sweep_v4_14b_awq.json`](./data/ci_budget_sweep_v4_14b_awq.json), [`data/paired_stats_v4_14b_awq.json`](./data/paired_stats_v4_14b_awq.json), and [`data/phase0_results_v4.json`](./data/phase0_results_v4.json). Complete 15-page paper PDF: [`manuscript/main.pdf`](./manuscript/main.pdf).

### Track 1: Official BulkPR-Bench v1.0.1 — Fair Same-Environment Offline Evaluation (18 Real Repos, Strict Zero-Lookahead, K=32)

| Method (`v4`, Identical `bulkpr.rolling`, 4-bit AWQ 14B on T4) | Macro RDS (%) | Paired Δ & Wilcoxon *p* (vs. Core) | Hidden RDS (%) | Global-SGY (%) | HV (↓) | CI Queries (↓) | Probes (c/e) | Tokens / Repo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LLM-Direct (Same 14B-AWQ)` | 18.49 | −44.87 (*p* < 0.001) | 0.00 | 0.85 | 1 | 0.00 | -- | 8,188 |
| `HyperMerge w/o L4 CDCL` | 26.36 | −37.00 (*p* < 0.001) | 7.60 | 0.85 | 4 | 0.00 | 12/94 | 64,229 |
| `FIFO (Merge-Queue)` | 47.77 | −15.58 (*p* = 0.004) | 5.39 | 0.00 | 61 | 32.28 | -- | 0 |
| `File-Overlap + Adap. L4` | 51.34 | −12.02 (*p* = 0.017) | 13.24 | 0.00 | 54 | 50.17 | -- | 0 |
| `CI-Fixedpoint` | 53.13 | −10.23 (*p* = 0.024) | 2.94 | 0.00 | 63 | 46.28 | -- | 0 |
| `L1.5+L3+L4 (Zero-LLM)` | 53.90 | −9.45 (*p* = 0.044) | 2.94 | 0.00 | 62 | 47.33 | -- | 0 |
| **`HyperMerge-Full (+Cert. Probes)`** | **61.93** | −1.43 (*p* = 0.109) | **43.63** | **4.06** | 38 | **21.33** | **11/98** | 78,760 |
| **`HyperMerge-Core (Sliced)`** | **63.36** | *ref.* | **48.53** | **4.06** | **37** | **23.44** | -- | **63,089** |
| **`HyperMerge-Unsliced`** | **65.46** | +2.10 (*p* = 0.441) | **44.61** | **4.91** | 39 | **22.72** | -- | 67,167 |

- **Pareto Dominance on a Single Consumer T4 GPU**: `HyperMerge-Core` reaches **63.36% Macro RDS**, **48.53% Hidden RDS** (**16.5×** higher than `CI-Fixedpoint`, cutting hidden violations 41.3% from 63 to 37), and **4.06% Global-SGY**, significantly beating every deterministic and same-model baseline (*p* ≤ 0.044; `Unsliced` reaches **65.46% RDS / 4.91% SGY**, *p* ≤ 0.007) while reducing mean public-CI queries to **23.44** (`21.33` for `Full`) — cutting `FIFO` (`32.28`) by 27.4%–33.9% (*p* ≤ 0.035) and `CI-Fixedpoint` (`46.28`) by **49.3%–53.9%** (*p* < 0.001).
- **Non-Zero Track 1 Global-SGY via Go Tree-sitter L1.5**: On `sqlc` (Go), `tree-sitter-go` L1.5 lifts candidate edges from `23` (v3 diff-only) to `41` (`92.2%` pruned), catching all `3/3` hidden conflicts (`HV=0`, `100%` Hidden RDS) and unlocking **73.08%–88.46% Global-SGY** (`Unsliced` `96.67%` RDS in `8` CIQ, `Core` `83.33%` RDS, `Full` `76.67%` RDS vs. `0.00%` SGY for all non-LLM baselines). Go mean RDS reaches **79.7% (`Core`) / 81.5% (`Unsliced`)** vs. `59.1%` for `CI-Fixedpoint` (Python: `55.9%` Core / `57.0%` Unsliced; TypeScript: `58.9%` Core / `62.9%` Unsliced).
- **Symmetric Equal-Budget CI Frontier (1,080/1,080 Verified `CIQ <= B`, 0 Rejections)**: All 6 CI-gated arms align identically at `B=0` (`19.05%` RDS, `0.0` CIQ). At `B=8`, `Full` (`36.76%`) and `Core` (`36.21%`) match `FIFO` (`36.29%`); at `B=24`, an honest non-significant gap remains due to `FIFO` early prefix truncation (`50.19%` vs. `53.42%`, *p* = 0.586); by **`B=32`**, `Full` (**58.28%**, `19.8` CIQ) decisively beats `FIFO`/`CI-Fixedpoint` (`47.77%`, `32.0` CIQ) by **+10.51 pp (*p* = 0.030)** and `Core` reaches **57.52%** (`+18.21 pp` vs. `Zero-LLM`, *p* = 0.0065).
- **v3 BF16 Reference (A100-40GB, Python-only L1.5, Original L4)**: Archived verbatim in [`data/qwen2.5_coder_14b_instruct_v3_results.jsonl`](./data/qwen2.5_coder_14b_instruct_v3_results.jsonl) (`Core` `61.80%` RDS / `40.20%` HidRDS / `30.50` CIQ; `Full` `60.74%` RDS / `27.72` CIQ / `18/89` probes). Compared to v3 BF16, v4 4-bit AWQ reduces CIQ by `-7.06` (`p = 0.0095`, 14/18 repos fewer) while running on a 15 GB T4. Published 150-turn commercial Docker agents (Xiong et al., 2026) run in a non-equivalent live build environment and are strictly separated in Table 2.

### Track 2: Contamination-Free MergeStorm v3 (BF16 `Qwen2.5-Coder-14B-Instruct` on A100, 20 Configs, 4 Non-Click Archetypes, K ∈ {4..64} × B ∈ {1×..10×})

- **Overall (180/180 clean runs)**: `HyperMerge-Core` and `HyperMerge-Full` reach **73.39% Macro RDS / 89.58% Hidden RDS / 33.33% Global-SGY** (`8/20` safe, `4/20` exact; vs. `0.00%` Global-SGY for all baselines, *p* = 0.010), with **47/93 (50.5%)** deterministic bidirectional probe confirmations on `HyperMerge-Full`.
- **Linear *O*(K) Velocity Scaling**: From `K=4 → 64`, L1 pruning reaches **98.8%** and mean tokens scale strictly linearly (`2.2K → 4.3K → 6.5K → 13.0K → 26.1K`). At `K=64`, `HyperMerge-Core` holds **61.6% RDS** while same-14B `LLM-Direct` collapses to **14.3%**.
- **Causal L1-Guided Program Slicing Ablation (`HyperMerge-Core` vs. `HyperMerge w/o L1 Slicing`)**:
  - **5.69× Fewer Input Tokens at 10× Bloat**: Unsliced input tokens expand **5.95×** (`8.9K → 53.2K`), whereas L1-sliced tokens stay *O*(1)-invariant (`8.9K → 9.4K`, only **+4.6%** growth across 1×→10× bloat; `3.02×` overall).
  - **Higher Accuracy**: L1 slicing simultaneously improves Macro RDS by **+4.20 pp** (`73.39%` vs. `69.20%`, Wilcoxon *p* = 0.007), cuts hidden violations by `19.6%` (`56 → 45`), and lifts Hidden RDS by **+11.7 to +13.3 pp** across all bloated regimes (`91.7%–93.3%` vs. `80.0%`). (On concise real BulkPR diffs, slicing trims tokens `6.9%` and leads Hidden RDS `48.53%` vs. `44.61%`, while `Unsliced` is `+2.10 pp` non-significant on RDS, *p* = 0.441.)

![HyperMerge v4 Architecture](./figures/fig1_architecture.png)
![Track 1 v4 Main Comparison & Equal-Budget Frontier](./figures/fig3_bulkpr_main_comparison.png)
![Track 2 MergeStorm v3 Scaling & Causal L1-Slicing](./figures/fig4_mergestorm_scaling_bloat.png)

---

## Quick Reproduction

### 1. Local Zero-Cost Verification, 3-Language Phase-0 & Equal-Budget Sweep (CPU only)
```bash
pip install scipy networkx matplotlib tree-sitter tree-sitter-go tree-sitter-typescript
git clone --depth 1 https://github.com/Eureka246/BulkPR-Bench-Release.git data/external/BulkPR-Bench-Release
python3 src/fetch_snapshots.py --all-languages --strict

# Phase-0 full 18-repo verification (3-language Tree-sitter L1.5 + L3 HiGHS MILP + Budget-Adaptive L4)
python3 src/phase0_verify.py --out data/phase0_results_v4.json

# 5-sample zero-lookahead end-to-end dry-run (BulkPR + MergeStorm v3)
python3 src/run_eval.py --track bulkpr --dry-run --output data/dry_run_results.jsonl
python3 src/run_eval.py --track mergestorm --dry-run --output data/dry_run_results.jsonl

# Reproduce offline equal-budget CI sweep (1,080 runs), paired Wilcoxon stats, figures & LaTeX tables from v4 JSONL
python3 src/ci_budget_sweep.py --jsonl data/qwen2.5_coder_14b_instruct_awq_v4_results.jsonl --out-dir data --tag v4_14b_awq
python3 src/analyze_and_plot.py
```

### 2. Google Colab (GPU-Adaptive T4 15 GB / L4 24 GB / A100 40 GB + vLLM)
Open [`notebooks/colab_v4_scaling_runner.ipynb`](./notebooks/colab_v4_scaling_runner.ipynb) in Google Colab (automatically selects `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` with `--quantization awq --dtype half --max-model-len 12288 --enforce-eager` on T4 15 GB, `14B-AWQ` on L4 24 GB, or `32B-AWQ` on A100-40GB+), mount Google Drive, and run all cells. Results flush incrementally to Google Drive JSONL for disconnect-safe resume, and Cell 5 calls `runtime.unassign()` automatically upon completion. (The original v3 A100 BF16 runner is preserved intact at [`notebooks/colab_runner.ipynb`](./notebooks/colab_runner.ipynb).)

---

## Repository Layout
```text
src/
  l1_symbolic_graph.py     # Layer 1: Zero-token symbol read-write, def-use & pkg/stem bridges
  l15_repo_callgraph.py    # Layer 1.5: Unified 3-language AST/Tree-sitter (Python/Go/TS) call graph & TS barrel resolver
  l2_sparse_verifier.py    # Layer 2: L1-guided diff slicing, clean-room verifier & bidirectional cert-only probes
  l3_hypergraph_solver.py  # Layer 3 & 4: Exact HiGHS MILP planner + symmetric Budget-Adaptive QuickXplain CDCL
  mergestorm_gen.py        # Track 2: 4-archetype contamination-free scaling & diff-bloat generator
  fetch_snapshots.py       # Shallow-fetches all 18 pinned BulkPR-Bench base snapshots (Python/Go/TS, Zero-Docker)
  phase0_verify.py         # Zero-cost Phase-0 verification across all 18 BulkPR-Bench repos
  run_eval.py              # Unified zero-lookahead resumable JSONL evaluation runner
  ci_budget_sweep.py       # Offline equal-budget Public-CI sweep (1,080 runs) & paired Wilcoxon/bootstrap tests
  analyze_and_plot.py      # Single-source-of-truth LaTeX table (tab1-tab5) & 300-DPI vector PDF generator
notebooks/
  colab_v4_scaling_runner.ipynb  # GPU-adaptive v4 runner (T4 14B-AWQ / L4 14B-AWQ / A100 32B-AWQ) w/ runtime.unassign()
  colab_runner.ipynb             # Archived v3 A100 BF16 runner (Track 1 v3 + Track 2 MergeStorm v3)
manuscript/
  main.tex / main.pdf      # Complete 15-page paper (0 errors, 0 overfull hboxes, 28/28 citations verified)
  main.bbl / references.bib# 28 MCP-verified BibTeX entries
  tables/tab1..tab5.tex    # Auto-generated grounded booktabs tables
```
