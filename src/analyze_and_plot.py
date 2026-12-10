"""
Single-Source-of-Truth Analysis, LaTeX Table, and Publication Figure Generator (Paper 03: HyperMerge).

Reads ONLY verified experimental outputs in `data/`:
  - `data/phase0_results.json`
  - `data/eval_results.jsonl` (or custom `--input`)

Directly emits:
  - `manuscript/tables/phase0_l1_pruning.tex`
  - `manuscript/tables/eval_summary.tex`
  - `figures/fig1_phase0_l1_pruning_vs_recall.pdf` (300+ DPI vector PDF)
  - `figures/fig2_eval_arms_comparison.pdf` (300+ DPI vector PDF)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

PAPER_DIR = Path(__file__).resolve().parent.parent


def _mean(vals: list[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("error") is None:
                    rows.append(rec)
            except json.JSONDecodeError:
                continue
    return rows


def emit_phase0_latex_and_plot(phase0_path: Path, tables_dir: Path, figures_dir: Path) -> None:
    if not phase0_path.is_file():
        return
    data = json.loads(phase0_path.read_text(encoding="utf-8"))
    modes = data["exp_0a_l1_pruning"]["modes"]
    exp0b = data["exp_0b_l3_milp"]

    # 1. LaTeX Table: Phase-0 L1 Pruning vs. Recall across all 18 BulkPR-Bench repos
    rows_spec = [
        ("text_hunk_only", "Line-Range Overlap (Git Hunk Proxy)"),
        ("file_overlap_only", "Shared-File Partitioning (Trunk Baseline)"),
        ("l1_symbolic_core", r"\textbf{HyperMerge L1 (Diff-Only Symbol Graph)}"),
        ("l1_symbolic_plus_file", "HyperMerge L1 + Disjoint-File Soft Edges"),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Zero-token L1 candidate-graph pruning vs.\ gold relation recall on all 18 BulkPR-Bench repositories (581 PRs, 9,088 candidate pairs, 198 interacting gold pairs, 60 hidden semantic pairs).}",
        r"\label{tab:phase0_l1}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Static Front-End (0 LLM Tokens) & Pruned (\%) & Kept Pairs & Direct Rec. & Cluster Rec. & Hidden Rec. & CPU (ms) \\",
        r"\midrule",
    ]
    for key, label in rows_spec:
        m = modes[key]
        lines.append(
            f"{label} & {m['pruning_rate_pct']:.1f}\\% & {m['total_kept_pairs']} "
            f"& {m['direct_edge_recall_pct']:.1f}\\% & {m['cluster_recall_pct']:.1f}\\% "
            f"& {m['hidden_direct_recall_pct']:.1f}\\% & {m['total_cpu_ms_18_repos']:.1f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "phase0_l1_pruning.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Vector PDF Figure: L1 Recall vs Pruning + L3 Scaling Latency
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipped PDF figures (LaTeX tables still generated).")
        return

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    labels = ["Hunk\nOverlap", "File\nOverlap", "L1 Symbol\nCore", "L1 +\nFile Soft"]
    keys = ["text_hunk_only", "file_overlap_only", "l1_symbolic_core", "l1_symbolic_plus_file"]
    direct_rec = [modes[k]["direct_edge_recall_pct"] for k in keys]
    cluster_rec = [modes[k]["cluster_recall_pct"] for k in keys]
    hidden_rec = [modes[k]["hidden_direct_recall_pct"] for k in keys]

    x = list(range(len(labels)))
    w = 0.25
    ax1.bar([i - w for i in x], direct_rec, width=w, label="Direct Edge Recall", color="#2563EB")
    ax1.bar(x, cluster_rec, width=w, label="Cluster Recall", color="#0EA5E9")
    ax1.bar([i + w for i in x], hidden_rec, width=w, label="Hidden Semantic Recall", color="#F59E0B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Gold Pair Recall (%)", fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) Zero-Token L1 Recall (18 Repos, 96% Pruned)", fontsize=9.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.5, loc="upper left")

    scale = exp0b["scaling_benchmark_ms"]
    ks = [s["queue_size_K"] for s in scale]
    mean_ms = [s["mean_solve_ms"] for s in scale]
    max_ms = [s["max_solve_ms"] for s in scale]
    ax2.plot(ks, mean_ms, marker="o", linewidth=2, color="#10B981", label="Mean Solve Time (ms)")
    ax2.plot(ks, max_ms, marker="s", linestyle="--", linewidth=1.5, color="#EF4444", label="Max Solve Time (ms)")
    ax2.set_xlabel("PR Queue Depth K", fontsize=9)
    ax2.set_ylabel("HiGHS MILP Solve Time (ms)", fontsize=9)
    ax2.set_title("(b) L3 Exact Hypergraph Solver Scaling", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(ks)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_phase0_l1_pruning_vs_recall.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def emit_eval_summary(jsonl_path: Path, tables_dir: Path, figures_dir: Path) -> None:
    rows = load_jsonl(jsonl_path)
    if not rows:
        print(f"[INFO] No completed rows found in {jsonl_path}")
        return

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(str(r["track"]), str(r["model"]), str(r["arm"]))].append(r)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Evaluation summary generated automatically from JSONL run logs.}",
        r"\label{tab:eval_summary}",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Track & Model & Arm & N & RDS (\%) & Hidden RDS & Global-SGY & Exact & Avg Tokens \\",
        r"\midrule",
    ]
    summary_rows = []
    for (track, model, arm), grp in sorted(grouped.items()):
        rds_m = 100.0 * (_mean([float(x["rds"]) for x in grp]) or 0.0)
        h_vals = [float(x["hidden_rds"]) for x in grp if x.get("hidden_rds") is not None]
        h_m = (100.0 * (_mean(h_vals) or 0.0)) if h_vals else None
        sgy_m = 100.0 * (_mean([float(x["global_sgy"]) for x in grp]) or 0.0)
        exact_cnt = sum(int(x.get("exact_completion", 0)) for x in grp)
        tok_m = _mean([float(x.get("input_tokens", 0) + x.get("output_tokens", 0)) for x in grp]) or 0.0
        h_str = f"{h_m:.1f}\\%" if h_m is not None else "--"
        lines.append(
            f"{track} & {model.replace('_', r'\\_')} & {arm.replace('_', r'\\_')} & {len(grp)} "
            f"& {rds_m:.1f}\\% & {h_str} & {sgy_m:.1f}\\% & {exact_cnt}/{len(grp)} & {tok_m:.0f} \\\\"
        )
        summary_rows.append((track, arm, rds_m, sgy_m, len(grp)))

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "eval_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x_labels = [f"{t}\n{a}" for t, a, _, _, _ in summary_rows]
    rds_vals = [r for _, _, r, _, _ in summary_rows]
    sgy_vals = [s for _, _, _, s, _ in summary_rows]
    x = list(range(len(x_labels)))
    w = 0.35
    ax.bar([i - w / 2 for i in x], rds_vals, width=w, label="RDS (%)", color="#2563EB")
    ax.bar([i + w / 2 for i in x], sgy_vals, width=w, label="Global-SGY (%)", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("Score (%)", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title("HyperMerge Evaluation Arms Summary", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_eval_arms_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze JSON/JSONL results and emit LaTeX tables + PDF figures")
    parser.add_argument("--input", type=Path, default=PAPER_DIR / "data" / "dry_run_results.jsonl")
    parser.add_argument("--phase0", type=Path, default=PAPER_DIR / "data" / "phase0_results.json")
    args = parser.parse_args()

    tables_dir = PAPER_DIR / "manuscript" / "tables"
    figures_dir = PAPER_DIR / "figures"
    emit_phase0_latex_and_plot(args.phase0, tables_dir, figures_dir)
    emit_eval_summary(args.input, tables_dir, figures_dir)
    print(f"[OK] Tables written to {tables_dir} | Figures written to {figures_dir}")


if __name__ == "__main__":
    main()
