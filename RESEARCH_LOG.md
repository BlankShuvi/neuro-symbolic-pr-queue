# Research & Decision Log

> 按时间倒序记录关键决策、实验批次、Colab 运行记录、踩坑与修复，方便跨会话秒级回溯。

## 2026-12-10 — Gate 2 批准 & 推送至个人 GitHub 仓库（进入 P2 Colab Ultra 全量实验）
- 用户批准 Gate 2（先跑 `Qwen/Qwen2.5-Coder-14B-Instruct`，可选追加 `32B`）并确认推送至个人 GitHub（`https://github.com/BlankShuvi/neuro-symbolic-pr-queue`）。
- 补齐 [fetch_snapshots.py](./src/fetch_snapshots.py)（零 Docker 一键拉齐 8 个 Python 锁定基底快照）、L2 `ThreadPoolExecutor` 并发请求支持（`--workers 8` 吃满 vLLM 连续批处理）、独立 [README.md](./README.md) 以及一键式 [colab_runner.ipynb](./notebooks/colab_runner.ipynb)。
- 状态推进：`P1_SETUP_DRYRUN` → `P2_FULL_EXPERIMENTS`（`gate2_dry_run_approved: true`）。

## 2026-12-10 — P1 完整管道搭建 + 50 次 Dry-Run 0 报错（就绪待批 Gate 2）
- **新增核心模块**：
  - [l15_repo_callgraph.py](./src/l15_repo_callgraph.py)：基底仓 AST 2-hop 反向调用图与模块导出读写边；在 `attrs`/`click`/`packaging` 上把簇召回拉到 31/33（93.9%）、隐藏冲突召回拉到 10/12（83.3%），`packaging` 达到 11/11（100%）与 4/4（100%）。
  - [l2_sparse_verifier.py](./src/l2_sparse_verifier.py)：OpenAI 兼容（vLLM/API）稀疏关系分类器 + 零 Docker 临时沙箱差分探针执行器（实测 0.2s 抓获 `click PR-05+PR-26` 隐藏语义冲突）+ `DryRunSymbolicBackend`。
  - [mergestorm_gen.py](./src/mergestorm_gen.py)：Track 2 抗污染高压流速（$K=4\to 64$）与 AI 代码膨胀（1×→10×）生成器；抓并修复了一个 subtle 实验泄漏坑（原先成对生成 PR 时共用 `pr_idx` 导致膨胀辅助函数同名制造伪 `SYM_WW` 边，改为按唯一 `pr_id` 命名并固定到达序 RNG 种子后严格通过膨胀不变性检验）。
  - [run_eval.py](./src/run_eval.py)、[analyze_and_plot.py](./src/analyze_and_plot.py)、[colab_runner.ipynb](./notebooks/colab_runner.ipynb)：全链路 JSONL 增量断点续跑（重跑校验 `newly_ran=0`）、单真源直出 LaTeX 表与矢量 PDF、结尾自动 `runtime.unassign()`。
- **状态**：`dry_run_passed: true`，暂停在 **Gate 2**，等待用户批准切 Colab Ultra A100 跑真实 vLLM 模型全量实验。

## 2026-12-10 — Phase-0 零成本证伪完成（18 仓 / 581 PRs 全量实测，核心假设强验证！）
- **脚本与数据**：编写并运行 [l1_symbolic_graph.py](./src/l1_symbolic_graph.py)、[l3_hypergraph_solver.py](./src/l3_hypergraph_solver.py)、[phase0_verify.py](./src/phase0_verify.py)，原始输出落盘至 [phase0_results.json](./data/phase0_results.json)，结论已记入 [FINDINGS.md](./FINDINGS.md)。
- **关键实测结果**：
  1. **颠覆性基线事实**：198 对黄金交互边中 **197/198（99.5%）跨不相交源文件**，60/60 隐藏语义冲突全部跨文件——`text_hunk_only` 召回 0.0%、`file_overlap_only` 仅 0.5%。
  2. **L1 零 Token 符号图威力**：纯 Diff-Only（99.9 ms 跑完 18 仓）剪枝 **96.3%**（保留 339/9,088 对，中位最大簇仅 6 PR），直接边召回 **80.8%**、簇内召回 **84.8%**（Go 92.6%、Python 86.1%、TS 75.9%）、`depends_on` 召回 **97.53%**、隐藏冲突召回 **55.0%**。
  3. **L3 HiGHS MILP 完美验证**：18/18 匹配官方 Oracle（RDS 100%、Global-SGY 100%、Exact 18/18），单仓求解 0.32 ms，扩展到 $K=256$ 仅 0.81 ms。
  4. **L1+L3+L4 零 LLM 基线**：在 `K=32` 缓冲协议下拿到 **54.3% Macro RDS**（0 Token 即胜 `CI-Fixedpoint` 53.1% 与 3 个前沿模型），但 **Hidden RDS 仅 2.94%、Global-SGY 0.0%、17/18 Unsafe**——精确锚定了下一步 L1.5（基底仓库 1-hop 调用图）+ L2（稀疏 LLM 分类与可执行对抗差分探针）的攻关靶点。
- **修过的 2 个工程小坑**：(a) 早期版本 `IDENT_RE` 过滤漏了 TypeScript `camelCase` 标识符，补全后 TS/总召回同步提升；(b) `PKG_EXPORT_RW` 曾按目录名匹配导致根包所有 PR 粘连（MaxComp 飙到 31），收紧为显式 import / `__all__` 后中位最大簇回落至 6。
- **下一步（P1 冲 Gate 2）**：① 为 8 个 Python 仓加上 **L1.5 基底仓库 AST 调用图扩展**，把隐藏冲突召回从 55% 推高到 85%+；② 编写 **L2 稀疏关系分类器 + 对抗差分 `pytest` 探针**并接入 `src/run_eval.py --dry-run`（5 样本零报错 + JSONL 断点续跑 + Colab Notebook）。

## 2026-12-10 — Gate 1 选题拍板 & 正式建项（Paper 03: HyperMerge）
- 用户拍板将 `HyperMerge` 建为 `03` 号论文，锁死 4 个 RQ 与双轨实验设计，并同步更新 `PORTFOLIO.md`。
