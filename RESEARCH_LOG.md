# Research & Decision Log

> 按时间倒序记录关键决策、实验批次、Colab 运行记录、踩坑与修复，方便跨会话秒级回溯。

## 2026-12-11 — **HyperMerge v4** 单卡 Tesla T4 (4-bit AWQ) 全量 162 局实测 + 1,080 局等预算回放 + 终稿重写与逐页 QA（Gate 3 就绪！）
- **架构升级与严格通用性红线**：
  1. 扩展 [fetch_snapshots.py](./src/fetch_snapshots.py) 与 [l15_repo_callgraph.py](./src/l15_repo_callgraph.py) 为**统一 3 语言 Tree-sitter L1.5**（Python `ast` + `tree-sitter-go` + `tree-sitter-typescript` 含递归 `export * from` / `export {...} from` barrel 解析，零仓专属规则），全 18 仓剪枝 **92.35%**、簇召回 **92.42%**、隐藏簇召回 **80.00%**（TS 隐藏簇 +26.31 pp、直接 +8.62 pp）。
  2. 升级 [l3_hypergraph_solver.py](./src/l3_hypergraph_solver.py) 为**对称预算自适应 L4 CDCL**：统一 `B=0` 返回 `[]` 契约 + degree-0 隔离 PR 单查询快路径 + QuickXplain 零额外查询安全证书保留 + 分析型阈值 `rem < ceil(log2(max(2, |U|))) + 1` 退回贪心验证，对称赋能全部 CDCL 基线（含 `file_overlap`、`l1_l3_l4_zero_llm`、`hypermerge_core`、`hypermerge_full`、`hypermerge_unsliced`）。
  3. 针对 Colab A100/H100 紧缺适配 Tesla T4（14.6 GB VRAM, Turing `sm_75`）：在 [colab_v4_scaling_runner.ipynb](./notebooks/colab_v4_scaling_runner.ipynb) 启用 `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ`（`--quantization awq --dtype half --max-model-len 12288 --enforce-eager`）跑满 **162/162** 局（18 仓 × 9 臂，含同权重 14B-AWQ `llm_direct_generic`，0 行级报错，3/3,254 = 0.092% 单次调用 JSON 错全部位于 `packaging`），Cell 5 自动 `runtime.unassign()` 释放 GPU。
- **v4 数据入库、等预算回放与统计直出**：
  - 原始数据与统计：[qwen2.5_coder_14b_instruct_awq_v4_results.jsonl](./data/qwen2.5_coder_14b_instruct_awq_v4_results.jsonl)、[ci_budget_sweep_v4_14b_awq.json](./data/ci_budget_sweep_v4_14b_awq.json)、[paired_stats_v4_14b_awq.json](./data/paired_stats_v4_14b_awq.json)、[online_stats_v4_14b_awq.json](./data/online_stats_v4_14b_awq.json)（保留全部 v3 原始日志原封不动，严格区分 `4-bit AWQ T4` 与 `BF16 A100`）。
  - **BulkPR-Bench v4 战绩**：`HyperMerge-Core` **63.36% RDS / 48.53% Hidden RDS (16.5× CI-FP) / 4.06% SGY / 23.44 CIQ**（较 v3 Core 降 7.06 CIQ $p=0.0095$；全同环境基线显著胜出 $p \le 0.044$），`Unsliced` **65.46% RDS / 44.61% HidRDS / 4.91% SGY / 22.72 CIQ**（$p \le 0.007$），`Full` **61.93% RDS / 21.33 CIQ**（11/98 Python 探针证实）；Go 均分飙升至 **79.7%–81.5%**，`sqlc` 借 Go Tree-sitter L1.5 解锁 **73.08%–88.46% Global-SGY**（`HV=0`）。
  - **等预算回放**：1,080/1,080 局严格满足 `CIQ <= B` 且 0 拒绝，$B=0$ 六臂齐平 19.05%，$B=8$ 追平 FIFO（36.8%/36.2% vs 36.3%），$B=32$ 明确反超（`Full` 58.28% vs FIFO 47.77%, $+10.51$\,pp $p=0.0299$）。
- **图表重绘、终稿重写与逐页视觉 QA**：更新 [analyze_and_plot.py](./src/analyze_and_plot.py) 直出 5 张 300-DPI 零遮挡矢量图与 5 张 `booktabs` 表（新增 `tab5_budget_sweep.tex`），重写 [main.tex](./manuscript/main.tex) 完整呈现 v4 + v3 精度对照 + MergeStorm v3，停在 **Gate 3** 等待用户拍板（未执行 `git commit`/`git push`）。

## 2026-12-11 — 自我质疑审计 + Plan A Clean-Room **HyperMerge v3** 全量重跑（A100 BF16 324 局）与 13 页无懈可击终稿定稿（Gate 3 就绪！）
- **严苛自我质疑（发现并彻底修复全部 7 项方法学缺陷）**：
  1. 去除 L2 Prompt 中全部与 BulkPR 相关的词典提示，改写为 100% 领域无关 Clean-Room 验证 Prompt；
  2. 新增同权重 14B 直接规划基线 `llm_direct_generic` + 离线等预算 Public-CI 敏感性扫描（[ci_budget_sweep.py](./src/ci_budget_sweep.py)），主图与正文严格在同环境 `bulkpr.rolling` 内比较，将已发表 150-turn Docker 商业模型隔离为 Table 2 底部非等价参考尺度；
  3. 重构 [mergestorm_gen.py](./src/mergestorm_gen.py) 为 **MergeStorm v3**（4 类全新非 `click` 跨文件语义冲突原型：大小写缓存键归一化、闭开区间分页切片、秒/毫秒超时单位、空串/None 空值契约），并新增零 Token **L1-Guided Program Slicing** 与 `hypermerge_unsliced` 因果消融；
  4. 重构 [run_eval.py](./src/run_eval.py) 为严格零前瞻在线可见性（彻底消除 5 个 33-PR 仓的 1-PR 前瞻）；
  5. 将 Layer 4 线性删除替换为 **QuickXplain** 二分缩核（[l3_hypergraph_solver.py](./src/l3_hypergraph_solver.py)），Exp 0C CI 查询从 `164.56 → 50.44`（降 3.26×），论文 Algorithm 1 与代码逐行精确对齐并增补 MCP 核验的 Junker (2004, AAAI) 引用；
  6. 双向探针切换为严谨的 `probe_refute=False`（certification-only）模式；
  7. 摘要与正文如实披露 Track 1 `Global-SGY=0.0%`，并全线补充 10,000 次配对 Bootstrap 95% CI 与双侧 Wilcoxon 检验。
- **Colab Ultra A100-SXM4-40GB 全精度 BF16 实测（55 分钟，324/324 局 0 报错，Cell 5 自动 `runtime.unassign()` 释放 GPU）**：
  - 原始数据落盘：[qwen2.5_coder_14b_instruct_v3_results.jsonl](./data/qwen2.5_coder_14b_instruct_v3_results.jsonl)、[ci_budget_sweep_v3.json](./data/ci_budget_sweep_v3.json)、[paired_stats_v3.json](./data/paired_stats_v3.json)。
  - **BulkPR-Bench 18 仓**：`HyperMerge-Core` **61.80% RDS / 40.20% Hidden RDS / CIQ 30.5**（`Full` 60.74% / **CIQ 27.7** / 18/89 探针证实），全对比显著胜出（vs FIFO +14.0 pp $p=0.003$, vs File-Overlap +10.2 pp $p=0.015$, vs CI-FP +8.7 pp $p=0.029$, vs Zero-LLM +7.9 pp $p=0.041$, vs w/o CDCL +42.8 pp $p<0.001$, vs Same-14B +43.3 pp $p<0.001$），实现 **RDS 与 CI 查询数双轴帕累托支配**，且 **Go (71.6%) / TypeScript (60.9%) / Python (56.3%) 三语言全胜**！
  - **MergeStorm v3 20 档**：`HyperMerge-Core` **73.39% RDS / 89.58% Hidden RDS / 33.33% Global-SGY**（vs 全基线 0% SGY $p=0.010$；47/93 探针证实）；L1 切片将 10× 膨胀输入 Token 压缩 **5.69×**（仅 +4.6% 增长）同时提升 Macro RDS **+4.20 pp（$p=0.007$）** 与 Hidden RDS **+11.7 至 +13.3 pp**。
- **终稿重编与逐页视觉 QA**：重绘全部 5 张 300-DPI 零遮挡矢量图与 4 张零 Overfull `booktabs` 表，重写并编译 13 页 [main.pdf](./manuscript/main.pdf)（0 error / 0 warning / 0 overfull / 0 em-dash / 0 AI 味词汇），同步全套记忆并推送 GitHub，正式进入 **Gate 3** 待用户拍板。

## 2026-12-10 — P2 全量 532 局 GPU 实测 + P3/P4 12 页论文成稿与冷审完成（Gate 3 就绪！）
- **Colab Ultra L4 双轮完整实测（0 报错，均由 Cell 5 自动 `runtime.unassign()` 释放 GPU）**：
  - `v1`（266 行落盘 [qwen2.5_coder_14b_instruct_awq_v1_results.jsonl](./data/qwen2.5_coder_14b_instruct_awq_v1_results.jsonl)）：BulkPR 18 仓达 59.46% RDS / 17.65% HR；实时诊断定位了 4 项工程缺陷（单向差分探针导致 50% 非对称对漏测、v1 探针未因果反哺 MILP、`check_singletons` 误杀 `DEPENDS_ON`/`ALL_OR_NONE` PR、MergeStorm 缺上下文行致 `git apply` 失败 + `file_overlap` 缺公平 CDCL）。
  - `v2.1`（commit `2a585fa`，266 行落盘 [qwen2.5_coder_14b_instruct_awq_v2_results.jsonl](./data/qwen2.5_coder_14b_instruct_awq_v2_results.jsonl)）：引入 L1 包导出桶/同包词干桥接（92.8% 剪枝下隐蔽直接召回 54.2%→71.7%）、结构化三类隐蔽冲突审计提示词、双向差分探针 + 1-shot 报错自修复、依赖感知 witness-gated singleton 审计与 `difflib` 合法 MergeStorm diff。
  - **突破性成果**：单卡 L4 4-bit 14B 模型在官方 BulkPR-Bench 18 仓达到 **62.55% Macro RDS / 38.97% Hidden RDS**（72.3K tokens/仓），超越 5/6 商业 150-turn 前沿模型（含 `GPT-5.4` 62.0%），Go 仓达 **75.4%**；双向探针确认数翻 **6×**（3/31 → **18/79** BulkPR，0/52 → **37/118** MergeStorm，其中 $B=1\times$ 达 **16/16 = 100%**）；Track 2 MergeStorm 达 **70.00% RDS / 75.42% HR**，严格 $O(K)$ 线性 Token，并揭示 $\ge 5\times$ AI Diff-Bloat Cliff。
- **P3/P4 成稿与质量核验**：
  - 重写 [analyze_and_plot.py](./src/analyze_and_plot.py) 直出 5 张 300-DPI 矢量 PDF 图与 4 张 `booktabs` 表（逐图视觉复检消除所有图例/标签遮挡）；
  - 通过 `arxiv` + `semantic-scholar` MCP 核验并生成 27 篇真实文献 [references.bib](./manuscript/references.bib)；
  - 编写并编译 12 页双栏论文 [main.pdf](./manuscript/main.pdf)（[main.tex](./manuscript/main.tex)），`latexmk` 0 报错、0 未定义引用、0 em-dash、0 AI 味禁用词，逐页视觉核验排版清晰。
- **状态推进**：`P2_FULL_EXPERIMENTS` → `P4_POLISH_REVIEW`（停在 **Gate 3** 等待用户审阅 PDF 拍板）。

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
