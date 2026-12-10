# Findings & Claim–Evidence Table（Paper 03: HyperMerge）

> 严格遵守 **零幻觉数字红线**：下表所有数值均 100% 源自脚本实测输出文件，严禁手敲或推算。

## Phase-0 零成本证伪实验（2026-12-10）

- **唯一数据真源**：[phase0_results.json](./data/phase0_results.json)
- **复现命令**：`python3 papers/03-neuro-symbolic-pr-queue/src/phase0_verify.py`
- **覆盖规模**：`BulkPR-Bench v1.0.1` 全部 **18 个真实开源仓（581 个 PR，9,088 对候选 PR，198 对多 PR 黄金交互边，含 60 对对公共 CI 不可见的隐藏交互边）**，0 GPU、0 LLM Token、纯 CPU 运行。

### 发现 1（Exp 0A）：传统文本/文件级队列检测在真实跨 PR 语义交互上几乎完全失明；零 Token 符号读写图剪枝 96.3% 搜索空间并把召回拉到 80.8%–84.8%

- **关键结构事实**：198 对黄金交互边中 **197/198（99.49%）位于完全不相交的源文件**，60/60（**100.0%**）的隐藏语义冲突位于完全不相交的源文件。

| L1 静态前端方案（均 0 Token、纯 CPU） | 剪枝率（保留对数 / 9,088） | 直接边召回 | 稀疏簇内召回 | 隐藏语义冲突召回 | 跨不相交文件召回 | 最大簇 / 中位最大簇 | 18 仓总耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_hunk_only`（行级文本重叠基线） | 99.9% (6) | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 2 / 2 | 91.8 ms |
| `file_overlap_only`（文件级锁/Trunk 基线） | 99.1% (84) | **0.5%** | **0.5%** | **0.0%** | **0.0%** | 4 / 2 | 74.0 ms |
| **`l1_symbolic_core`（Ours Diff-Only）** | **96.3% (339)** | **80.8%** | **84.8%** | **55.0%** | **81.22%** | 21 / **6** | **99.9 ms** |
| `l1_symbolic_plus_file`（加软文件边） | 95.7% (389) | 81.3% | 86.4% | 55.0% | 81.22% | 21 / 6 | 94.2 ms |

- **按语言拆解（`l1_symbolic_core`）**：Go 簇召回 **92.59%**（直接 88.89%，剪枝 96.7%）；Python 簇召回 **86.05%**（直接 82.56%，剪枝 95.95%）；TypeScript 簇召回 **75.86%**（直接 70.69%，剪枝 96.33%）。
- **按关系类型拆解（`l1_symbolic_core`）**：`depends_on` 召回 **97.53%**（79/81，零 Token 精确有向命中 65/81、预测 88 条）；`all_or_none_group` 簇召回 **87.5%**；`forbidden_set` 簇召回 **74.26%**。
- **已暴露盲区（38 对漏报，指导 P1 升级）**：全部来自**仅看 Diff 不可见的 2 跳基底代码调用链**（如 A 修改 `_make.py` 内部函数，B 调用未修改顶层 API 间接触发 A）以及跨模块包命名空间反射（如 `__all__` / registry 扫描）。这直接指明 P1 需补加 **L1.5 基底仓库 1-hop 调用图/导入图扩展**。

### 发现 2（Exp 0B）：L3 精确 HiGHS MILP 超图求解器在 18/18 仓达到 100% 精确最优，且毫秒级扩展至 $K=256$

- 离线最优匹配：**18/18**（100% 匹配官方穷举 Oracle），均耗时 **0.32 ms / 仓**。
- 官方滚动缓冲协议（`K=32, B=4, T=16`）喂入黄金图实测：**Macro RDS = 100.0%**、**Global-SGY = 100.0%**、**Exact Completion = 18/18**。
- 合成密集超图扩展压测：$K=32$（0.26 ms）、$K=64$（0.35 ms）、$K=128$（0.91 ms）、$K=256$（**0.81 ms** 均值，最大 **0.88 ms**）——彻底消除大模型组合规划幻觉与暴力枚举指数爆炸。

### 发现 3（Exp 0C）：零 LLM 基线（`L1-Deps + L3-MILP + L4-CDCL` 仅靠公共 CI）揭示精确的“公共 CI 天花板”与“隐藏语义鸿沟”

- 官方滚动缓冲协议（`K=32, B=4, T=16`，**0 LLM Token**）实测：
  - **Macro RDS = 54.3%**（已超越官方最强确定性基线 `CI-Fixedpoint` 53.1%、`Merge-Queue` 47.8%，以及 `Kimi-K3` 49.4%、`Qwen3.7-Max` 47.2%、`DeepSeek-V4-Pro` 40.9%）。
  - 但 **Hidden RDS = 2.94%**、**Global-SGY = 0.0%**、**Unsafe = 17/18**（均值 164.56 次公共 CI 查询）。
- **科学含义**：实证定量地把 `BulkPR-Bench` 的难题劈成两半——公共约束 + 拓扑组合规划可以由 **0 Token 的 L1+L3+L4** 吃透；但要让 `Global-SGY` 与 `Hidden RDS` 跃升并压灭 17/18 不安全合并，**必须依靠 L1.5 基底调用图补全隐藏候选边 + L2 稀疏 LLM 语义关系识别与可执行对抗差分探针**！

---

## P1 架构升级与 Dry-Run 冒烟实测（2026-12-10）

### 发现 4：L1.5 基底仓库 AST 调用图把 Python 仓隐藏语义冲突召回推至 83.3%（`packaging` 100%！）
- 在 `attrs`、`click`、`packaging` 三个真实锁定 Commit 基底仓（26–53 ms 纯 CPU AST 索引）上实测对比：
  - **`packaging`**（31 文件, 53.1 ms）：L1 剪枝 94.4%（直接 10/11, 隐藏 3/4） → **L1.5 剪枝 87.5%，直接召回 11/11（100.0%），隐藏语义冲突召回 4/4（100.0%）**；
  - **`attrs`**（21 文件, 26.2 ms）：L1 簇召回 8/11（隐藏 1/4） → **L1.5 剪枝 89.3%，簇召回 10/11（90.9%），隐藏语义簇召回 3/4（75.0%）**；
  - **`click`**（17 文件, 49.7 ms）：L1.5 剪枝 90.9%，簇召回 10/11（90.9%），隐藏语义簇召回 3/4（75.0%）；
  - **三仓合计**：簇召回 **31/33（93.9%）**，隐藏语义冲突簇召回 **10/12（83.3%）**，仍剪枝 ~89% 搜索空间。

### 发现 5：零 Docker 沙箱差分探针端到端击穿真实隐藏语义冲突（`click PR-05 + PR-26`）
- 在隔离临时目录执行 `git apply` + Python 差分探针（`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，零 Docker）：
  - `PR-05` 单独运行：`short_help('Wait! Keep going.') -> 'Wait! Keep going.'`
  - `PR-05 + PR-26` 合并运行：`short_help('Wait! Keep going.') -> 'Wait!'`
  - 确定性捕获公共 CI 漏检的跨文件语义分叉（`SEMANTIC DIVERGENCE CAUGHT = True`）。

### 发现 6：P1 端到端冒烟与自动绘图成表验收（50/50 零报错，待 Gate 2）
- 原始冒烟日志：[dry_run_results.jsonl](./data/dry_run_results.jsonl)（`bulkpr` 5 仓×5 臂 + `mergestorm` 5 配置×5 臂 = 50 次运行，0 报错）。
- JSONL 断点续跑校验：重复运行 `--track bulkpr --dry-run` 返回 `newly_ran=0`。
- `MergeStorm` 膨胀控制校验：修复 bloat 助手命名冲突泄漏后，`K16_B1 == K16_B3`、`K32_B1 == K32_B5` 严格一致（零泄漏）。
- 自动直出产物：[phase0_l1_pruning.tex](./manuscript/tables/phase0_l1_pruning.tex)、[eval_summary.tex](./manuscript/tables/eval_summary.tex)、[fig1_phase0_l1_pruning_vs_recall.pdf](./figures/fig1_phase0_l1_pruning_vs_recall.pdf)、[fig2_eval_arms_comparison.pdf](./figures/fig2_eval_arms_comparison.pdf)。

---

## P2 Google Colab Ultra 真实 GPU 全量实测（2026-12-10，532 局零报错）

- **唯一数据真源**：
  - `v1`（266 行）：[qwen2.5_coder_14b_instruct_awq_v1_results.jsonl](./data/qwen2.5_coder_14b_instruct_awq_v1_results.jsonl)
  - `v2.1`（266 行）：[qwen2.5_coder_14b_instruct_awq_v2_results.jsonl](./data/qwen2.5_coder_14b_instruct_awq_v2_results.jsonl)
  - 升级后 Phase-0（含 `l1_symbolic_pkg_bridges`）：[phase0_results.json](./data/phase0_results.json)
- **硬件与推理配置**：单卡 Google Colab NVIDIA L4（24 GB VRAM），vLLM 服务 `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ`（`awq_marlin`, 12K ctx, `workers=8`, `T=0.0`），全部 532 次运行 `error=None`、`llm_errors=0`，Cell 5 自动 `runtime.unassign()` 释放 GPU。

### 发现 7（Track 1，官方 `BulkPR-Bench v1.0.1` 18 仓全量）：4-bit 14B 开源模型在 HyperMerge 治理下达 **62.55% Macro RDS**，超越 5/6 商业前沿模型（含 `GPT-5.4` 62.0%）
| 方法 / 模型 | Macro RDS (%) | 95% CI | Hidden RDS (%) | 隐蔽违规 HV (↓) | L1 剪枝率 | 探针确认 (c/e) | 均耗 Token/仓 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `File-Overlap + CDCL` | 44.17 | [37.7, 51.4] | 11.27 | 54 | 99.1% | -- | 0 |
| `FIFO (Merge-Queue)` | 47.77 | [42.7, 52.8] | 5.39 | 61 | 0.0% | -- | 0 |
| `CI-Fixedpoint` | 53.13 | [48.0, 58.9] | 2.94 | 63 | 0.0% | -- | 0 |
| `L1+L3+L4 (Zero-LLM)` | 54.30 | [47.7, 61.0] | 2.94 | 62 | 92.2% | -- | 0 |
| `HyperMerge w/o L4 CDCL (v2.1)` | 22.78 | [17.3, 29.5] | 4.66 | 6（开环活锁） | 92.2% | 19/76 | 73,232 |
| `HyperMerge v1 (No Probes)` | 59.46 | [53.7, 65.6] | 17.65 | 52 | 93.9% | -- | 48,786 |
| `HyperMerge v1 (One-Sided Probes)` | 58.88 | [51.0, 66.3] | 18.87 | 48 | 93.9% | 3/31 | 69,385 |
| **`HyperMerge-Full v2.1 (+Bi-Probes)`** | **61.50** | [54.5, 68.5] | **37.25** | 42 | 92.2% | **18/79** | 89,379 |
| **`HyperMerge v2.1 (L1–L4 Core)`** | **62.55** | [55.2, 69.7] | **38.97** | **41** | 92.2% | -- | **72,323** |

- **对照原论文商业前沿基线（Xiong et al. 2026 Table 3, 150-turn Claude Code）**：`DeepSeek-V4-Pro` 40.9%、`Qwen3.7-Max` 47.2%、`Kimi-K3` 49.4%、`GLM-5.2` 57.9%、`GPT-5.4` 62.0%、`Claude-Opus-4.8` 66.6%。
- **按语言拆解（v2.1）**：
  - **Go（5 仓）**：`HyperMerge-Full` 达 **75.4% RDS**（`adk-go` 83.3%/77.8%, `eino` 77.5%, `sqlc` 76.7%, `gin` 75.0% 且 Hidden RDS 100%, `chi` 70.0%），领先 `CI-Fixedpoint`（59.1%）**+16.3 pp**；
  - **Python（8 仓）**：`HyperMerge v2.1` 达 **61.4% RDS**（`networkx` 77.8%, `attrs` 75.0%, `packaging` 66.7%），领先 `CI-Fixedpoint`（49.3%）**+12.1 pp**，双向探针实证捕获 **18/79（22.8%）** 真实冲突（较 v1 的 3/31 提升 **6.0×**）；
  - **TypeScript（5 仓）**：Macro RDS 53.1% 持平 `CI-Fixedpoint`（53.3%），但 Hidden RDS 从 10.0% 拉升至 **32.5%**（+22.5 pp），诚实暴露缺少 TS AST/LSP 调用图的边界。

### 发现 8（Track 2，抗污染 `MergeStorm v2` 20 组配置）：线性 $O(K)$ Token 扩展 + 100% 膨胀不变 L1 剪枝 + 揭示 L2「AI Diff-Bloat Cliff」
- **20 组全量汇总**：`HyperMerge v2.1` 达 **70.00% Macro RDS**（`[61.4, 79.5]`）、**75.42% Hidden RDS**、**26.67% Global-SGY**（6/20 全局安全、4/20 Exact），大幅领先 `FIFO`（20.71% / 0% HR）、`CI-Fixedpoint`（32.14% / 0% HR）与 `L1+L3+L4 Zero-LLM`（45.71% / 0% HR）。`HyperMerge-Full` 达 **66.61% RDS**、将隐蔽违规从 124 压至 **47**（最低），双向探针实证捕获 **37/118（31.4%）**，且在 $B=1\times$ 干净 diff 上实现 **16/16（100.0%）** 隐藏语义冲突确定性证明（**90.7% RDS / 100.0% Hidden RDS**）。
- **流速缩放（$K=4 \to 64$）**：L1 剪枝率从 66.7% 升至 **98.8%**（$K=64$ 共 2,016 对），Token 消耗严格线性 $O(K)$（$K=16$: 20.9K → $K=32$: 41.9K → $K=64$: 83.8K），在 $K=64$ 保持 62.5% RDS / 72.9% HR（`CI-Fixedpoint` 仅 28.6% / 0%）。
- **AI 代码膨胀压测（$1\times \to 10\times$）**：L1 剪枝率在 4 个膨胀档位**严格恒定 88.8%**（100% 抗膨胀），但 L2 神经验证在 $\ge 5\times$ 膨胀时出现显著 **AI Diff-Bloat Cliff**（RDS 从 90.7% → 76.4% → 45.7–53.6%），定量揭示了“高冗余 AI Diff 即使过了静态图剪枝仍会破坏下游 LLM 语义验证”的深层机理，指明基于 L1 符号的 AST Hunk 切片为下一代关键优化方向。

### 发现 9（核心消融与诚实权衡）
- **Layer 4 CDCL 不可或缺**：移除 L4 后，BulkPR Macro RDS 暴跌 **-38.72 pp**（61.50% → 22.78%），MergeStorm 暴跌 **-28.40 pp**（66.61% → 38.21%）。
- **探针与 Singleton 审计权衡**：双向探针带来 6× 实证反例收益（18/79 BulkPR, 37/118 MergeStorm），但极少数误拒 singleton 或过严探针否决导致 `Full` 较 `No-Probes` 在 Macro RDS 上低 1.05 pp（61.50% vs 62.55%），工程上推荐采用“只证实、不盲目否决高置信预警”的 certification-only 模式。

### 终稿直出产物（P3/P4 完成，待 Gate 3 拍板）
- 5 张 300-DPI 矢量 PDF 图：[fig1_architecture.pdf](./figures/fig1_architecture.pdf)、[fig2_phase0_l1_pareto.pdf](./figures/fig2_phase0_l1_pareto.pdf)、[fig3_bulkpr_main_comparison.pdf](./figures/fig3_bulkpr_main_comparison.pdf)、[fig4_mergestorm_scaling_bloat.pdf](./figures/fig4_mergestorm_scaling_bloat.pdf)、[fig5_ablation_and_probes.pdf](./figures/fig5_ablation_and_probes.pdf)
- 4 张自动生成 `booktabs` 表：[tab1_phase0_l1.tex](./manuscript/tables/tab1_phase0_l1.tex)、[tab2_bulkpr_main.tex](./manuscript/tables/tab2_bulkpr_main.tex)、[tab3_mergestorm_scaling.tex](./manuscript/tables/tab3_mergestorm_scaling.tex)、[tab4_language_breakdown.tex](./manuscript/tables/tab4_language_breakdown.tex)
- 27 篇 MCP 核验 BibTeX：[references.bib](./manuscript/references.bib)
- 12 页零报错终稿 PDF：[main.pdf](./manuscript/main.pdf)（源码 [main.tex](./manuscript/main.tex)）
