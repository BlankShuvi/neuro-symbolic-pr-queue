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

### 终稿直出产物（历史 v2.1 归档，已由下方 Clean-Room v3 全面取代）
- 旧版 L4 AWQ v1/v2.1 原始日志完整保留归档于 `data/qwen2.5_coder_14b_instruct_awq_v1_results.jsonl` 与 `data/qwen2.5_coder_14b_instruct_awq_v2_results.jsonl`。

---

## P4 自我质疑审计后 Clean-Room **HyperMerge v3** 全量实测（2026-12-11，A100 BF16，324 局零报错）

> 针对自我审稿暴露的 7 项方法学缺陷（Prompt 词典过拟合、跨环境不公平对比、MergeStorm 循环复制、33-PR 仓 1-PR 前瞻、Algorithm 1 不一致、缺同模型直出基线与 CI 预算曲线、摘要遗漏 Global-SGY=0%），执行 **Plan A 彻底纯净重构**并在单卡 **NVIDIA A100-SXM4-40GB** 全精度 **BF16 `Qwen/Qwen2.5-Coder-14B-Instruct`** 上跑完全量 324 局（0 报错，Cell 5 自动 `runtime.unassign()` 释放 GPU）。

- **唯一数据真源**：
  - `v3` 主日志（324 行，0 error）：[qwen2.5_coder_14b_instruct_v3_results.jsonl](./data/qwen2.5_coder_14b_instruct_v3_results.jsonl)
  - 离线等预算 Public-CI 敏感性扫描（900 次回放）：[ci_budget_sweep_v3.json](./data/ci_budget_sweep_v3.json)
  - 配对 Wilcoxon 显著性检验 + 10,000 次 Bootstrap 95% CI：[paired_stats_v3.json](./data/paired_stats_v3.json)
  - QuickXplain 升级后 Phase-0：[phase0_results.json](./data/phase0_results.json)（Exp 0C 平均 CI 查询 `164.56 → 50.44`，降 **3.26×**）

### 发现 10（Track 1，严格零前瞻 + 纯净 Prompt，18 仓全量同环境对比）：RDS 与 Public-CI 查询数实现双轴帕累托全面支配（全对比 $p \le 0.041$！）

| 同环境方法（`bulkpr.rolling`, $K=32$） | Macro RDS (%) | 配对 $\Delta$ & Wilcoxon $p$（相对 Core） | Hidden RDS (%) | Global-SGY (%) | HV (↓) | CIQ (↓) | Probes (c/e) | 均耗 Tokens/仓 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LLM-Direct (Same 14B)` | 18.49 | $-43.3$ ($p<0.001$, 18W/0T/0L) | 0.00 | 0.85 | 1 | 0.0 | -- | 8,188 |
| `HyperMerge w/o L4 CDCL` | 19.05 | $-42.8$ ($p<0.001$, 18W/0T/0L) | 0.00 | 0.63 | 0 | 0.0 | 19/84 | 65,808 |
| `FIFO (Merge-Queue)` | 47.77 | $-14.0$ ($p=0.003$, 16W/0T/2L) | 5.39 | 0.00 | 61 | 32.3 | -- | 0 |
| `File-Overlap + QuickXplain` | 51.60 | $-10.2$ ($p=0.015$, 11W/1T/6L) | 13.24 | 0.00 | 54 | 58.9 | -- | 0 |
| `CI-Fixedpoint` | 53.13 | $-8.7$ ($p=0.029$, 13W/3T/2L) | 2.94 | 0.00 | 63 | 46.3 | -- | 0 |
| `L1+L3+L4 (Zero-LLM)` | 53.90 | $-7.9$ ($p=0.041$, 13W/2T/3L) | 2.94 | 0.00 | 62 | 50.4 | -- | 0 |
| **`HyperMerge-Full (+Cert. Probes)`** | **60.74** | $-1.1$ ($p=0.180$, 0W/16T/2L) | **37.25** | 0.00 | 42 | **27.7** | **18/89** | 81,545 |
| **`HyperMerge-Core (Ours)`** | **61.80** | *ref.* | **40.20** | 0.00 | **41** | **30.5** | -- | **64,892** |

- **双轴帕累托突破**：`HyperMerge-Core` 不仅 RDS 显著超越全部同环境基线（连 `Zero-LLM` 也达 $p=0.0407$），而且平均 Public-CI 查询数降至 **30.5**（`Full` 降至 **27.7**），**比 `FIFO`（32.3）、`CI-Fixedpoint`（46.3, $-34.1\%$, $p=0.003$）与 `Zero-LLM`（50.4, $-39.5\%$, $p=0.003$）都要少**；单仓平均耗时仅 **20.0 秒**（A100）。
- **三语言全胜**：**Go** 71.6%（CIQ 33.0 vs CI-FP 59.1%/47.4）、**TypeScript** 60.9%（CIQ 30.8 vs CI-FP 53.3%/50.6）、**Python** 56.3%（CIQ 28.8 vs CI-FP 49.3%/42.9）。
- **等预算 Public-CI 敏感性曲线**：诚实刻画 $B \le 24$ 极低预算区间（FIFO 贪心单测启动成本低）与真实队列区间——$B=32$ 时 `HyperMerge-Full`（48.3%）已反超 `FIFO`/`CI-FP`（47.8%）；$B=48$ 时 `Core`/`Full`（54.9%/56.8%）全线领跑；$B=64$ 时彻底收敛（62.3%/61.3% vs Zero-LLM 46.4%）。
- **诚实披露**：Track 1 整队列 `Global-SGY = 0.0%`（1/18 全局安全 vs FIFO/CI-FP 0/18）；Published 150-turn Docker 商业模型仅作为非等价参照尺度隔离列示于 Table 2 底部。

### 发现 11（Track 2，`MergeStorm v3` 全新 4 类非 click 跨文件语义冲突，20 档 × 9 臂 = 180 局）：因果证明 L1-Guided Diff Slicing 彻底消除膨胀 Token 爆炸并提升准确率
- **核心战绩**：`HyperMerge-Core` 与 `HyperMerge-Full` 均达 **73.39% Macro RDS / 89.58% Hidden RDS / 33.33% Global-SGY**（8/20 全局安全、4/20 Exact），显著碾压全部基线（`FIFO` 20.71%, `CI-FP` 32.14%, `Zero-LLM` 45.71%, `Same-14B LLM-Direct` 38.21%, `w/o L4 CDCL` 28.57%；全部基线 Global-SGY = 0.0%，配对 Wilcoxon $p=0.0097$）；`HyperMerge-Full` 双向纯认证探针实证命中 **47/93（50.5%）**。
- **严格线性 $O(K)$ 流速缩放**：$K=4 \to 64$ 总 Token 严格线性（`2.2K → 4.3K → 6.5K → 13.0K → 26.1K`）；$K=64$ 时 `HyperMerge-Core` 守住 **61.6% RDS**，同权重 `LLM-Direct` 塌陷至 **14.3%**。
- **L1-Guided Program Slicing 因果消融（`hypermerge_core` vs `hypermerge_unsliced`）**：
  - **Token 膨胀彻底打平为 $O(1)$**：无切片在 $B=1\times \to 10\times$ 膨胀下输入 Token 暴涨 **5.95×**（`8.9K → 22.6K → 36.0K → 53.2K`），启用 L1 切片后几乎零增长（`8.9K → 9.3K → 9.3K → 9.4K`，仅 **+4.6%**，10× 膨胀下省 **5.69× / 82.4%** 输入 Token，全 20 档平均省 **3.02×**）。
  - **同时显著提升语义冲突识别率**：L1 切片将 Macro RDS 提升 **+4.20 pp**（73.39% vs 69.20%，$p=0.0070$），将隐蔽违规从 56 压至 **45（-19.6%）**，并在全部膨胀档位（$B=3\times, 5\times, 10\times$）将 Hidden RDS 从 **80.0% 提升至 91.7%–93.3%（+11.7 至 +13.3 pp）**。

### 终稿直出产物（v3 定稿，待 Gate 3 拍板）
- 5 张 300-DPI 零遮挡矢量 PDF 图：[fig1_architecture.pdf](./figures/fig1_architecture.pdf)、[fig2_phase0_l1_pareto.pdf](./figures/fig2_phase0_l1_pareto.pdf)、[fig3_bulkpr_main_comparison.pdf](./figures/fig3_bulkpr_main_comparison.pdf)、[fig4_mergestorm_scaling_bloat.pdf](./figures/fig4_mergestorm_scaling_bloat.pdf)、[fig5_ablation_and_probes.pdf](./figures/fig5_ablation_and_probes.pdf)
- 4 张零 Overfull 自动生成 `booktabs` 表：[tab1_phase0_l1.tex](./manuscript/tables/tab1_phase0_l1.tex)、[tab2_bulkpr_main.tex](./manuscript/tables/tab2_bulkpr_main.tex)、[tab3_mergestorm_scaling.tex](./manuscript/tables/tab3_mergestorm_scaling.tex)、[tab4_language_breakdown.tex](./manuscript/tables/tab4_language_breakdown.tex)
- 28 篇 MCP 核验 BibTeX（新增 Junker 2004 AAAI QuickXplain）：[references.bib](./manuscript/references.bib)
- 13 页零报错、零警告、零 Overfull、零 em-dash、零 AI 味终稿 PDF：[main.pdf](./manuscript/main.pdf)（源码 [main.tex](./manuscript/main.tex)）


---

## P4 **HyperMerge v4** 终版实测（2026-12-11，Tesla T4 14.6 GB，4-bit AWQ，162/162 局 0 行报错 + 1,080 局等预算回放）

> 在 v3 基础上完成 3 项严格通用架构升级：① **统一三语言 Tree-sitter L1.5**（Python `ast` + `tree-sitter-go` + `tree-sitter-typescript` 含递归 barrel re-export 解析，零仓专属规则）；② **对称预算自适应 L4 CDCL**（修复 `B=0` 边界、新增 degree-0 隔离 PR 单查询快路径、QuickXplain 零额外查询安全证书保留、分析型预算阈值 `rem < ceil(log2(max(2, |U|))) + 1` 退回贪心验证，对称应用于全部 CDCL 基线）；③ **单卡消费级 Tesla T4 (14.6 GB) 4-bit AWQ 实测**（`Qwen/Qwen2.5-Coder-14B-Instruct-AWQ`，`--quantization awq --dtype half --max-model-len 12288 --enforce-eager`，Cell 5 自动 `runtime.unassign()` 释放 GPU）。

- **唯一数据真源（严禁与 v3 BF16 混淆）**：
  - `v4` 全量原始日志（162 行 = 18 仓 × 9 臂，0 行级报错，3/3,254 = 0.092% 单次调用 JSON 格式错误全部位于 `packaging`）：[qwen2.5_coder_14b_instruct_awq_v4_results.jsonl](./data/qwen2.5_coder_14b_instruct_awq_v4_results.jsonl)
  - `v4` 3 语言 Tree-sitter Phase-0 实测：[phase0_results_v4.json](./data/phase0_results_v4.json)
  - `v4` 离线等预算 Public-CI 扫描（1,080 局，972/972 有限预算 100% 满足 `CIQ <= B` 且 0 拒绝）：[ci_budget_sweep_v4_14b_awq.json](./data/ci_budget_sweep_v4_14b_awq.json)
  - `v4` 等预算配对检验：[paired_stats_v4_14b_awq.json](./data/paired_stats_v4_14b_awq.json)
  - `v4` 在线 18 仓全量配对统计 + 三语言 `v3` vs `v4` 拆解：[online_stats_v4_14b_awq.json](./data/online_stats_v4_14b_awq.json)
  - `v3` 保存图 + `v4` 自适应 L4 消融对照（剥离 L4 贡献）：[ci_budget_sweep_v4_adaptive_on_v3graph.json](./data/ci_budget_sweep_v4_adaptive_on_v3graph.json)

### 发现 12（Phase-0 v4）：统一 3 语言 Tree-sitter L1.5 无边爆炸、全面拉升 Go/Python/TypeScript 召回
- **全 18 仓（9,088 候选对）**：保留 **695 对（剪枝 92.35%，在线建图 129.2 ms）**，直接召回 **85.86%**、簇召回 **92.42%**（`depends_on` 100.0% 簇 / 98.77% 直接）、隐藏直接召回 **65.00%**、隐藏簇召回 **80.00%**（盲区 38 → 28）。
- **分语言提升（Diff-Only L1 Core → v4 3-Lang Tree-sitter L1.5）**：
  - **TypeScript（5 仓）**：直接召回 `70.69% → 79.31%`（**+8.62 pp**）、簇召回 `75.86% → 89.66%`（**+13.80 pp**）、隐藏直接 `31.58% → 42.11%`（+10.53 pp）、隐藏簇 `42.11% → 68.42%`（**+26.31 pp**），仍剪枝 **93.35%**（165 边）；
  - **Python（8 仓）**：直接召回 `82.56% → 88.37%`、簇召回 `86.05% → 93.02%`、隐藏直接 `65.22% → 82.61%`、隐藏簇 `73.91% → 86.96%`（剪枝 90.58%，377 边）；
  - **Go（5 仓）**：簇召回 `92.59% → 94.44%`、隐藏簇 `77.78% → 83.33%`（剪枝 94.13%，153 边）。

### 发现 13（Track 1 v4 14B-AWQ on Tesla T4，18 仓 × 9 臂）：单卡消费级 T4 实现 63.36%–65.46% RDS、48.53% Hidden RDS（16.5× CI-FP）、解锁 4.06%–4.91% Global-SGY，且 CI 查询降至 21.33–23.44
| 同环境方法（`v4`, `bulkpr.rolling`, 4-bit AWQ 14B on T4） | Macro RDS (%) | 配对 $\Delta$ & Wilcoxon $p$（相对 Core） | Hidden RDS (%) | Global-SGY (%) | HV (↓) | CIQ (↓) | Probes (c/e) | 均耗 Tokens/仓 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LLM-Direct (Same 14B-AWQ)` | 18.49 | $-44.87$ ($p<0.001$, 18W/0T/0L) | 0.00 | 0.85 | 1 | 0.00 | -- | 8,188 |
| `HyperMerge w/o L4 CDCL` | 26.36 | $-37.00$ ($p<0.001$, 16W/2T/0L) | 7.60 | 0.85 | 4 | 0.00 | 12/94 | 64,229 |
| `FIFO (Merge-Queue)` | 47.77 | $-15.58$ ($p=0.004$, 13W/2T/3L) | 5.39 | 0.00 | 61 | 32.28 | -- | 0 |
| `File-Overlap + Adap. L4` | 51.34 | $-12.02$ ($p=0.017$, 12W/1T/5L) | 13.24 | 0.00 | 54 | 50.17 | -- | 0 |
| `CI-Fixedpoint` | 53.13 | $-10.23$ ($p=0.024$, 11W/2T/5L) | 2.94 | 0.00 | 63 | 46.28 | -- | 0 |
| `L1.5+L3+L4 (Zero-LLM)` | 53.90 | $-9.45$ ($p=0.044$, 12W/1T/5L) | 2.94 | 0.00 | 62 | 47.33 | -- | 0 |
| **`HyperMerge-Full (+Cert. Probes)`** | **61.93** | $-1.43$ ($p=0.109$, 0W/15T/3L) | **43.63** | **4.06** | 38 | **21.33** | **11/98** | 78,760 |
| **`HyperMerge-Core (Sliced)`** | **63.36** | *ref.* | **48.53** | **4.06** | **37** | **23.44** | -- | **63,089** |
| **`HyperMerge-Unsliced`** | **65.46** | $+2.10$ ($p=0.441$, 7W/8T/3L) | **44.61** | **4.91** | 39 | **22.72** | -- | 67,167 |

- **CI 效率再降 23%**：相比 v3 BF16 Core（30.50 CIQ），v4 Core 将平均 Public-CI 查询压低至 **23.44**（$-7.06$, $p=0.0095$, 14/18 仓更少；较 `FIFO` 32.28 降 27.4% $p=0.035$，较 `CI-Fixedpoint` 46.28 降 **49.3%** $p<0.001$）；`Full` 压至 **21.33**（较 `CI-FP` 降 **53.9%** $p<0.001$），`attrs` 与 `networkx` 均仅需 **2 次 CI 查询**收敛！
- **解锁非零 Track 1 Global-SGY（`sqlc` 机制）**：Go Tree-sitter L1.5 使 `sqlc` 候选边从 23 增至 41（仍剪枝 92.2%），L2 全数捕获 3/3 隐藏冲突（`HV=0`, `HidRDS=100%`），`Unsliced` 达 **96.67% RDS / 88.46% Global-SGY**（8 CIQ），`Core` 达 **83.33% RDS / 73.08% SGY**，`Full` 达 76.67% RDS / **73.08% SGY**，拉动 18 仓均值升至 **4.06%–4.91%**（全部非 LLM 基线 0.00%）。
- **分语言对照（v3 BF16 → v4 4-bit AWQ）**：
  - **Go（5 仓）**：`Core` `71.56% → 79.72%`（+8.16 pp, HidRDS 75.0%, CIQ `33.0 → 20.0`, SGY 14.6%），`Unsliced` **81.50%**（18.4 CIQ, 17.7% SGY）；
  - **Python（8 仓）**：`Core` `56.25% → 55.90%`（HidRDS `35.12% → 41.07%`, CIQ `28.75 → 24.12`），`Unsliced` **57.01%**；
  - **TypeScript（5 仓）**：`Unsliced` `60.92% → 62.92%`（HidRDS 37.5%, CIQ 23.8, HV 8），`Core` 58.92%（CIQ `30.8 → 25.8`）。
- **诚实消融（`Unsliced` vs `Core` vs `Full`）**：在精简真实 BulkPR diff 上，`Core` 切片仅省 6.9% 输入 Token（`62.6K → 58.2K`, $p=0.0002$），但取得**最高 Hidden RDS（48.53% vs 44.61%）与最低 HV（37 vs 39）**；`Unsliced` 在紧凑新文件上避免少量保守误拒而高 $+2.10$\,pp RDS（$p=0.441$ 不显著）。在 Track 2 膨胀 AI Diff（$3\times\text{--}10\times$，BF16）下切片则具有决定性收益（5.69× 省 Token, $+4.20$\,pp $p=0.007$）。

### 发现 14（v4 离线等预算扫描，1,080/1,080 局 100% 满足 `CIQ <= B` 且 0 拒绝）
- **$B=0$**：全部 6 个 CI 门控臂严格齐平 **19.05% RDS / 0.0 CIQ**（彻底修复 v3 的 $B=0$ 免费检查边界）。
- **$B=8$**：`Full` **36.76%**（7.3 CIQ）与 `Core` **36.21%**（7.3 CIQ）追平/略超 `FIFO`/`CI-FP`（36.29%, 8.0 CIQ, $p=0.72$/$0.80$）。
- **$B=16$**：`Core` 44.58% / `Full` 44.61%（12.8 CIQ）距 `FIFO`（46.11%, 16.0 CIQ, $p=0.76$）仅 1.5 pp，且领先 `Zero-LLM`（27.23%）**+17.35 pp ($p=0.023$)**、Hidden RDS 反超 `FIFO` +3.92 pp。
- **$B=24$**（诚实低预算区间）：`FIFO` 因截断早停暂时冲高至 53.42%（24.0 CIQ，至 $B=32$ 回落至 47.77%），`Core` 达 50.19%（17.1 CIQ, 9W/1T/8L, $p=0.586$）。
- **$B=32$（明确反超拐点）**：`Full` **58.28%**（19.8 CIQ）显著超越 `FIFO`/`CI-FP`（47.77%, 32.0 CIQ）**+10.51 pp ($p=0.0299$, 13W/2T/3L)**，`Core` **57.52%**（20.4 CIQ）领先 `FIFO` +9.74 pp（$p=0.055$; Hidden RDS +38.24 pp $p=0.002$）并显著领先 `Zero-LLM`（39.30%, $+18.21$\,pp $p=0.0065$）。
- **$B=48$ 与 $B=64/\infty$**：`Full` 于 $B=48$ 饱和在 **61.06%**（21.8 CIQ），`Core` 于 $B=64$ 饱和在 **62.49%**（23.8 CIQ；14/18 仓与在线 Linux 比特一致，2 仓等基数 HiGHS 平局打破差异导致 $-0.87$\,pp）。

### 终稿直出产物（v4 定稿，待 Gate 3 拍板）
- 5 张 300-DPI 零遮挡矢量 PDF/PNG 图：[fig1_architecture.pdf](./figures/fig1_architecture.pdf)、[fig2_phase0_l1_pareto.pdf](./figures/fig2_phase0_l1_pareto.pdf)、[fig3_bulkpr_main_comparison.pdf](./figures/fig3_bulkpr_main_comparison.pdf)、[fig4_mergestorm_scaling_bloat.pdf](./figures/fig4_mergestorm_scaling_bloat.pdf)、[fig5_ablation_and_probes.pdf](./figures/fig5_ablation_and_probes.pdf)
- 5 张全自动直出 `booktabs` 表：[tab1_phase0_l1.tex](./manuscript/tables/tab1_phase0_l1.tex)、[tab2_bulkpr_main.tex](./manuscript/tables/tab2_bulkpr_main.tex)、[tab3_mergestorm_scaling.tex](./manuscript/tables/tab3_mergestorm_scaling.tex)、[tab4_language_breakdown.tex](./manuscript/tables/tab4_language_breakdown.tex)、[tab5_budget_sweep.tex](./manuscript/tables/tab5_budget_sweep.tex)
- 28 篇 MCP 核验 BibTeX（含 AWQ 与 QuickXplain）：[references.bib](./manuscript/references.bib)
- 终稿源码与编译 PDF：[main.tex](./manuscript/main.tex)、[main.pdf](./manuscript/main.pdf)
