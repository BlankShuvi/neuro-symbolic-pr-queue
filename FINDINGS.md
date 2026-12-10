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
