# 文献调研与查重笔记（Paper 03: HyperMerge）

> 核验基准日：2026-12-10｜下列所有 arXiv 论文均已通过 `arxiv` MCP 实时检索并核验标题、作者、年份与摘要/正文核心数字（严禁凭记忆编造引用）。

---

## 一、核心基准靶子（Direct Benchmark Anchor）

1. **`arXiv:2608.02685` — *BulkPR-Bench: Benchmarking Queue-Level Governance of Interacting Pull Requests***（Zetong Xiong, Qiao Zhao, Jun Zhang, ..., Yehua Yang; **2026.08, KDD 2027 录用**; 开源仓 `Eureka246/BulkPR-Bench-Release` v1.0.1, MIT/CC-BY-4.0）
   - **基准构成**：18 个真实开源仓（8 Python: `attrs`, `click`, `langgraph`, `networkx`, `openai-agents-python`, `packaging`, `python-sdk`, `rich`; 5 Go; 5 TypeScript）、581 个构造候选 PR、222 条黄金关系原子、64 个隐藏验证器（12%–42% 黄金关系对公共 CI 不可见！）。
   - **7 类关系分类**：`pairwise conflict`、`higher-order conflict`、`dependency`、`all-or-none group`、`must-reject`、`duplicate`、`supersedes`；单个仓的最大连通分量 `Max comp` 仅为 3–7 个 PR！
   - **已测基线与惨淡现状（Buffered $K=32$）**：
     - 3 个确定性公共 CI 基线：`CI-Fixedpoint` RDS 53.1%、Global-SGY 0.0%；`Merge-Queue` & `Batch-Greedy` RDS 47.8%、Global-SGY 0.0%。
     - 6 个前沿模型（统一 Claude Code 通用 Scaffold）：`Claude-Opus-4.8`（RDS 66.6%, Global-SGY 5.6%, CriticalRecall 57.7%, Exact 3/54）、`GPT-5.4`（RDS 62.0%, Global-SGY 13.0%, CriticalRecall 52.1%, Exact 2/54）、`GLM-5.2`（57.9%, 2.0%）、`Kimi-K3`（49.4%, 5.3%）、`Qwen3.7-Max`（47.2%, 0.1%, 0/54）、`DeepSeek-V4-Pro`（40.9%, 0.3%, 0/54）。
     - **核心病灶**：324 次前沿模型运行中 **69.8%（226/324）以不安全合并告终**，仅 **8/324（2.5%）完全解对**；但当供给黄金关系图（`gold-fed`）时 RDS 跃升至 **77.5%–99.1%**（+22.3~+50.2 分），且一旦显式恢复了某条关系，模型遵守率高达 **98.1%–100%**！
   - **与我们的精准切口**：原文无专用 Solver，第 8 节明确点出未来工作为 *"a dedicated bulk-PR harness [that] could maintain a richer interaction graph, plan within buffer limits, and replan after gate feedback"*——正好对应我们的 4 层神经符号超图引擎 `HyperMerge`！

---

## 二、AI 编程生产力悖论与高流速并发冲突背景证据

2. **`arXiv:2611.18939` — *Level Up! AI-Driven Challenges and Adaptations to Code Review Practices***（Kaia Newman, Christian Bird, Jenna Butler, Emerson Murphy-Hill; 微软研究院, 2026.11）
   - $n=2,590$ 开发者问卷 + $n=24$ 访谈证实：**AI 写码快于人类审阅造成系统性瓶颈，且单纯使用 AI Code Review 与缓解 PR 洪峰压力无相关性**；开发者最看重验证前移与注意力优先级治理。
3. **`arXiv:2610.34933` — *What Will Replace Pull Requests? Rethinking Software Collaboration for AI Agents***（Christoph Treude, Sebastian Baltes; 2026.10）
   - 综述 31 家机构 50 份实践文档，指出 AI Agent 每月提交数百万 PR 正在压垮传统 PR 协作模式，但尚无经过充分实证的替代机制。
4. **`arXiv:2607.04697` — *AI Agent Pull Requests on GitHub: Frequency, Structure, and Merge Conflict Rates***（George Xu, Arjun Subramanian, Nithilan Karthik; 2026.07）
   - 基于 AIDev-pop（33,596 PRs / 2,807 repos）：79.4% 的 Agent PR 存在精确时间并发（一周窗口内高达 95.0%）；40.2% 仓库存在并发活跃 Agent PR 对；跨 Agent 对文本冲突率显著高于同 Agent（41.7% vs 19.8%），且 84.4% 冲突发生在源码文件、近 42% 为结构性冲突。
5. **`arXiv:2604.03551` — *AgenticFlict: A Large-Scale Dataset of Merge Conflicts in AI Coding Agent Pull Requests on GitHub***（Daniel Ogenrwot, John Businge; 2026.04）
   - 14.2 万+ AI Agent GitHub PR 大规模合并冲突数据集，印证 AI 时代集成冲突激增。
6. **`arXiv:2609.32414` — *How AI Changes DevOps Performance: A Mechanism-Based Simulation***（Mamdouh Alenezi; 2026.09）
   - 5,000 个模拟团队离散事件仿真表明：当审阅/集成队列饱和后，AI 产码提速反而通过排队效应拉长 Lead Time 并推高变更失败率与返工率。

---

## 三、最接近竞品与严格差异边界（防 F1 撞车）

7. **`arXiv:2610.04779` — *Asymmetric Repository Lineage Modeling and Verifier-Guided Coordination in Concurrent AI Coding Agents* (`MergeGym`)**（Arjun Subramanian, George Xu, Nithilan Karthik; 2026.10）
   - **做了什么**：577k 并发 PR 对，揭示 47.3% 文本冲突发生在修改文件集不相交的情况下（因 Git 三路合并共同祖先谱系漂移），用分支谱系特征预测 `git merge-tree` 冲突并指导调度。
   - **差异轴**：原文明确限定**仅检查文本合并性（`git merge-tree`）**，明确把编译、测试、语义与规范验证列为未来工作；无多 PR 子集选择、无依赖/All-or-None/隐藏语义冲突求解。
8. **`arXiv:2610.07261` — *Verifying Coordination in Parallel Coding Agents: NP-Bench and a Scheduling Planner* (`Nerveplane`)**（Sumanyu Muku; 2026.10）
   - **做了什么**：写码前的集中式调度器，按预声明 Scope 划分不相交工作域并沿 producer→consumer 图排序合并。
   - **差异轴**：前置集中式派单，不治理已并发提交的去中心化冲突/重复/含缺陷 PR 队列。
9. **`arXiv:2610.30074` — *Parallel AI Agent Collaboration as Graph-Structured Distributed Block Optimization***（Hanmin Li, Yury Demidovich, Peter Richtárik; 2026.10）
   - **做了什么**：理论证明在已知依赖图 $G$ 与可精确评估标量目标下，分数着色合并保留 $1/\chi_f(G)$ 局部改进。
   - **差异轴**：假设依赖图与目标函数已知；不从代码 Diff 恢复未知交互图，不覆盖 7 类非对称/高阶/隐藏语义约束。
10. **`arXiv:2601.13295` (`CooperBench`) / `arXiv:2609.25396` (`STALE`) / `arXiv:2611.00314` (`ParallACT`) / `arXiv:2610.00583` (`Worse Together`) / `arXiv:2608.23740` (`AgentRoom`) / `arXiv:2603.21489` (`CAID`) / `arXiv:2609.32965` (`Relic`)**
    - **做了什么**：揭示并行编码 Agent 的“协调诅咒”（成功率骤降 30%–46%，聊天几乎无效、文件锁/CRDT 难防跨文件语义冲突），并探索编码阶段的协调机制。
    - **差异轴**：均作用于**编码生成期**（且多为 $N=2$ Agent）；我们作用于**集成交付队列期**（任意去中心化人类/异构 Agent 提交的 $K=4\to 64$ 并发 PR 队列，不侵入开发者本地工具链）。
11. **工业与传统软工 CI 合并队列**：`PRioritize` (`arXiv:2508.08342`, Jungwirth & Fraser)、Uber `SubmitQueue` (`arXiv:2501.03440`, Juloori 等)、`Olmedo et al.` (ENASE 2022)、`RefFilter` (`arXiv:2510.01960`, Lira/Borba 等)、`Pointer Analysis for Semantic Conflict` (`arXiv:2507.20081`)、`LLM Tests for Semantic Conflict` (`arXiv:2507.06762`)。
    - **差异轴**：工业队列与 `PRioritize`/`SubmitQueue` 仅按单个 PR 失败概率或粗粒度构建目标排序/分桶，不建模跨 PR 语义冲突与 7 类复合关系；传统静态语义冲突检测仅做**两两分支检测**，缺乏队列级组合优化与在线闭环重规划。

---

## 四、待 P3 阶段补全真实 BibTeX 清单

以上所有论文均可在 P3 成稿前通过 `arxiv` / `semantic-scholar` MCP 直接导出精确 BibTeX 至 `manuscript/references.bib`。
