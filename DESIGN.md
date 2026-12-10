# HyperMerge 系统架构与对抗性实验设计（Paper 03）

> 对应论文：`03-neuro-symbolic-pr-queue`｜版本：v0.1（Gate 1 锁死设计稿，2026-12-10）
> 核心定位：破解“AI 日产万行代码 vs 团队集成交付卡死”的高流速交互 PR 队列治理引擎。

---

## 一、核心洞察（First Principles）

为什么前沿大模型（Claude-Opus-4.8、GPT-5.4 等）在 `BulkPR-Bench` 上面对 32 个并发 PR 时，**69.8% 会做出不安全合并，仅 2.5%（8/324）完全解对**？

从 `BulkPR-Bench` 的诊断数据中可以拆出两个正交的根本失败机制：
1. **关系发现瓶颈（Recall Collapse）**：32 个 PR 有 $\binom{32}{2} = 496$ 对潜在二元交互和数千个三元组；让 LLM 直接通读全队列文本 Diff 必然引发上下文稀释与遗漏（CriticalRecall 仅 35%–58%），而真实代码库中 **80%–90% 的 PR 对在符号/调用图上完全无关**，真正交互的连通分量（`Max comp`）通常只有 **3–7 个 PR**！
2. **组合规划幻觉与隐藏语义盲区（Planning Hallucination & Hidden CI Blindness）**：
   - 一方面，LLM 擅长局部代码语义推理，却极不擅长对“二元/高阶冲突 + 前置依赖 + All-or-None 原子组 + Duplicate + Supersedes”做全局精确组合优化；
   - 另一方面，12%–42% 的致命语义冲突/缺陷能**瞒过公共 CI 测试**（`Passes Alone, Fails Together`），纯靠公共单测与静态阅读都抓不完，必须引入**定向可执行对抗差分探针（Adversarial Differential Probes）**！

---

## 二、HyperMerge 四层神经符号超图架构

将数据库系统的**可串行化冲突图（SSI）**、编译原理的**符号级读写/调用图**、软件测试的**对抗性差分证伪**，以及运筹学的**精确 CP-SAT/ILP 求解 + CDCL 冲突子句学习**统一为一个零侵入、模块化的队列治理引擎：

```text
Incoming PR Batch (size K, e.g., K = 4..64)
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ Layer 1: Deterministic Symbolic Front-End (CPU, ~ms, 0 Token)      │
│  1. Exact `git merge-tree` pairwise textual conflict edges         │
│  2. AST / Tree-sitter Symbol Read/Write/Def-Use & Call-Graph       │
│     • Write-Write / Read-Write overlap -> Conflict/Duplicate cand. │
│     • Unresolved symbol in PR_j defined in PR_i -> Dependency cand.│
│     • Broken-alone but mutual symbol closure -> All-or-None cand.  │
│  3. Fast isolated public-test probe (flags failing singletons)     │
│  ==> Prunes 80-90% unrelated pairs -> Sparse Interaction Clusters  │
└────────────────────────────────────────────────────────────────────┘
        │  Sparse clusters C_1, ..., C_m (each size 2..7 PRs)
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ Layer 2: Sparse Neuro-Symbolic Relation & Adversarial Probing      │
│  (Colab Single-GPU vLLM: Qwen2.5-Coder / Qwen3-Coder 14B/32B)      │
│  1. Structured Symbol-Diff Classifier: predicts typed hyperedges   │
│     {conflict, higher-order, depends, all-or-none, dup, supersede, │
│      must-reject} ONLY inside each sparse cluster C_r              │
│  2. Adversarial Differential Probe Synthesizer:                    │
│     For ambiguous semantic overlaps & suspicious singletons,       │
│     generates short executable pytest/unit probes trying to BREAK  │
│     joint composition (catching hidden semantic bugs public CI     │
│     misses!) — executed in isolated temporary git worktree         │
└────────────────────────────────────────────────────────────────────┘
        │  Typed Relation Hypergraph H = (V, E_typed) + Confidence
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ Layer 3: Exact Hypergraph Combinatorial Planner (CPU OR-Tools)     │
│  CP-SAT / ILP Formulation over binary select x_i & order rank o_i: │
│   • Maximize: sum(w_i * x_i)  (safe throughput / weighted yield)   │
│   • Pairwise/Higher-order conflict S:  sum_{i in S} x_i <= |S| - 1 │
│   • Dependency (u -> v):               x_v <= x_u  &  o_u < o_v    │
│   • All-or-None group G:               x_i == x_j  for i,j in G    │
│   • Duplicate / Supersedes pair {a,b}: x_a + x_b <= 1 (+ pref)     │
│   • Must-Reject r:                     x_r == 0                    │
│  ==> Outputs provably optimal safe subset + executable batch order │
└────────────────────────────────────────────────────────────────────┘
        │  Atomic Merge Proposals -> Rolling Public Gate Execution
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ Layer 4: CDCL Gate-Feedback Replanning Loop (<50ms re-solve)       │
│  • If an atomic batch fails public CI or adversarial probe:        │
│    Delta-bisect minimal failing subset F -> add learned nogood     │
│    clause (sum_{i in F} x_i <= |F| - 1) to H -> re-solve Layer 3!  │
└────────────────────────────────────────────────────────────────────┘
```

---

## 三、双轨对抗性实验方案（彻底杜绝“数据污染”与“合成玩具”两头质疑）

### 轨 1：权威公开榜单正面硬刚 —— `BulkPR-Bench v1.0.1`（KDD 2027）
- **评测集**：优先完整覆盖 **8 个 Python 仓（257 PRs：`attrs`, `click`, `langgraph`, `networkx`, `openai-agents-python`, `packaging`, `python-sdk`, `rich`）**，并在架构复用 Tree-sitter 后扩展至 Go（5 仓）与 TypeScript（5 仓），冲击全 18 仓 581 PRs！
- **模型选择（防时间截断污染）**：主力采用发布早于 2026-08 的开源代码模型（如 Colab A100 vLLM 跑 `Qwen2.5-Coder-14B/32B-Instruct`、`Qwen3-Coder` 开源权重）+ 可选小预算 API 对照，直接对比官方已公开的 6 大前沿模型成绩（Claude-Opus-4.8 66.6% RDS / 5.6% Global-SGY；GPT-5.4 62.0% / 13.0%）。
- **核心消融（RQ2）**：逐层拆解 `-L1`（无剪枝）、`-L2 Probes`（无对抗差分测试）、`-L3 CP-SAT`（改由 LLM 规划）、`-L4 CDCL`（无门禁反馈重规划）。

### 轨 2：全新抗污染对抗压力集 —— `MergeStorm`（高流速 × 膨胀 × 隐蔽语义冲突）
为直接回答“个人效率 10× 飙升下的团队队列雪崩”并完全隔绝 `BulkPR-Bench v1.0.1` 公开污染风险，构造可控参数化压力基准：
1. **队列流速/深度缩放**：$K \in \{4, 8, 16, 32, 64\}$ 个并发在途 PR；
2. **对抗耦合密度与冲突注入**：可控注入 4 类真实 AI 团队高频交互模式——① 跨文件接口/默认值静默语义冲突（Git 零文本冲突、各自单测全绿、合并必炸）；② 两个 Agent 重复实现同一功能模块但 Schema 互不兼容；③ 多 PR 隐式前置依赖链与 All-or-None 配套变更；④ 隐藏缺陷 Must-Reject PR；
3. **AI 代码膨胀对抗（Diff-Bloat Stress）**：给队列中的 PR 系统注入 1× / 3× / 5× 语义保持型 AI 样板/重构噪声，压测纯 LLM 治理器在膨胀上下文下的召回崩溃，验证 **L1 符号级抽象视图**的抗膨胀鲁棒性！

---

## 四、零 Docker 工程落地方案（完美适配本地 Mac + Google Colab Ultra）

- **Phase-0（零 GPU、零 Token、本地 CPU 秒级验证）**：
  1. 浅克隆 `BulkPR-Bench-Release` 轻量元数据（不下载 3.5 GB 全部 18 仓，先只拉 1–2 个轻量 Python 仓如 `click`、`packaging`）；
  2. 实现 **L1 AST 符号读写冲突图** 与 **L3 OR-Tools CP-SAT 7 类关系求解器**；
  3. 跑通“L1 对黄金交互边的召回率 & 非交互对剪枝率”证伪测试 + “L3 喂入黄金图是否达到 100% Exact Completion”单元测试！
- **P1 冒烟（Colab 免费 CPU/T4 → 冲 Gate 2）**：
  - 实现 `src/run_eval.py --dry-run`（5 样本 / 1 个精简子队列）+ Google Drive JSONL 断点续跑 + `src/analyze_and_plot.py` 自动出表出图 + `notebooks/colab_runner.ipynb` 结尾 `runtime.unassign()`。
- **P2 全量实验（等用户拍板 Gate 2 后切 Colab A100/H100）**：
  - vLLM 批量推理跑完整 8 Python 仓（及可扩展 18 仓）+ `MergeStorm` 对抗缩放矩阵 + 全部消融。
