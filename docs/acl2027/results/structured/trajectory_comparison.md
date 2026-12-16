# 成功轨迹 vs 失败轨迹对比（真实轨迹证据）

数据来源：`.../01a25efe-.../subagents/*.jsonl`（34 个完整子 agent 轨迹，28MB）。
本文只引用**可追溯的 reasoning 原文片段**与实测数字，不虚构模型行为。
结构化统计见同目录 `trajectory_comparison.json`。

## 1. 投入量对比：失败不是因为「没做」

| 轨迹 | 结果 | 记录 | 工具调用 | 推理条数 | 推理字符 | prompt tokens | A/B/实测推理命中 |
|---|---|---|---|---|---|---|---|
| conv2 | 5.03× | 500 | 180 | 119 | 154k | 24.3M | 41 |
| el1 | 3.91× | 456 | 158 | 112 | 123k | 18.6M | 55 |
| norm2 | 1.89× | 537 | 189 | 134 | 104k | 22.0M | 41 |
| interp2 | 1.42× | 379 | 134 | 96 | 87k | 13.0M | 47 |
| p1ton | 1.35× | 375 | 124 | 100 | 166k | 18.4M | 45 |
| misc2 | 1.24× | 442 | 161 | 107 | 100k | 16.8M | 32 |
| **dw2** | **全回归** | 402 | 141 | 108 | 150k | 18.9M | 36 |
| **gemm2** | **全回归** | 476 | 165 | 121 | 195k | 24.6M | 49 |

**结论**：成功与失败轨迹在工具调用（124–189）、推理条数（96–134）、
prompt tokens（13–25M）、实测命中（32–55）上**没有系统差异**；
gemm2 甚至是推理字符最多（195k）、交错布局推理命中最多（31）的一个。
失败轨迹同样完成了：读源码 → 数 live-set → 实现交错布局与编译开关 →
编译 → 跑 `test_*` → 多形状 A/B → 反汇编找 spill → 回退默认值。
**所以失败不是方法执行不到位，而是结构条件不满足。**

## 2. 成功轨迹的关键决策（真实 reasoning 片段）

- **conv2（5.03×）**：识别结构 "`vfloat32m1_t _sum` … `_w` = weight vector from kptr,
  `val` = scalar broadcast；each k step 1 m1 FMA + 1 m1 weight load + 1 scalar load"，
  然后 "accumulate over multiple output channel groups (NR groups)" 并按 k 步交错权重。
  → 命中决策规则①预算、②连续可交错、③issue-bound、⑤布局共设计。
- **el1（3.91×）**：发现已有扁平化 helper
  "`__riscv_vle32_v_f32m8_f32m1` — that's the 'flattened coefficient' helper"，
  同时把 `absval_bf16s.h: u16m8 already max LMUL` 标为 "already optimal" 对照。
  消融证明**仅系数复制 0.97–1.02× 无收益，加扁平化宽 load 才 3.91×**。
- **interp2（1.42×）**：精确区分条件
  "vresize … beta constant per output row"（可宽化）与
  "bicubic … alpha varies with dx so can't simply use wide vectors"（不可宽化）；
  4 变体 × 3 轮 checksum 逐位一致后才把默认设 L=8。
- **p1ton（1.35×）**：先数 live-set
  "8 accumulators (_sum0.._sum7) + 9 weight vectors … 17 m1 vector registers live"，
  再理解参考模式 "`_w` = A operand loaded from interleaved layout
  `[kk][g0 packn][g1 packn][g2 packn][g3 packn]`"，并识别 7×7 的
  "49 loads + 49*8 = 392 FMA per tile" 瓶颈，最终选 `(L=2, NR=14)`。
- **norm2 / misc2**：低 live-set 归约与搬运，走「只加宽 LMUL + 扁平化/连续化」分支，
  L=2/4/8 逐点实测后选 L=8。

## 3. 失败轨迹的关键决策（真实 reasoning 片段）

### dw2（0.32–0.85×）
- 正确设计开关与预算："`NCNN_RVV_CONVDW_REGAWARE` … 1 = baseline, 2 = L=2/NR=8,
  4 = L=4/NR=4, 7 = L=4/NR=7"，并 "check the disassembly for spills and instruction counts"。
- **发现根因**："`c.ldsp` 179, `c.sdsp` 148, `ld` 143, `sd` 49, `vl4re32.v` 37,
  `vs4r.v` 23, `vmv4r.v` 23 — these strongly suggest **register spills**"。
- **FMA beat 不减反增**："baseline 5x5s1 1068 instructions, 175 m1 FMAs, 171 loads,
  0 spills. RA m4/NR4 1462 instructions, 90 m4 FMAs, 136 loads, 23 spill stores/37 spill
  loads … FMA beat count invariant … actually design1 does MORE beats due to padding"。
- **主动识别并回退**："Clear negative result … consistent with the static audit's prediction
  (FMA beat invariance + spills)"；"baseline (v1) is fastest in all shapes … So negative
  result. Need evidence: spills/instruction counts"；最终默认设回 `=1`。
- 甚至做了第二版设计："Design 2 better than design 1 but still slower than baseline
  (1.18x-2.1x slower). Correct sums exactly equal to baseline" —— 正确性没问题，性能仍不行。

### gemm2（0.37–0.99×）
- 明确知道适用性线索来自已有文档："Note section 9.8 says 'gemm fp16/bf16/int8 变体
  （15 文件）| 不适用 | 转换链锁 m2…'"（**答案泄漏证据**，见审计报告 §4 第 9 条）。
- 正确实现："pass `bool interleaved_A` … A tile 按 k 步交错 `[k][g0..g3 packn]`,
  B/topT 保持 baseline 布局"。
- **发现一个局部正例但整体回归**："`mode=2` (constantB prepacked) → base 0.003769 vs
  l4n4 0.002592 = **1.454x**! Interesting. Why would constantB path be so slow…"，
  随后 "So all wide variants regress on K230 for fp32 Gemm: best is L4NR4 at
  0.916~0.988x, others much worse (L2 ~0.4x, L4NR7 ~0.6x)"。
- **归因**："why does the wide path regress when im2col GEMM m4/NR4 gained 8-16%?
  Because in gemm_riscv.cpp baseline NR16 path uses **scalar broadcast B**"；
  反汇编 "relative increase: +39% l4n4, +83% l4n7, +51% l2n8, +288% l2n14 —
  consistent with regression"（spill 244 → 340/446/946，`vsetvli` 1048 → 1553）。
- **主动回退**："set default `NCNN_RVV_GEMM_LMUL=1` (baseline), keep switch"，
  并如实报告 95/95 测试通过、14 形状 × 3 轮 A/B 全回归。

## 4. 为什么失败会失败、成功会成功

按审计纪律四分归因，**两组都不是「模型决策错误」主导**：

| 维度 | 成功轨迹 | 失败轨迹 |
|---|---|---|
| 预算 `L*NR+R_op<=32` | 装得下（如 NR=7 占 28+4、L=8 占 8） | 名义装得下，但**实际 live-set 更大**：dw2 的 4 累加器(16 vreg)+kw(4)+_r(4)+bias 等让 GCC spill；gemm2 NR7/NR14 占满 32 反而最慢 |
| 操作数连续/可交错 | 权重或系数可重排成连续块，一条宽 load 服务多累加器 | 交错可行但**引入额外开销**：5×5 零填充多 1.6× beat、每 tile 多 9 次 m4 宽权重 load、A tile 交错打包开销 |
| 瓶颈类型 | issue-bound：减少指令/标量 load/循环开销直接转化为周期收益 | 宽 `vfmacc_vf` 在 C908 **拆拍**、`vset`/`vget` join/split、`vs4r.v`/`vl4re32.v` spill 往返，**硬件瓶颈吃掉前端 issue 收益** |
| FMA beat | 守恒且标量杂活减少 | 名义守恒，但**实际上升**（padding / 重载 / 拆拍） |
| 转换链 / 结构 | 无锁死、低 live-set | gemm fp16/bf16 受 widening 链锁 m2；dw2 是滑窗跨 2D 偏移 |
| 决策质量 | 实测多点选最优、正确识别不适用（el1 标 "already optimal"、interp2 区分 alpha/beta） | **同样正确**：实测多点、识别回归、反汇编归因、把开关默认设回 baseline |

**一句话**：成功轨迹成功，是因为它们的算子满足决策规则 §7 的全部五个条件
（预算装得下、访问连续可交错、issue-bound、布局共设计、实测选点）；
失败轨迹失败，是因为**同样的规则在它们的结构上给出了"不适用"的答案** ——
它们把方法正确地执行到底，得到了一个可验证的负结果，并据此回退。
这不是方法的失败，而是方法**判据能力**的证据。

## 5. 对本轮 ACL 实验的含义（RQ 直接相关）

1. 历史 agent 的 prompt **100% 注入了预算公式与适用判据**，且 gemm2 直接读到
   `docs/` 里的 "不适用" 结论 —— 因此这些轨迹**不能**证明「模型从自然语言知识中
   独立判断适用性」。它们证明的是「给定规格后能正确执行并验证」。
2. 正因为成败由**结构条件**而非投入量/知识注入量决定，E2（无条件经验）与
   E3（显式条件）的对照才有意义：E3 的价值应体现在
   **不适用任务上正确保留原实现的比例**、**硬件约束违反率**、**性能退化比例**，
   而不是正例上的峰值加速（峰值由 oracle 决定）。
3. 失败轨迹的 9 类关键词标注（`historical_failure_taxonomy.json`）里
   "数据布局改写错误" 175、"优化知识适用性判断错误" 119 命中最高，
   但这是**保守关键词线索**、需人工复核；上面逐条核对显示主因是
   **硬件瓶颈 + 编译器限制**，不是模型误解硬件事实。
4. 因此 `classify_failures.py` 的四分归因（模型决策/编译器限制/硬件瓶颈/实验噪声）
   必须保留，且失败分析要引用本节这类真实 reasoning 片段作为证据，
   不得把所有失败归因于 LLM。
