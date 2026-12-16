# 全算子 LMUL 预算审视表（第二轮扫描）

`budget-audit.tsv` 是对 `src/layer/riscv/` 下**全部 198 个含 RVV intrinsics 的文件**做的静态预算审视，
用于证明「register-aware 方法覆盖了整个算子库」，而不只是改了少数几个 kernel。

生成方式：对每个文件统计 `v(float32|float16|int32|... )m{1,2,4,8}(xN)?_t` 类型声明数、
`__riscv_vfmacc/vfwmacc` 类 FMA 数，并按出现过的最大 LMUL 归入预算类别。

| 预算类别 | 文件数 | 占比 | 含义 |
|---|---|---|---|
| `m8_occupied` | 113 | 57.1% | 已用 m8（占 8 寄存器），低 live-set 下多为已最优 |
| `m4_occupied` | 15 | 7.6% | 已用 m4 |
| `m2_occupied` | 17 | 8.6% | 已用 m2（部分被转换链锁死） |
| `pure_m1_hot` | 11 | 5.6% | 仍纯 m1 且 FMA ≥ 10，本轮重点改造对象 |
| `pure_m1_light` | 42 | 21.2% | 仍纯 m1 但计算轻量 |

`pure_m1_hot` 的 11 个文件（FMA 数）：

```
convolution_7x7_pack1ton.h / _fp16s.h              637 / 637
convolution_3x3_pack1ton.h / _fp16s.h              270 / 270
convolutiondepthwise_5x5_packn.h / _fp16s.h        250 / 200
convolutiondepthwise_3x3_packn.h / _fp16s.h        108 / 108
rvv_mathfun.h                                       66
interp_bicubic_packn.h                              33
rvv_mathfun_fp16s.h                                 14
```

这些正是本轮 9 个 agent 的重点目标（p1ton / dw2 / interp2 / misc2 族）。

## 判据来源

预算 `L*NR + R_op <= 32` 来自 K230 实板探测（32 个向量寄存器 v0–v31，VLEN=128），
见 `rvv-register-aware-codegen.md` §9.4 与 `register-aware-rvv-paper.md` §3.1。
方法判据（预算装得下、访问连续可交错、属 issue-bound、最优点实测决定、布局与 LMUL 共设计）
见论文 §7。

本表是**静态审视证据**，不是性能结论；每个算子的加速或回归以 K230 实板 A/B 为准。
