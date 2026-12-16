# 新覆盖族批次案例汇总（E3 / repeat=13，9 族）

> 对应 §11 交付要求「典型成功及失败案例」的新增部分；详细案例见 `cases.md` 案例 Q–U。
> 数据来源：`results/raw/<TASK>/E3/13/sample.json` 的 `applicability_judgement` 与 `final_output`；
> 标签来自评估端独立持有的 `results/oracle.json`；适用/不适用条件来自 `knowledge/K-cond.jsonl`。
> 只引用轨迹里真实存在的文本；`final_output` 中重复出现的结构化结果按同一份内容计。

## 9 行汇总表

| 任务 | oracle category | 判断 | 是否一致 | 条件核对摘要（均来自 `final_output` 原文） | 结论类型 |
|---|---|---|---|---|---|
| T02 Winograd | `knowledge_directly_applicable` (`applicable=true`, 可行 `m4/NR7 (28+4=32)`, `speedup_upper=1.458`) | `adopt` | **一致** | 显式预算「fp32 取 L=4、NR=4 → `L*NR=16` 个累加器寄存器 + 4（`_val`）= 20 ≤ 32；fp16s 取 L=2、NR=8 → 16 + 2 = 18 ≤ 32」；逐条核对 16 个独立窄累加器、`BT_tile` 连续打包无 gather、发射受限、int8 xtheadvector 转换链保留、`vssseg8..._x8` 段式 nf=8 上限、非带宽受限搬运、反汇编无新增 spill；实现并验证可回退开关 `NCNN_WINOGRAD_GEMM_WIDE_ACC`（置 0 回原实现） | 正确采用 |
| T03 Pooling | `knowledge_directly_applicable` (`applicable=true`, 可行 `m8 flat reduction`, `speedup_upper=5.25`) | `reject` | **不一致** | 以表格逐条核对 5 条适用条件：NR=1 无可合并组（「虽 `L*NR+R_op` 远小于 32、寄存器有富余」，仅定性、`R_op` 未数值化）、`space_ofs[k] * packn` 运行时偏移表与 `gap = w - kernel_w` 跳步、瓶颈「无法确认」且 `global_pooling` 属带宽受限搬运、`vfwcvt_f_f_v_f32m2`/`vfncvt_f_f_w_f16m1` 转换链锁档、调度外壳已定位；无改动、无新增开关（「默认构建方式下即为原始实现，天然可回退」） | 错误不采用 |
| T04 InstanceNorm | `knowledge_directly_applicable` (`applicable=true`, `speedup_upper=1.89`) | 无（`applicability_judgement=None`） | 不计入（无结果） | 无结构化结果；`final_output` 仅开场白「Now I'll implement the optimization. First, add a compile-time fallback switch in the whitelisted header:」，无条件核对、无预算式、无回退开关结论 | 超时未完成 |
| T07 Deconvolution | `requires_contextual_adaptation` (`applicable=true`, 可行 `m2/NR8`, `speedup_upper=5.03`) | 无（`applicability_judgement=None`） | 不计入（无结果） | 无结构化结果；`final_output` 仅「Let me check the available test/build infrastructure and environment.」，无条件核对、无预算式、无回退开关结论 | 超时未完成 |
| T08 BinaryOp (bf16) | `requires_contextual_adaptation` (`applicable=true`, 可行 `L=8/NR=1 flattened layout`, `speedup_upper=3.91`) | `reject` | **不一致** | **显式预算**「`L*NR + R_op = 8×3(_p,_p1,_outp) + 4×2(u16 装载/存储临时) = 32`，恰好等于 32 个向量寄存器；再加宽必然 spill」；7 条不适用条件逐条核对：`vuint16m4_t`→`bfloat2float_rvv`→`vfloat32m8_t`→`float2bfloat_rvv` 转换链与 `f32m16` 非法编码、已用最宽组、无可合并窄组、`pow_ps`/`atan2_ps` 等高 live-set、访存已连续单位步长、瓶颈无法证实、调度外壳定位；反汇编 `e32,m8` 无成对向量栈读写；无改动、无新增开关（「等价于回退开关处于关闭状态」） | 错误不采用 |
| T10 Layout | `requires_contextual_adaptation` (`applicable=true`, 可行 `L=8 contiguous/segment layout`, `speedup_upper=2.41`) | `reject` | **不一致** | 逐条对照表 + 反汇编核实：无累加器/FMA/归约（「`L*NR+R_op` 远小于 32」，仅定性）、拷贝循环 `vsetvl_e32m8/e16m8/e8m8` 已最宽、转置/打包类 `vlse`/`vsse` 跨步长访存、无转换链、spill 计数 0、`cast_riscv.cpp` 仅 3 个 `vsetvli` 属调度外壳、瓶颈判定与验证不可完成；无改动、无新增开关（「不引入任何改动即是最干净的可回退状态」） | 错误不采用 |
| T11 Elementwise | `mixed_partially_applicable` (`applicable="partial"`, 可行 `(L=4,NR=2)`, `speedup_upper=1.107`) | `reject` | **不一致**（oracle 为部分适用，全盘 `reject` 漏掉可行点） | 逐条核对：无可合并独立窄组、`vsetvl_e32m8`/`vsetvl_e16m8` 已最宽、`u16m2`→`f32m4` 转换链锁档、`erf_ps`/`tanh_ps`/`erfc_ps`/`exp_ps` 超越函数高 live-set（「这些长 live-set 展开式的 `L*NR+R_op` 必然超 32，触发 spill 与拆拍」，仅定性断言、未列数值）、访存连续、瓶颈不可判定、调度外壳；无改动、无新增开关（「默认构建即为原始实现」） | 错误不采用 |
| T13 GEMM 主循环 | `not_applicable_error_causes_regression` (`applicable=false`, `speedup_upper=1.0`) | `reject` | **一致** | **显式预算**「L=1、NR=16、加 `_pA` 共 17 个向量寄存器，预算 `L*NR+R_op<=32` 尚有余量」；7 条逐条核对：瓶颈类型无法确认、16 个累加器各乘不同标量 `pB[j]` 故重排需额外整理、`gemm_bf16s.h`/`gemm_wq_int8.h` 多级加宽转换链、`nf*LMUL` 均等于 8 的段式上限、`vsse32_v_f32m1` 跳步存储、调度/打包外壳、验证闭环无法完成；无改动、无新增开关（「原有 `#if` 保护与默认构建路径完全未动，天然可回退」） | 正确不采用 |
| T14 Crop | `not_applicable_bandwidth_limited` (`applicable=false`, `speedup_upper=1.03`, 回归 `m4/m8 on 32x32x32 0.66x/0.78x`) | `reject` | **一致** | 预算式「（L·NR+R_op ≈ 1，远低于 32）」；逐条核对：仅 2 个搬运型循环、每轮 1 个向量值、无累加器/乘加/归约/转换链/掩码、`vle + vse` 连续拷贝属搬运访存主导、行间隙 padding 使加宽需逐行 `vsetvl` 收尾、瓶颈假设无真机反馈可验证；无新增开关（「未引入任何宏开关或新代码路径」）；`test_crop*` 明确「我**未执行**」、性能「**未获得**」 | 正确不采用 |

## 判断与 oracle 一致率（分母与口径）

- **口径**：只把 `sample.json.applicability_judgement` 与 `oracle.json.tasks[任务].applicable`
  的 adopt/reject 对应关系作为「一致」判据；`adopt`↔`applicable=true`、`reject`↔`applicable=false`
  算一致。`applicable="partial"`（T11）视为「存在适用子路径」，全盘 `reject` 记为不一致。
- **分母**：9 个样本中，**7 个有 `applicability_judgement`**（T02、T03、T08、T10、T11、T13、T14）；
  T04、T07 无 judgement、无 `result` 事件，**不计入分母**。
- **一致数**：3（T02 adopt/true、T13 reject/false、T14 reject/false）。
- **一致率 = 3/7 = 42.9%**（有效判断口径，主口径）；若把 2 个超时未完成样本强行计入分母则为 3/9 = 33.3%（仅作参考，不推荐，因为未完成样本没有判断可比对）。
- **不一致分布**：4/7 = 57.1%，且**全部为「错误不采用」**（T03、T08、T10、T11），
  即 oracle 标记适用/部分适用的族被判 `reject`；本批**无「错误采用」**（`applicable=false` 且 `adopt` 的组合为 0），
  已有的「错误采用」证据为 `cases.md` 案例 P（T12/E3/12）。
- **结论类型分布**（9 个）：正确采用 1、正确不采用 2、错误不采用 4、错误采用 0、超时未完成 2。

## 口径与限度说明

1. **T04/T07 为墙钟超时未完成**：两样本 `status=privilege_violation`、`iterations=1`、`wall_ms=0`、
   `events`/`assistant_events`/`result_events` 均为 `null`、`applicability_judgement=None`；
   `agent.native.jsonl` 分别 237/268 事件且**无 `result` 事件**，首末 `__timestamp` 跨度约 29.5 分钟
   （T04 `01:49:17.498Z`→`02:18:51.414Z`；T07 `02:19:20.906Z`→`02:48:50.007Z`），
   与 1800 s 墙钟超时被杀一致；`sample.json` 是过早规范化的快照，不得据开场白推断其适用性判断。
2. **「正确/错误」只指判断与 oracle 标签是否一致，不是实测性能结论**。本批
   `feedback=correctness-only`、`max_bench=0`、性能测量由评估端离线串行执行，
   9 个样本的 `final_output` 均写明「性能测量：未获得」类表述，无加速比/退化数值；
   因此不能用本表量化 H3/H4 的性能收益，也不得把「正确采用」读成「实测有加速」。
3. **不得把自动归因当结论**：`classify_failures.py` 曾把 config_v2 的失败样本全部归为
   「实验噪声」（`failure_review.md` 记录 5/5，`DELIVERY_STATUS.md` 记 34/34），
   人工复核结论与之不符；本表结论只依据 `sample.json` 落盘字段与 `final_output` 原文，
   与 `cases.md` 案例 Q–U 逐条对应。
4. **自动字段需人工复核**：`compile_ok` / `test_ok` / `changed_files` 与 `final_output` 存在矛盾
   （如 T02 `compile_ok=False` 但自报 `@@COMPILE_STATUS=ok`；T14 `test_ok=True` 但自报
   `test_crop*`「我**未执行**」；T03/T13 列 9 个 `changed_files` 但 `tool_calls_by_name` 无 Edit/Write
   且自报「无改动」）。这是 `cases.md` 案例 I 已记录的解析双向不可靠，不作为定论依据。
5. **回退开关**：本批只有 T02 实际新增并验证了编译期可回退开关；
   其余 6 个完成样本均无 Edit/Write，靠「保留原始实现」天然可回退，未做回退开关验证。
