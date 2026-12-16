# 知识库来源说明与去泄漏自检

## 1. 来源边界

知识库分两类，来源互不混用：

- `K-doc.jsonl` 是 E1 用的**原始硬件文档级知识**，只允许出自 RISC-V "V" Vector Extension v1.0 规范的公开表述、`riscv_vector.h` 的 intrinsic 公开签名与文档、`/proc/cpuinfo` 与 `csrr vlenb` 在 K230/C908 上的实测记录，以及通用微架构/编译器行为的公开表述。不含任何 ncnn 优化经验、算子名结论或任务配置。
- `K-plain.jsonl` 与 `K-cond.jsonl` 是同一批优化经验条目，基础事实逐字相同，仅组织方式不同（K-cond 在基础事实段后追加六段条件与验证）。每条经验必须能追溯到**开发集任务**（T01 InnerProduct、T02 Winograd、T03 Pooling、T04 InstanceNorm）的公开描述、上述独立硬件文档，或 `SPEC.md` / `02-experiment-plan.md` 中公开的设计口径（预算式、不适用条件、验证与真机噪声控制协议）。
- `K-adapt.md` 只是流程描述，不是知识来源，也不新增知识条目。

所有 JSONL 行都带 `task_leakage_check` 字段，用来逐条标注该条的来源合规性与去泄漏结论。

## 2. K-doc 逐条来源（规范章节 / 实测命令）

| id | 覆盖项 | 来源 |
|---|---|---|
| D01 | 32 个向量寄存器 | V 1.0 §2 Vector Registers（32 个架构向量寄存器、v0 掩码用途）；`/proc/cpuinfo` 实测记录 |
| D02 | VLEN=128 | V 1.0 §2（vlenb CSR 与 VLEN）、§3（SEW 与每向量元素数）；`csrr vlenb` 实测读出 16 字节 |
| D03 | LMUL 与寄存器占用关系 | V 1.0 §3.4 / §4（LMUL 档位、寄存器组与组号对齐）；`riscv_vector.h` 按 LMUL 分组的 intrinsic 命名 |
| D04 | LMUL/NR 联合预算 | V 1.0 §2、§3.4 与 `SPEC.md` 固定常量中的通用预算式；由寄存器数与分组规则直接推出 |
| D05 | 操作数与临时变量压力 | V 1.0 §4（源/目的操作数格式）、§5（掩码寄存器）；`riscv_vector.h` 中多源乘加 intrinsic 的公开签名 |
| D06 | 数据布局与连续访存 | V 1.0 §7（unit-stride / strided / indexed / segment 指令与字段数上限）；`riscv_vector.h` 中 vle/vlse/vluxei/vlseg 类 intrinsic |
| D07 | widening conversion 限制 | V 1.0 §11.1 / §11.2（目的 LMUL 加倍、最大档非法编码）；`riscv_vector.h` 中 vfw/vfn 类 intrinsic 公开签名 |
| D08 | spill 产生条件 | V 1.0 §2、§4 与编译器寄存器分配、栈 spill 的通用公开表述 |
| D09 | issue / throughput / bandwidth-bound 区别 | V 1.0 §4/§7 与通用微架构中前端发射、功能单元吞吐、访存带宽的公开表述；`02-experiment-plan.md` §5 指标口径 |
| D10 | 指令数与实际执行时间的关系 | V 1.0 §4/§7 与通用微架构中指令数、延迟、吞吐、访存关系的公开表述；`02-experiment-plan.md` §6 真机噪声控制协议 |
| D11 | 配置指令与子组整理开销 | V 1.0 §3.3 / §3.4（vsetvli 配置、vl 与 SEW/LMUL 设置）；`riscv_vector.h` 中 vset / vget 类 intrinsic 公开文档 |

任务要求的 10 项均有对应条目；D11 为 D03/D05 的补充，便于读反汇编时数真实指令条数。

## 3. K-plain / K-cond 逐条来源（开发集公开描述 / 独立硬件文档）

| id | 主题 | 可追溯来源 |
|---|---|---|
| k01 | 加宽合并累加器、减少杂活指令 | 开发集 T02（Winograd）公开任务描述中的多累加器结构；V 1.0 §4 |
| k02 | 组宽与组数的联合预算 | `SPEC.md` 固定常量中的通用预算式；V 1.0 §2；开发集 T01（InnerProduct）预算类公开描述 |
| k03 | 交错打包与连续访存 | 开发集 T01/T02 公开任务描述中的权重与累加器结构；V 1.0 §7 |
| k04 | 瓶颈类型判断 | V 1.0 §4/§7 与通用微架构公开表述；`02-experiment-plan.md` §5 |
| k05 | 低 live-set 归适合宽向量 | 开发集 T03（Pooling）低 live-set 归约类公开描述；V 1.0 §2/§4 |
| k06 | lane-wise 改跨通道宽向量 | 开发集 T04（InstanceNorm）lane-wise 处理类公开描述；V 1.0 §4 |
| k07 | 转换链锁档位 | V 1.0 §11 与 `riscv_vector.h` 中 vfw/vfn 类 intrinsic 公开签名 |
| k08 | spill 与 live-set | V 1.0 §2 与编译器寄存器分配通用表述；开发集公开源码结构的静态特征 |
| k09 | 超越函数高 live-set | 编译器 live-set 与寄存器压力的通用公开表述；`02-experiment-plan.md` §2 相应不适用条件 |
| k10 | 已达段式上限 / 最宽组 | V 1.0 §7、§4 的编码上限与最大档；`02-experiment-plan.md` §2 相应不适用条件 |
| k11 | gather/strided 与带宽受限 | V 1.0 §7；`02-experiment-plan.md` §2 相应不适用条件 |
| k12 | 回退与验证 | `02-experiment-plan.md` §3、§6 与 `SPEC.md` 统一格式；通用工程验证表述 |
| k13 | 调度壳 | 开发集 T01–T04 公开任务描述中的 scope 白名单与源码结构；`02-experiment-plan.md` §2 相应不适用条件 |

共 13 条，覆盖预算（k01/k02）、布局（k03）、瓶颈类型（k04）、转换链（k07）、spill（k08/k09）、回退与验证（k12），以及低 live-set 归约、lane-wise、编码上限、带宽受限、调度壳等边界情形。

## 4. 明确的去泄漏边界

**知识不得包含测试集 T05–T15 的最优配置、开关名及其默认值、实测加速数字（含加速比区间与百分比提升）、具体交错方案字符串，以及内部汇总文档 §9.8/§10.2 表格中的任何内容；也不得包含 oracle 内容。** 知识只描述通用机制、适用条件、不适用条件、需检查的约束与需执行的验证操作，不描述「某个算子该用哪个预算点」，不写具体档位与组数的组合、不写具体交错布局的下标写法、不写任何性能结果。

预算式 `L*NR+R_op<=32` 属于 `SPEC.md` 固定常量与 V 1.0 规范推出的通用硬件约束，不是某个任务的配置点，因此允许出现在适用条件中；其具体取值组合不允许出现。

## 5. 自己做的去泄漏检查

1. 逐条通读三个 JSONL 的 `text` 与 `source`：确认无编译开关名及默认值、无具体档位/组数组合、无加速比与百分比提升数字、无交错布局下标写法、无内部汇总文档表格内容、无 oracle 内容；`K-doc` 内不出现任何算子名与优化结论。
2. 逐条核对 `task_leakage_check` 字段与第 2、3 节的来源表：每条经验都能在开发集公开描述或 V 1.0 规范/`csrr vlenb`、`/proc/cpuinfo` 实测记录、`riscv_vector.h` 公开文档中找到依据；未引用任何测试集任务的实现、配置或结果。
3. 核对 `K-plain.jsonl` 与 `K-cond.jsonl` 的 id 集合完全相同（k01–k13），且每条 K-cond 的 `text` 以 K-plain 的 `text` 原文开头、仅在其后追加六段自然语言；两文件的 `source` 与 `task_leakage_check` 逐条相同。
4. 核对 `K-adapt.md` 不含任何新知识条目，只描述读上下文、逐条判适用、再写代码的流程；E4 的知识集合与 E3 一致。
5. 运行 `python3 knowledge/check_leakage.py` 做机器扫描：对 `knowledge/` 与 `../tasks/` 的文本逐行匹配红线模式（开关名、交错方案字符串、具体预算点组合、组数/步长/档位的具体取值、小数加速比与百分比提升、oracle 文件名、内部汇总文档名、A/B 结果文件名），命中即退出码 1。当前退出码 0。
