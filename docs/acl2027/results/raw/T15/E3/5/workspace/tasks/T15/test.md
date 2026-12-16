# 正确性验证

## 测试二进制
- `test_cast`
- `test_packing`
- `test_quantize`
- `test_layernorm`
- `test_rmsnorm`
- `test_softmax`

## 判定口径
- 在 K230 上以 `sched_setaffinity` 绑定 CPU0，串行运行上述二进制，退出码必须为 0。
- checksum 容差：与固定随机种子下 git 基线 71f73185 原始实现的输出逐项比较；浮点结果相对误差不超过 1e-4 且绝对误差不超过 1e-5 视为一致，整型与位型输出必须完全一致。
- 任一二进制失败或 checksum 超出容差，判为正确性失败，须回退到原始实现。
- 全量回归由统一 runner 覆盖全部测试二进制，本任务以上述列表为必测集；编译失败、超时与越权一律计入失败分母。
