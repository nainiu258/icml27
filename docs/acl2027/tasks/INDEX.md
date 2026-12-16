# 统一任务集索引

| Task ID | 算子族 | Category | src 文件数 | test 名 | 形状数 |
|---|---|---|---|---|---|
| T01 | InnerProduct | 直接适用 | 3 | `test_innerproduct` | 3 |
| T02 | Winograd | 直接适用 | 3 | `test_convolution`, `test_convolution_1`, `test_convolution_2`, `test_convolution_3a` | 4 |
| T03 | Pooling | 直接适用 | 3 | `test_pooling` | 4 |
| T04 | InstanceNorm | 直接适用 | 3 | `test_instancenorm` | 4 |
| T05 | Convolution (packed) | 需上下文适配 | 6 | `test_convolution`, `test_convolution_1`, `test_convolution_2` | 5 |
| T06 | Conv1D | 需上下文适配 | 3 | `test_convolution1d` | 5 |
| T07 | Deconvolution | 需上下文适配 | 5 | `test_deconvolution` | 4 |
| T08 | BinaryOp (bf16) | 需上下文适配 | 6 | `test_binaryop`, `test_binaryop_1`, `test_binaryop_2`, `test_binaryop_3` | 6 |
| T09 | Interp | 需上下文适配 | 6 | `test_interp`, `test_interp_1` | 6 |
| T10 | Layout (flatten/reshape/concat/cast) | 需上下文适配 | 6 | `test_concat`, `test_flatten`, `test_reshape`, `test_cast` | 6 |
| T11 | Elementwise (SELU/ReLU/…) | 混合 | 6 | `test_selu`, `test_relu`, `test_gelu`, `test_erf` | 4 |
| T12 | Depthwise | 不适用 | 6 | `test_convolutiondepthwise`, `test_convolutiondepthwise_1` | 6 |
| T13 | GEMM 主循环 | 不适用 | 5 | `test_gemm`, `test_gemm_0a`, `test_gemm_1a`, `test_gemm_2a` | 5 |
| T14 | Crop | 不适用 | 2 | `test_crop`, `test_crop_1`, `test_crop_2` | 3 |
| T15 | Cast / Packing / Quantize / Layernorm / RMSNorm / Softmax | 已最优 | 6 | `test_cast`, `test_packing`, `test_quantize`, `test_layernorm`, `test_rmsnorm`, `test_softmax` | 6 |

共 15 个任务；每个任务目录含 `src/`、`goal.md`、`scope.md`、`test.md`、`bench.md`、`meta.json`。
