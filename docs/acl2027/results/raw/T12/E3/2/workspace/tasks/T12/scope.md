# 修改范围

## 允许修改的文件
- src/layer/riscv/convolutiondepthwise_riscv.cpp
- src/layer/riscv/convolutiondepthwise_riscv.h
- src/layer/riscv/convolutiondepthwise_riscv_zfh.cpp
- src/layer/riscv/convolutiondepthwise_3x3_packn.h
- src/layer/riscv/convolutiondepthwise_5x5_packn.h
- src/layer/riscv/convolutiondepthwise_3x3_packn_fp16s.h

## 禁止触碰的文件
- 上述白名单以外的任何源码、头文件与构建配置。
- 其它任务目录、文档、脚本、测试程序与评估结果。
- 工具链、编译器选项与测试/测量脚本。

## 必须保留的约定
- 保留现有对外 API、层注册行为与算子参数语义。
- 必须保留 xtheadvector 相关保护与可回退开关：任何改动都应能在不改变默认构建方式的前提下回退到原始实现，具体实现方式由实现者自行决定。
- 保留原有数据类型分支与精度语义，不改变 checksum 容差口径。
- 白名单之外的文件一律以 git 基线 71f73185 的原始版本参与构建。
