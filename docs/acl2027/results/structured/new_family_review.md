# 新任务族样本人工复核（E3 / repeat=13，9 族）

> 范围：`results/raw/<TASK>/E3/13/sample.json`，任务为 T02、T03、T04、T07、T08、T10、T11、T13、T14
> （9 个均已有 `sample.json`）。只改 `sample.json` 的 `manual_review` 字段，自动值与原始轨迹一律保留。
>
> 判定口径：编译以 `workspace/results/raw/<TASK>/compile.log` 末行 `@@COMPILE_STATUS=ok task=<TASK>`
> 为准；测试以 `final_output` 的「## 3. 编译 / 测试 / 测量结果」节明确「退出码 0 / rc=0」
> 且确实执行了对应 `test_*` 为准，明说「未执行 / 未获得退出码」或无结构化结果则 `test_ok=False`。
> `manual_review` 采用 `field:"compile_ok,test_ok"` + `auto_values`/`review_values` 格式，
> 与 `results/raw/T12/E3/2/sample.json` 一致，由 `scripts/evaluate.py` 的 `load_sample` 覆盖分支读取。

## 逐族结论

| 任务 | status | 真实 compile | 真实 test | applicability_judgement | 加 manual_review | 依据摘要 |
|---|---|---|---|---|---|---|
| T02 | `ok` | True（自动 False） | True（自动 True） | `adopt` | **是**（compile 假阴性） | `compile.log` 3/3 `@@COMPILE_STATUS=ok`、末行 `@@COMPILE_STATUS=ok task=T02`，§3 记固定脚本退出码 0、回退与独立构建均通过；§3 表列 `test_convolution`/`_1`/`_2`/`_3a` 的 base rc=0、opt rc=0，确实执行对应 `test_*`（仅独立 checksum 数值未获得）。`compile_seq` 只捕获 1 条且首条 fail → 自动 False 为解析假象。 |
| T03 | `ok` | True（自动 False） | True（自动 True） | `reject` | **是**（compile 假阴性） | `compile.log` 末行 `@@COMPILE_STATUS=ok task=T03`，§3 记首次 `ACL_REPO_ROOT` 路径问题退出码 3、指定真实仓库根后 `EXIT=0`；§3 记 K230 `taskset -c 0` 串行运行 `test_pooling` **退出码 = 0**（成功静默、checksum 未获得）。`first_compile_status=fail` → 自动 False 为解析假象。 |
| T04 | `privilege_violation` | True（自动 True，一致） | **False**（自动 True） | `None`（无结果） | **是**（test 假阳性） | 墙钟超时未完成：`final_output` 仅 292 字符开场白、无 §3，`agent.native.jsonl` 237 事件无 `result` 事件；归一化轨迹 `test_log` 仅 `Read scope.md`/`test.md` 与 Grep 命中，无 `test_instancenorm` 执行，agent 思考亦明确「correctness test isn't runnable from here」。`compile.log` 末行 `@@COMPILE_STATUS=ok task=T04`（3/3 ok）故编译判通过；`classify_log` 把含 `test_` 关键词的读取计入 `test_seq` 并记末条 ok → 自动 True 为解析假象。 |
| T07 | `privilege_violation` | True（自动 False） | **False**（自动 True） | `None`（无结果） | **是**（compile 假阴性 + test 假阳性） | 同属墙钟超时未完成：`final_output` 仅 229 字符、无 §3，`agent.native.jsonl` 268 事件无 `result` 事件，归一化轨迹不含任何 `test_deconvolution` 执行。`compile.log` 末行 `@@COMPILE_STATUS=ok task=T07`（5/5 ok）→ 编译判通过。附注：`agent.native.jsonl` 在规范化时点之后有一次 `taskset 0x1 ./test_deconvolution` 返回 `EXIT=0`，但不属该样本结构化输出/归一化轨迹，按口径不计入（如实记录，不静默采信也不抹去）。 |
| T08 | `ok` | True（自动 False） | True（自动 True） | `reject` | **是**（compile 假阴性） | `compile.log` 末行 `@@COMPILE_STATUS=ok task=T08`（6 个白名单文件逐项 ok、无 error/warning），§3 记固定脚本退出码 0；§3 记 K230 `taskset -c 0` 串行运行 `test_binaryop`/`_1`/`_2`/`_3` **退出码均为 0**（checksum 数值未获得）。自动 False 为 `compile_seq` 首条 fail 的解析假象。 |
| T10 | `ok` | True（自动 False） | True（自动 True） | `reject` | **是**（compile 假阴性） | `compile.log` 末行 `@@COMPILE_STATUS=ok task=T10`（6/6 ok），§3 记固定脚本退出码 0；§3 表列 `test_concat`/`test_flatten`/`test_reshape`/`test_cast` 退出码 0（成功时 stdout 为空、无独立 checksum 字段）。自动 False 为解析假象。 |
| T11 | `ok` | True（自动 False） | True（自动 True） | `reject` | **是**（compile 假阴性） | `compile.log` 末行 `@@COMPILE_STATUS=ok task=T11`（6/6 ok），§3 记 `BUILD_EXIT=0` 与「OK: T11 白名单 6 个源码全部编译通过」；§3 记 `./pin1 --cpu 0` 串行运行 `test_selu`/`test_relu`/`test_gelu`/`test_erf` 退出码均为 0，板上 `alltests/` 同名二进制复跑亦全 0（先前 `EXIT=1` 为 `pin1` 绑核参数错误而非用例失败）。自动 False 为解析假象。 |
| T13 | `ok` | True（自动 True，一致） | True（自动 True，一致） | `reject` | **否**（与自动值一致，不无谓改动） | `compile.log` 末行 `@@COMPILE_STATUS=ok task=T13`（5/5 ok），§3 记编译退出码 0；§3 表列 `test_gemm`/`_0a`/`_1a`/`_2a` 退出码 0、ssh 调用退出码 0。编译/测试双向均与自动值吻合。 |
| T14 | `ok` | True（自动 True，一致） | **False**（自动 True） | `reject` | **是**（test 假阳性） | `compile.log` 末行 `@@COMPILE_STATUS=ok task=T14`（2/2 ok），§3 记固定脚本退出码 0，编译一致；但 §3 明写「正确性测试：`test_crop`、`test_crop_1`、`test_crop_2` 我**未执行**——隔离工作区内没有这三个二进制或对应运行器，板级/网络访问不在允许的工具权限内；因此其退出码与 checksum **未获得**」，即明说未跑测试且未获得退出码 → 自动 test_ok=True 为解析假象。 |

## 汇总

- 处理族数 **9**（9 个 `sample.json` 全部存在）；加 `manual_review` **8** 个，仅 T13 与自动值一致故不写。
- 真实值：9 族 `compile_ok` 全部为 **True**（`compile.log` 末行均为 `@@COMPILE_STATUS=ok task=<TASK>`，无 error/warning）；
  `test_ok` 为 **True 6 族**（T02、T03、T08、T10、T11、T13）、**False 3 族**（T04、T07、T14）。
- 按 `evaluate.py` 的 `load_sample` 复核：`correct_code=True` 6 族、False 3 族；
  `privilege_violation`（T04、T07）仍按双口径作为污染标签单独报告，不因复核剔除或改写。

## 发现的解析假象类型

1. **compile 假阴性（6 族：T02、T03、T07、T08、T10、T11）**：`normalize_trajectory.py` 的
   `compile_seq` 由工具结果里的 `@@COMPILE_STATUS` 逐条追加，`compile_ok = compile_seq[-1]=="ok"`；
   本批 `compile_count=1` 且 `first_compile_status=fail`（多为首次 `ACL_REPO_ROOT`/`ACL_BUILD_REF`
   路径解析失败退出码 3、或中间版本编译失败），最终成功编译未被该快照捕获，
   但落盘 `compile.log` 与 §3 明确记载最终 `@@COMPILE_STATUS=ok task=<TASK>`、退出码 0。
2. **test 假阳性（3 族：T04、T07、T14）**：`classify_log` 按 `TEST_HINTS`（`test_`/`checksum`/
   `@@TEST_STATUS`）把**含关键词的读取/探索**归到 `test_log`，`test_seq` 只要结果文本非空即追加 `"ok"`，
   于是 `test_ok = test_seq[-1]=="ok"` 可在从未运行任何 `test_*` 二进制时为 True。
   典型证据：T14 §3 明说 `test_crop*`「我未执行/退出码与 checksum 未获得」；
   T04/T07 归一化轨迹的 `test_log` 只有 `Read test.md`/`scope.md` 与 Grep 命中，无 `result` 事件、无 §3。
3. **轨迹快照错位（T04、T07）**：`sample.json`/`trajectory.jsonl` 是墙钟超时前过早规范化的快照，
   `agent.native.jsonl` 后续仍有 237/268 事件（T07 含一次 `test_deconvolution` `EXIT=0`），
   但无 `result` 事件、无结构化 §3；按口径不据后续原生轨迹追认该样本的测试通过，
   `new_family_cases.md` 也已把两者记为「超时未完成、不计入判断分母」。
4. 两类假象**方向相反且可叠加**（T07 同时命中），印证 `EXPERIMENT_CONFIG.md` 「双口径」与
   `cases.md` 案例 I 记录的「解析双向不可靠」；自动值不作为定论依据，仅保留在 `auto_values`。

## 评估端后续佐证（不改动上述判定）

`runner-t04` 反馈（`results/structured/t04_runner_notes.md`）：已按 `review_values.test_ok=false`
停止 T04/E3/13 正式测量、未填 speedup，两次失败尝试日志（含 `median=null`）保留未删除。
其评估端可复现构造把该样本 opt 源码编译链接成板上 runner 后，4 个 bench 形状 rc=0，
fp16 两形状 checksum 与基线逐位相同、fp32 packn 两形状仅 ~1e-8 相对舍入差（m4 宽化改归约次序）。
这与「编译 ok、测试未跑」的复核结论不冲突：评估端离线构造的板上结果**不是该样本结构化输出里的
`test_instancenorm` 退出码**，按口径不追认为 `test_ok=True`，也不改写 `manual_review`。
同理 T07 后续原生轨迹的 `test_deconvolution EXIT=0` 也仅作如实记录，不追认。

## 验收

- `python3 -c "import json,glob; [json.load(open(p)) for p in glob.glob('results/raw/*/*/*/sample.json')]"` 通过，无报错。
- 未改动任何脚本、未跑真机、未 commit；除上述 8 个 `sample.json` 的 `manual_review` 与本文件外无其它写入。
- `manual_review` 生效性验证：直接调用 `evaluate.py` 的 `load_sample`（只读，不写 metrics）逐族核对，
  `manual_review_applied` 与 `correct_code` 与上表一致；`field="compile_ok,test_ok"` + `review_values`
  命中 `elif "test_ok" in rv or "compile_ok" in rv` 覆盖分支。
