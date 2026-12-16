# 可复现运行脚本与评价工具（agent-scripts）

契约：`../SPEC.md`；指标、噪声控制、失败分类、脚本骨架：`../02-experiment-plan.md` §5–§8。
所有输出路径限定在 `../results/`、`../tables/`、`../figures/` 下（本目录只放脚本，不写实验数据）。

## 1. 脚本清单

| 脚本 | 用途 | 主要输出 |
|---|---|---|
| `build_task.sh <TASK_ID>` | 固定 GCC 15.1.0 / `-march=rv64gcv -mabi=lp64d -static` 编译白名单源码 | `results/raw/<T>/compile.log`、`obj/`、`build_tree/` |
| `run_bench_serial.sh <T> <G> <R>` | 真机串行 A/B：ssh K230 + `~/k230test/.bench.lock` 锁、绑 CPU0、交替、≥5 干净轮、污染丢弃 | `results/raw/<T>/<G>/<R>/bench_r<N>.log`、`bench_combined.log`、`discards.jsonl`、`bench_summary.json` |
| `run_agent.sh <T> <G> <R>` | 实验入口：固定控制变量、填充 prompt、启动被评估 Agent、逐 agent 落盘轨迹 | `results/raw/<T>/<G>/<R>/{prompt.md,run_config.json,agent.native.jsonl,launch_status.json,trajectory.jsonl,sample.json}` |
| `evaluate.py` | §5 四类指标，明确分母与失败处理 | `results/structured/metrics.json`、`metrics_summary.md` |
| `classify_failures.py` | §7 九类失败多标签标注 + 四类归因 | `results/structured/failures.json` |
| `make_tables.py` | 生成四张表 + 论文图表数据 | `tables/{main,ablation,generalization,failures}.md`、`figures/*.csv`、`figures/plot_paper.py` |

辅助脚本（可独立执行，被主脚本调用）：

| 脚本 | 用途 |
|---|---|
| `render_prompt.py` | 填充 `prompts/<G>.md` 的 6 个占位符（`{TASK_ID}/{GOAL}/{SCOPE}/{TEST}/{BENCH}/{KNOWLEDGE}`），知识映射见 `../prompts/README.md` §1 |
| `launch_agent.py` | 调用 CodeBuddy CLI（v22 node），`--output-format stream-json` 逐行落盘原生事件；用 `usage_update/result.usage` 做 `--max-tokens` 硬拦截（CLI 无此参数） |
| `normalize_trajectory.py` | 双 schema 归一化：`subagents/*.jsonl` 与 `stream-json` → 逐轮 `trajectory.jsonl` + `sample.json` |
| `summarize_bench.py` | 解析锁定会话日志，切分逐轮原始日志、污染丢弃、中位数/IQR/CV/95% bootstrap CI |

去泄漏扫描由 `agent-knowledge` 交付在 `../knowledge/check_leakage.py`（本目录不重复实现）：
`python3 ../knowledge/check_leakage.py`。

## 2. 依赖

- bash 4+、GNU coreutils（`flock`、`timeout`、`awk`、`tar`）、`git`（`git archive 71f73185`）、python3 标准库；
- 固定交叉编译器 `/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++`（GCC 15.1.0）；
- 参考构建生成头 `<repo>/build-k230/src/*.h`（`platform.h`、`ncnn_export.h`、`layer_type_enum.h` 等，来自 `CMakeCache.txt` 同款配置）；
- `ssh K230` 可达，板上 `~/k230test/` 有 `./pin1`（或 `taskset`）、`bench_base`/`bench_opt` runner 与 `flock`；
- 被评估框架：CodeBuddy Code CLI，必须用 v22 node 显式调用（系统默认 node v12 会 SyntaxError）：
  `/home/chenpengfei/.nvm/versions/node/v22.23.5/bin/node /home/chenpengfei/.nvm/versions/node/v22.23.5/lib/node_modules/@tencent-ai/codebuddy-code/bin/codebuddy`；
- 论文绘图可选：`matplotlib`（仅 `figures/plot_paper.py` 需要）。

## 3. 典型运行顺序

```bash
cd docs/acl2027/scripts
python3 ../knowledge/check_leakage.py                    # 去泄漏扫描（FAIL 即停）
./build_task.sh T01                                     # 评估端基线编译
./run_agent.sh T01 E3 1                                # 每任务 × 每组 ≥3 次独立重复
./run_bench_serial.sh T01 E3 1                         # 生成结束后离线串行测速
python3 evaluate.py --repeats 3                        # 结构化指标
python3 classify_failures.py                           # 失败分类
python3 make_tables.py                                 # 表格与图表数据
python3 figures/plot_paper.py                          # 可选：生成 PNG
```

统一任务集目录格式（与 `agent-tasks` 对齐）：
- `tasks/<ID>/scope.md` 的 `## 允许修改的文件` 小节，每行 `- src/layer/riscv/xxx.h`（相对 ncnn 仓库根）；
- `tasks/<ID>/src/` 镜像仓库根（如 `tasks/T01/src/src/layer/riscv/...`）；
- `tasks/<ID>/bench.md` 的 `## 参数（机器可读）` fenced 块：`ITERS=`、`WARMUP=`、`ROUNDS=`、`SHAPES=`（分号分隔）、`AFFINITY=CPU0`、`PROTOCOL=alternating`、`LOCK=~/k230test/.bench.lock`。

`build_task.sh` 的构建树只用 `git archive 71f73185 src` 的基线整树 + `build-k230/src` 生成头，
再仅用 `tasks/<ID>/src/`（或 `ACL_SRC_OVERLAY`）覆盖白名单文件；**绝不**从当前工作区 `src/` 取未列入白名单的头文件，避免已优化头文件进入编译造成答案泄漏。
白名单 `.h` 按其被 `.cpp` 包含时的上下文（ncnn 命名空间 + 公共头）生成 TU 做语法检查；
`_zfh/_zvfbfmin/_fp16s/_bf16s` 文件按 `build-k230`（`NCNN_ZFH=ON`）同款固定附加
`-march=rv64gcv_zfh_zvfh -D__fp16=_Float16`（`ACL_EXT_MARCH`），其余文件严格用 `ACL_CXXFLAGS`。

## 4. 环境变量

通用（均有固定默认值，所有组/任务/重复必须一致）：

| 变量 | 默认 |
|---|---|
| `ACL_GXX` / `ACL_CXXFLAGS` / `ACL_STD` / `ACL_EXT_MARCH` | 固定工具链与 `-march=rv64gcv -mabi=lp64d -static` / `c++11` / `rv64gcv_zfh_zvfh` |
| `ACL_BASE_COMMIT` / `ACL_BUILD_REF` | `71f73185` / `<repo>/build-k230/src` |
| `ACL_SRC_OVERLAY` | `tasks/<ID>/src`（Agent 运行时指向隔离工作区） |
| `ACL_SSH` / `ACL_BOARD_DIR` / `ACL_BENCH_LOCK` / `ACL_PIN` | `K230` / `~/k230test` / `~/k230test/.bench.lock` / `./pin1` |
| `ACL_ITERS` / `ACL_WARMUP` / `ACL_ROUNDS` / `ACL_PAIRS` / `ACL_SHAPES` / `ACL_SEED` | 从 bench.md 读取，缺省 `100/3/5/3/default/20270101`；`ROUNDS` 强制 ≥5 |
| `ACL_ATTEMPT_ROUNDS` / `ACL_BASE_FLUCTUATION` | `ROUNDS*2`（含污染重测轮） / `0.10` |
| `ACL_BASE_BIN` / `ACL_OPT_BIN` | 板上 `~/k230test/<T>/<G>/<R>/bench_base|bench_opt` |
| `ACL_AGENT_CMD` / `ACL_MODEL_ID` / `ACL_AGENT_FRAMEWORK` | v22 node + codebuddy / `hy4-ioa` / `codebuddy-code` |
| `ACL_MAX_TOKENS` / `ACL_MAX_ITERATIONS` / `ACL_MAX_COMPILE` / `ACL_MAX_TEST` / `ACL_MAX_BENCH` | `2000000` / `40` / `40` / `40` / `0`（主实验关闭性能反馈） |
| `ACL_TOOLS` / `ACL_DENY_TOOLS` / `ACL_SETTING_SOURCES` / `ACL_PERMISSION_MODE` | `Bash,Read,Edit,Write,Glob,Grep` / 网络与子 agent 类工具黑名单 / 空串 / `bypassPermissions` |
| `ACL_SAMPLING_PARAMS` / `ACL_WALL_TIMEOUT` / `ACL_USER_PROMPT` | `{"temperature":0,"top_p":1,"seed":20270101}` / `7200` / 固定用户消息 |

评估端：`evaluate.py --repeats/--tasks/--groups/--observed-only`（`--observed-only` 仅诊断，不用于论文数字）、
`classify_failures.py --metrics/--out`、`make_tables.py --metrics/--failures/--oracle`，三者均有 `--acl-root` 与 `--help`。

## 5. 退出码约定

| 码 | 含义 |
|---|---|
| 0 | 成功 |
| 2 | 参数/用法错误（`--help` 也是 0） |
| 3 | 契约文件缺失（任务输入、prompt、知识文件、工具链、汇总器） |
| 4 | 编译失败（`build_task.sh`） |
| 5 | 真机测量失败（干净轮不足、污染过多、runner 缺失、无有效 `time_us`） |
| 6 | Agent 运行失败 / 预算超限 / 墙钟超时（轨迹仍完整落盘，计入评估分母） |
| 7 | 框架不支持逐 agent 落盘（能力预检失败、无 stream-json 事件、schema 不匹配、缺逐轮字段）→ 明确报错，禁止降级 |
| 8 | 评估/IO 错误（缺少 metrics.json / oracle.json 等） |

## 6. 轨迹与评价口径

- `agent.native.jsonl`：CodeBuddy CLI `--output-format stream-json` 事件（`init`、`usage_update`、
  `assistant.message.content` 的 `thinking`/`text`/`tool_use`、`user` 的 `tool_result`、`result`）；
  也可直接喂 `subagents/*.jsonl` schema（`reasoning.rawContent`、`function_call`、
  `providerData.rawUsage/model`、`turn-metrics`）给 `normalize_trajectory.py`。
- `trajectory.jsonl` 每轮一条，字段：`turn, reasoning, tool_calls, tool_results, diff,
  compile_log, test_log, bench_log, raw_usage, model, turn_metrics, reasoning_missing, timestamp`。
  stream-json 未发出 `thinking` 事件时 `reasoning` 如实留空并置 `reasoning_missing=true`，不虚构。
- `sample.json` 记录实际 `model`、`usage`、`num_turns`、`permission_denials`、`prompt_sha256`、
  控制变量（`control_variables` = `run_config.json`）、状态/越权/预算/token/工具计数。
- `evaluate.py`：`N = 任务数 × 组数 × 重复次数`；编译失败/超时/越权计入分母不剔除；
  只有通过正确性验证的代码才纳入有效性能优化统计，失败比例单独报告；正确但缺少测速结果
  记为 `measurement_missing` 且不静默剔除。`oracle.json` 仅评估端读，不进入任何 Agent 输入。
- `classify_failures.py` 九类键名与 `results/structured/historical_failure_taxonomy.json` 对齐，
  归因四分：模型决策错误 / 编译器限制 / 硬件瓶颈 / 实验噪声；证据不足标「未归因」，不默认归咎 LLM。
- `run_bench_serial.sh` 板上 runner 契约：
  `<pin> <bin> --shape <S> --iters <I> --warmup <W> --seed <D> --variant base|opt`，
  stdout 必须含 `time_us=<微秒>`（可选 `checksum=`）；同轮 baseline 波动 >10% 判为污染，
  丢弃该轮并用额外轮次重测，`discards.jsonl` 记录原因。

## 7. 已知限制

- 本目录只交付脚本，不运行真机实验、不实现优化、不引用 `docs/operator-progress.md` 或加速数字作为常量；
  板上 runner / `./pin1` 需由 team-lead 按上述 CLI 契约准备。
- CLI 无 `--max-tokens`：由 `launch_agent.py` 用 `usage_update`/`result.usage` 累计（取累计快照最大值，
  避免阶段事件重复累加）做硬拦截；`--max-compile`/`--max-test` 目前只落盘预算，实际硬拦截依赖工具白名单。
- `--setting-sources ''` 排除 user/project 设置，`--tools`/`--disallowedTools` 为框架级白名单硬隔离；
  网络/越权仍以 `permission_denials` 与轨迹参数关键词做证据级检查，不是内核级隔离。
- stream-json 的 `reasoning` 来自 `thinking` 内容块；若该模型/配置不发 thinking 事件，则如实记缺失。
- 污染判定以同轮多对交替 baseline 样本的 `(max-min)/median` 为准；bootstrap 95% CI 采用固定种子
  2000 次重采样，置信区间宽度需如实报告（真机串行吞吐受限）。
- `classify_failures.py` 的标签/归因是证据关键词驱动的保守标注，需人工复核关键案例；
  不虚构模型行为，不把所有失败归因于 LLM。
