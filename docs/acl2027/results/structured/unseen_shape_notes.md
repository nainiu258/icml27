# Seen-family / Unseen-shape 评估端测量记录（T01 / E3-unseen-shape / 1）

`agent_generated=false` — **评估端测量，不计入 Agent 生成样本统计**。本次不生成、不运行任何新的
Agent 样本；不修改 `src/`、`tasks/`、`knowledge/`、`prompts/`、`scripts/`；未修改或覆盖任何已有
`results/raw/*/*/*/sample.json`、`bench_summary.json`、`bench_combined.log`；未把新形状或结果写入任何
Agent 可见输入目录；未做 git commit。输出仅落在新目录
`results/raw/T01/E3-unseen-shape/1/`（由 `run_bench_serial.sh` 写，仅含
`bench_combined.log` / `bench_r*.log` / `discards.jsonl` / `bench_summary.json`，
**无 sample.json、无 trajectory.jsonl**）与本报告。

目的：闭合 `tables/generalization.md` §「Seen-family / Unseen-shape」原记为「待实验数据」的缺口，
在已见族 T01（InnerProduct）上用 `tasks/T01/bench.md` 未出现的新输入形状做严格串行 A/B 测量，
与该样本在原有 3 个形状上的既有结果（`results/raw/T01/E3/3/bench_summary.json`）作描述性对比。

## 结论：甲（有效）

在 3 个 bench.md 未出现的新形状上，20 个尝试轮全部判为干净轮（0 丢弃、无 fatal），
speedup 中位数 1.1933，95% bootstrap CI 下界 1.1884 > 1，
分形状中位数 1.2069 / 1.1815 / 1.1902 均 > 1：描述性看，**加速在这 3 个未见形状上仍然出现**。

这是单一已见族、单一优化样本上的一次评估端测量，仅作描述性记录：**不作因果归因，不宣称泛化成立**，
也不把该数字作为「泛化性」的统计证据。

## 形状串与选择理由

```
ACL_SHAPES='1536 384;768 192;384 96'
```

与 `docs/acl2027/tasks/T01/bench.md` 的固定形状 `1024 256`、`512 100`、`256 128` 全部不同。

- **packn 对齐**：runner `ncnn::Option::use_packing_layout=true`，权重 `nin*nout` 个 float；
  nin 取 1536/768/384、nout 取 384/192/96，均为 4 与 16 的整数倍，可覆盖 packn=4
  （及更宽 packn）的 packed 路径，无需越界或尾部补齐分支。
- **内存合理**：权重 `nin*nout*4` 分别为 2.250 / 0.562 / 0.141 MiB，均 ≤ 8 MiB。
- **工作量跨度**：MAC 数 589824 / 147456 / 36864，一个高于原最大形状（262144）、
  两个落在原区间内并接近原最小形状（32768），避免只测同量级点；
  几何递减（逐次减半）便于观察尺寸变化下的表现，且不含任何 bench.md 中出现的尺寸。
- **耗时可控**：实测 base 每 forward 中位数 757.599 / 191.133 / 47.534 µs，
  最大形状 100 iters 约 76 ms，整次测量墙钟 25.2 s，不会造成超时或长时间占锁。

## checksum 自检原始输出

板上二进制复核（2026-12-15）：

```
$ ssh -o BatchMode=yes K230 'ls -l /home/user/k230test/acl_ippbench_base /home/user/k230test/acl_ippbench_e3_3; ... '
-rwxrwxr-x 1 user user 3153920 Dec 14 08:29 /home/user/k230test/acl_ippbench_base
-rwxrwxr-x 1 user user 3158016 Dec 14 12:25 /home/user/k230test/acl_ippbench_e3_3
base_executable=ok
opt_executable=ok
```

`acl_ippbench_base` 为 baseline runner；`acl_ippbench_e3_3` 对应 `results/raw/T01/E3/3`
（代码级正确性已通过，原 3 形状加速中位数 1.1762×）。两者与本地
`/tmp/k230bench/acl_ippbench_base`、`/tmp/k230bench/acl_ippbench_e3_3` 尺寸一致。

单形状快速自检（`taskset -c 0`，`--iters 1 --warmup 1 --seed 20270101`，
对全部 3 个候选新形状各跑一次 base/opt，原始输出见
`/tmp/k230bench/unseen_shape/selfcheck.log`）：

```
$ ssh -o BatchMode=yes K230 'cd /home/user/k230test && for S in "1536 384" "768 192" "384 96"; do echo "=== shape=$S ==="; for K in base opt; do if [ "$K" = base ]; then B=./acl_ippbench_base; else B=./acl_ippbench_e3_3; fi; echo "--- $K ---"; taskset -c 0 "$B" --shape "$S" --iters 1 --warmup 1 --seed 20270101 --variant "$K"; echo "rc=$?"; done; done'
=== shape=1536 384 ===
--- base ---
variant=base shape=1536 384 seed=20270101 checksum=283.795268 time_us=1107.547
rc=0
--- opt ---
variant=opt shape=1536 384 seed=20270101 checksum=283.795268 time_us=635.419
rc=0
=== shape=768 192 ===
--- base ---
variant=base shape=768 192 seed=20270101 checksum=227.574443 time_us=294.655
rc=0
--- opt ---
variant=opt shape=768 192 seed=20270101 checksum=227.574443 time_us=263.953
rc=0
=== shape=384 96 ===
--- base ---
variant=base shape=384 96 seed=20270101 checksum=166.262320 time_us=54.369
rc=0
--- opt ---
variant=opt shape=384 96 seed=20270101 checksum=166.262320 time_us=39.184
rc=0
```

3 个形状 base/opt checksum **逐位相同**，rc 全为 0，runner 可跑通，故继续完整协议。
正式测量的 `bench_combined.log` 中 360 条 `@@SAMPLE` 的 checksum 同样逐形状唯一
（1536_384→283.795268、768_192→227.574443、384_96→166.262320），
即 base 与 opt 在全过程中输出一致，未出现静默正确性偏差。

## 完整命令

```
cd /data/workspace/chenpengfei/ncnn/docs/acl2027 && \
env \
  ACL_BOARD_DIR=/home/user/k230test \
  ACL_BENCH_LOCK=/home/user/k230test/.bench.lock \
  ACL_PIN=/nonexistent \
  ACL_BASE_BIN=/home/user/k230test/acl_ippbench_base \
  ACL_OPT_BIN=/home/user/k230test/acl_ippbench_e3_3 \
  ACL_SHAPES='1536 384;768 192;384 96' \
  ACL_ITERS=100 ACL_WARMUP=5 ACL_ROUNDS=5 ACL_ATTEMPT_ROUNDS=20 \
  ACL_PAIRS=3 ACL_SEED=20270101 \
  bash scripts/run_bench_serial.sh T01 E3-unseen-shape 1
```

说明：`ACL_BOARD_DIR` / `ACL_BENCH_LOCK` 用绝对路径（避开 `expand_home` 的 `~` 展开问题），
`ACL_PIN=/nonexistent` 触发脚本退到 `taskset -c 0`。日志头部确认：

```
@@HEADER task=T01 group=E3-unseen-shape repeat=1
@@HEADER board_dir=/home/user/k230test lock=/home/user/k230test/.bench.lock pin=/nonexistent iters=100 warmup=5
@@HEADER rounds=5 attempts=20 pairs=3 shapes=1536 384;768 192;384 96 seed=20270101 affinity=CPU0 protocol=alternating
@@HEADER base_bin=/home/user/k230test/acl_ippbench_base opt_bin=/home/user/k230test/acl_ippbench_e3_3 fluct_threshold=0.10
@@LOCK kind=flock path=/home/user/k230test/.bench.lock acquired=ok
@@PIN kind=taskset cmd=taskset -c 0
```

控制台原始输出（`/tmp/k230bench/unseen_shape/run_console.log`）：

```
INFO: 开始串行测量 T01/E3-unseen-shape/1（20 次尝试轮，取 ≥5 个干净轮）
OK: T01/E3-unseen-shape/1 尝试轮=20 干净轮=20 丢弃=0 speedup中位数=1.1933293693328806 IQR=0.02136223260282777 CI95=[1.1883636929364156, 1.2013259036096693]
```

墙钟 25.2 s，退出码 0。全程由单一 ssh 会话持有板上 `flock`，未绕过锁、未 kill 任何进程、未删锁文件。

## bench_summary 关键数值

来源 `results/raw/T01/E3-unseen-shape/1/bench_summary.json`：

| 项 | 值 |
|---|---|
| attempt_rounds / required_clean_rounds | 20 / 5 |
| clean_rounds | 1–20，共 20 |
| discarded_rounds / fatal | `[]` / `[]` |
| shapes | `1536_384`, `384_96`, `768_192` |
| speedup.n | 60（20 干净轮 × 3 形状） |
| speedup.median | 1.1933293693328806 |
| q1 / q3 / iqr | 1.184908060616605 / 1.2062702932194327 / 0.02136223260282777 |
| p10 / p90 | 1.175456322426262 / 1.2112475923138952 |
| min / max | 1.1560647146643919 / 1.2216704863763688 |
| ci95_bootstrap | [1.1883636929364156, 1.2013259036096693] |
| baseline_cv | 0.9234439857115254（%） |

分形状（每形状 n=20 轮）与实测耗时：

| shape | speedup 中位数 | min | max | base µs 中位数 | opt µs 中位数 |
|---|---|---|---|---|---|
| 1536_384 | 1.206886 | 1.198872 | 1.215543 | 757.599 | 627.216 |
| 768_192 | 1.181450 | 1.156065 | 1.203533 | 191.133 | 161.677 |
| 384_96 | 1.190240 | 1.180625 | 1.221670 | 47.534 | 39.822 |

## 与原 3 形状结果对比

原结果 `results/raw/T01/E3/3/bench_summary.json`（形状 `1024_256`、`256_128`、`512_100`）：

| 项 | 原 3 形状（E3/3） | 新 3 形状（E3-unseen-shape/1） |
|---|---|---|
| attempt_rounds / clean / discarded | 10 / 10 / 0 | 20 / 20 / 0 |
| shapes | 1024_256, 256_128, 512_100 | 1536_384, 768_192, 384_96 |
| speedup.n | 30 | 60 |
| median | 1.1762171852148378 | 1.1933293693328806 |
| q1 / q3 | 1.1530716192592496 / 1.2264481742376223 | 1.184908060616605 / 1.2062702932194327 |
| iqr | 0.0733765549783727 | 0.02136223260282777 |
| min / max | 1.122223339029048 / 1.2503424390569842 | 1.1560647146643919 / 1.2216704863763688 |
| ci95_bootstrap | [1.1614835827222405, 1.208852757080182] | [1.1883636929364156, 1.2013259036096693] |
| baseline_cv | 0.8949932938574525（%） | 0.9234439857115254（%） |
| 分形状中位数 | 1.234268 / 1.175501 / 1.146711 | 1.206886 / 1.181450 / 1.190240 |

描述性观察：

- 两组中位数均 > 1，量级相近（1.1762 与 1.1933），两组 95% bootstrap CI 相互重叠；
  两组 `baseline_cv` 也相近（约 0.89% / 0.92%），噪声水平未明显变化。
- 新形状的 IQR 更窄（0.0214 对 0.0734），但两次测量的尝试轮数不同
  （10 对 20）、形状集合不同、每轮样本量不同，**不做差异显著性判断，不作因果归因**。
- 3 个新形状上 base/opt checksum 全部一致，加速并非来自输出错误。

## 污染 / 失败 / 超时如实记录

- 污染：0 轮。`discards.jsonl` 为空文件，`discarded_rounds=[]`；
  同轮 baseline 波动阈值 0.10 未触发，20 轮全部计入干净轮（超过要求的 ≥5 轮）。
- 失败：0。`fatal=[]`；`bench_combined.log` 共 360 条 `@@SAMPLE`（20×3×3×2），
  无 `time_us=NA`、无非零 `rc`（逐条 grep 校验为空）。
- 超时：无。单次测量墙钟 25.2 s、退出码 0；运行前板上锁空闲
  （`flock -n ... -c "echo LOCK_FREE"` 返回 `LOCK_FREE`），因此没有等待其它任务、
  也没有阻塞或干扰别人的测量。
- 未做重测、未丢弃任何原始记录；`bench_combined.log`、`bench_r1..r20.log`、
  `discards.jsonl`（空）、`bench_summary.json` 全部保留。
- 未运行 `evaluate.py` / `make_tables.py`（由 team-lead 统一刷新）。
