#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# run_bench_serial.sh <TASK_ID> <GROUP> <REPEAT>
#
# 真机串行 A/B 测量（02-experiment-plan.md §6 噪声控制协议）：
#   1. ssh K230，一个 ssh 会话内用板上 ~/k230test/.bench.lock 的 flock（无 flock 时用 mkdir 原子锁）
#      持有整个测量序列，保证同一时刻仅一个测量进程；
#   2. 固定编译器/选项、固定输入形状与随机种子数据、统一预热次数；
#   3. 交替执行 baseline 与 optimized（base→opt→base→opt…），每轮内多对交替样本，≥5 个干净轮；
#   4. 板上绑 CPU0（./pin1 或 taskset -c 0，sched_setaffinity）；
#   5. 逐轮原始日志落 results/raw/<TASK_ID>/<GROUP>/<REPEAT>/bench_r<N>.log；
#   6. 同轮 baseline 波动 >10% 判为污染，丢弃该轮（额外轮次即"重测"），discards.jsonl 记录原因；
#   7. 汇总中位数/IQR/波动系数/95% bootstrap 置信区间到 bench_summary.json。
set -euo pipefail

usage() {
    cat <<'EOF'
用法: run_bench_serial.sh <TASK_ID> <GROUP> <REPEAT>
      run_bench_serial.sh --help

参数:
  TASK_ID   T01..T15
  GROUP     E0..E4（消融可用 E3-feedback-on / E3-feedback-off 等后缀形式）
  REPEAT    正整数，独立重复编号（主实验每组 ≥3 次）

板上 runner 契约（固定 CLI，对齐 bench.md 的机器可读参数块）:
  <pin> <bin> --shape <S> --iters <I> --warmup <W> --seed <D> --variant base|opt
  stdout 必须输出一行含 `time_us=<微秒>`，可选 `checksum=<值>`；缺失 time_us 记为测量失败。

输出（全部在 results/raw/<TASK_ID>/<GROUP>/<REPEAT>/ 下）:
  bench_combined.log      单一锁定会话的完整 stdout（最原始记录）
  bench_r<N>.log         逐轮原始日志（含被丢弃轮）
  discards.jsonl         丢弃轮的波动与原因
  bench_summary.json     干净轮统计：speedup 中位数/IQR/CV/95% CI、污染记录

环境变量（默认值跨组一致）:
  ACL_SSH              ssh 目标，默认 K230
  ACL_BOARD_DIR        板上工作目录，默认 ~/k230test
  ACL_BENCH_LOCK       板上锁路径，默认 ~/k230test/.bench.lock
  ACL_PIN              板上绑核命令，默认 ./pin1（不存在时退到 taskset -c 0）
  ACL_ITERS / ACL_WARMUP / ACL_ROUNDS / ACL_PAIRS / ACL_SHAPES / ACL_SEED
                       覆盖 bench.md「## 参数（机器可读）」的 KEY=VALUE；ROUNDS 强制 ≥5
  ACL_ATTEMPT_ROUNDS   总尝试轮数（含供污染重测的额外轮），默认 ROUNDS*2
  ACL_BASE_BIN / ACL_OPT_BIN  板上 baseline/optimized runner 路径
  ACL_BASE_FLUCTUATION 同轮 baseline 波动阈值，默认 0.10
  ACL_EXTRA_ARGS       传给 runner 的额外参数

退出码: 0 成功 / 2 参数错误 / 3 契约文件缺失 / 5 测量失败（含污染轮不足）
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RAW_ROOT="$ACL_ROOT/results/raw"
SUMMARIZER="$SCRIPT_DIR/summarize_bench.py"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then usage; exit 0; fi
if [[ $# -ne 3 ]]; then
    echo "ERROR: 需要 3 个参数 <TASK_ID> <GROUP> <REPEAT>（用 --help 查看用法）" >&2
    exit 2
fi
TASK_ID="$1"; GROUP="$2"; REPEAT="$3"
if [[ ! "$TASK_ID" =~ ^T(0[1-9]|1[0-5])$ ]]; then
    echo "ERROR: TASK_ID 必须是 T01..T15，收到 '$TASK_ID'" >&2; exit 2
fi
if [[ ! "$GROUP" =~ ^E[0-4](-[a-z0-9-]+)?$ ]]; then
    echo "ERROR: GROUP 必须是 E0..E4（可带小写后缀），收到 '$GROUP'" >&2; exit 2
fi
if [[ ! "$REPEAT" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: REPEAT 必须是正整数，收到 '$REPEAT'" >&2; exit 2
fi

BENCH_MD="$ACL_ROOT/tasks/$TASK_ID/bench.md"
[[ -f "$BENCH_MD" ]] || { echo "ERROR: 缺少 $BENCH_MD" >&2; exit 3; }
[[ -f "$SUMMARIZER" ]] || { echo "ERROR: 缺少汇总器 $SUMMARIZER" >&2; exit 3; }
command -v ssh >/dev/null 2>&1 || { echo "ERROR: 未找到 ssh" >&2; exit 3; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: 未找到 python3" >&2; exit 3; }

# ---- 读取 bench.md「## 参数（机器可读）」的 fenced KEY=VALUE 块 ----
PARAMS="$(python3 - "$BENCH_MD" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"##\s*参数（机器可读）.*?```(?:[a-zA-Z0-9_-]*)\n(.*?)```", text, re.S)
if m:
    for line in m.group(1).splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if re.fullmatch(r"[A-Z_]+", k.strip()):
                print(f"{k.strip()}={v.strip()}")
PY
)"
param() { printf '%s\n' "$PARAMS" | awk -F= -v k="$1" 'BEGIN{v=""} $1==k {sub(/^[^=]*=/,"",$0); v=$0} END{print v}'; }

SSH_TARGET="${ACL_SSH:-K230}"
BOARD_DIR="${ACL_BOARD_DIR:-~/k230test}"
LOCK_PATH="${ACL_BENCH_LOCK:-$(param LOCK)}"; LOCK_PATH="${LOCK_PATH:-~/k230test/.bench.lock}"
PIN_CMD="${ACL_PIN:-./pin1}"
ITERS="${ACL_ITERS:-$(param ITERS)}"; ITERS="${ITERS:-100}"
WARMUP="${ACL_WARMUP:-$(param WARMUP)}"; WARMUP="${WARMUP:-3}"
ROUNDS="${ACL_ROUNDS:-$(param ROUNDS)}"; ROUNDS="${ROUNDS:-5}"
PAIRS="${ACL_PAIRS:-3}"
SHAPES="${ACL_SHAPES:-$(param SHAPES)}"; SHAPES="${SHAPES:-default}"
SEED="${ACL_SEED:-20270101}"
EXTRA_ARGS="${ACL_EXTRA_ARGS:-}"
FLUCT="${ACL_BASE_FLUCTUATION:-0.10}"
[[ "$ROUNDS" =~ ^[0-9]+$ ]] || { echo "ERROR: ROUNDS 非整数: $ROUNDS" >&2; exit 2; }
if (( ROUNDS < 5 )); then echo "WARN: ROUNDS=$ROUNDS < 5，按 §6.3 强制为 5" >&2; ROUNDS=5; fi
ATTEMPTS="${ACL_ATTEMPT_ROUNDS:-$((ROUNDS * 2))}"
BASE_BIN="${ACL_BASE_BIN:-$BOARD_DIR/$TASK_ID/$GROUP/$REPEAT/bench_base}"
OPT_BIN="${ACL_OPT_BIN:-$BOARD_DIR/$TASK_ID/$GROUP/$REPEAT/bench_opt}"
AFFINITY="$(param AFFINITY)"; AFFINITY="${AFFINITY:-CPU0}"
PROTOCOL="$(param PROTOCOL)"; PROTOCOL="${PROTOCOL:-alternating}"
[[ "$PROTOCOL" == "alternating" ]] || echo "WARN: bench.md PROTOCOL=$PROTOCOL，本脚本固定为 alternating" >&2

OUT_DIR="$RAW_ROOT/$TASK_ID/$GROUP/$REPEAT"
mkdir -p "$OUT_DIR"
COMBINED="$OUT_DIR/bench_combined.log"

# ---- 通过 env 向远端传递固定配置（printf %q 保证单值不注入） ----
ENV_ARGS=()
add_env() { ENV_ARGS+=( "$(printf '%q' "$1=$2")" ); }
add_env ACL_TASK_ID "$TASK_ID"
add_env ACL_GROUP "$GROUP"
add_env ACL_REPEAT "$REPEAT"
add_env ACL_BOARD_DIR "$BOARD_DIR"
add_env ACL_LOCK_PATH "$LOCK_PATH"
add_env ACL_PIN_CMD "$PIN_CMD"
add_env ACL_BASE_BIN "$BASE_BIN"
add_env ACL_OPT_BIN "$OPT_BIN"
add_env ACL_ITERS "$ITERS"
add_env ACL_WARMUP "$WARMUP"
add_env ACL_ROUNDS "$ROUNDS"
add_env ACL_PAIRS "$PAIRS"
add_env ACL_SHAPES "$SHAPES"
add_env ACL_SEED "$SEED"
add_env ACL_EXTRA_ARGS "$EXTRA_ARGS"
add_env ACL_ATTEMPTS "$ATTEMPTS"
add_env ACL_FLUCT "$FLUCT"
add_env ACL_AFFINITY "$AFFINITY"
add_env ACL_PROTOCOL "$PROTOCOL"

echo "INFO: 开始串行测量 $TASK_ID/$GROUP/$REPEAT（$ATTEMPTS 次尝试轮，取 ≥$ROUNDS 个干净轮）"
# 单个 ssh 会话持有锁并执行全部交替轮次；远端 stdout 原样落盘
if ! ssh -o BatchMode=yes "$SSH_TARGET" "env ${ENV_ARGS[*]} bash -s" > "$COMBINED" 2>&1 <<'REMOTE'
set -uo pipefail

expand_home() { case "$1" in "~"/*) printf '%s/%s' "$HOME" "${1#~/}" ;; *) printf '%s' "$1" ;; esac; }
BD="$(expand_home "$ACL_BOARD_DIR")"
LOCK="$(expand_home "$ACL_LOCK_PATH")"
BASE_BIN="$(expand_home "$ACL_BASE_BIN")"
OPT_BIN="$(expand_home "$ACL_OPT_BIN")"

echo "@@HEADER task=$ACL_TASK_ID group=$ACL_GROUP repeat=$ACL_REPEAT"
echo "@@HEADER board_dir=$BD lock=$LOCK pin=$ACL_PIN_CMD iters=$ACL_ITERS warmup=$ACL_WARMUP"
echo "@@HEADER rounds=$ACL_ROUNDS attempts=$ACL_ATTEMPTS pairs=$ACL_PAIRS shapes=$ACL_SHAPES seed=$ACL_SEED affinity=$ACL_AFFINITY protocol=$ACL_PROTOCOL"
echo "@@HEADER base_bin=$BASE_BIN opt_bin=$OPT_BIN fluct_threshold=$ACL_FLUCT"

cd "$BD" || { echo "@@FATAL 板上目录不存在: $BD"; exit 5; }

# ---- 全局串行锁：整个交替序列只由一个进程持有 ----
if command -v flock >/dev/null 2>&1; then
    exec 9> "$LOCK"
    flock -x 9
    echo "@@LOCK kind=flock path=$LOCK acquired=ok"
else
    LOCKD="${LOCK}.d"
    WAITED=0
    until mkdir "$LOCKD" 2>/dev/null; do
        sleep 0.2
        WAITED=$((WAITED + 1))
        if (( WAITED > 3000 )); then echo "@@FATAL 等待锁超时: $LOCKD"; exit 5; fi
    done
    trap 'rmdir "$LOCKD" 2>/dev/null || true' EXIT
    echo "@@LOCK kind=mkdir path=$LOCKD acquired=ok"
fi

# ---- 绑 CPU0（sched_setaffinity）----
if [[ -x "$ACL_PIN_CMD" ]]; then
    PIN=("$ACL_PIN_CMD")
    echo "@@PIN kind=pin1 cmd=$ACL_PIN_CMD"
elif command -v taskset >/dev/null 2>&1; then
    PIN=(taskset -c 0)
    echo "@@PIN kind=taskset cmd=taskset -c 0"
else
    echo "@@FATAL 无 ./pin1 也无 taskset，无法绑 CPU0"; exit 5
fi

for B in "$BASE_BIN" "$OPT_BIN"; do
    [[ -x "$B" ]] || { echo "@@FATAL runner 不可执行: $B"; exit 5; }
done

IFS=';' read -r -a SHAPE_ARR <<< "$ACL_SHAPES"
# shellcheck disable=SC2206  # 额外参数按空格分词是有意的
EXTRA=($ACL_EXTRA_ARGS)

for ((N = 1; N <= ACL_ATTEMPTS; N++)); do
    echo "@@ROUND $N"
    for S in "${SHAPE_ARR[@]}"; do
        # 形状串可含空格（如 "1024 256"）：仅去首尾空白；日志标记用下划线替代内部空格
        S="$(printf '%s' "$S" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
        STAG="${S// /_}"
        [[ -n "$S" ]] || continue
        for ((P = 1; P <= ACL_PAIRS; P++)); do
            for KIND in base opt; do
                if [[ "$KIND" == base ]]; then BIN="$BASE_BIN"; else BIN="$OPT_BIN"; fi
                echo "@@CMD round=$N shape=$STAG pair=$P kind=$KIND cmd=${PIN[*]} $BIN --shape $S --iters $ACL_ITERS --warmup $ACL_WARMUP --seed $ACL_SEED --variant $KIND ${EXTRA[*]}"
                OUT="$("${PIN[@]}" "$BIN" --shape "$S" --iters "$ACL_ITERS" --warmup "$ACL_WARMUP" --seed "$ACL_SEED" --variant "$KIND" "${EXTRA[@]}" 2>&1)" && RC=0 || RC=$?
                # 原始 stdout 完整保留
                printf '%s\n' "$OUT" | sed "s/^/@@OUT round=$N shape=$STAG pair=$P kind=$KIND /"
                T="$(printf '%s\n' "$OUT" | awk -F'time_us=' '/time_us=/ {v=$2; sub(/[^0-9.].*$/, "", v); print v; exit}')"
                C="$(printf '%s\n' "$OUT" | awk -F'checksum=' '/checksum=/ {v=$2; sub(/[^0-9a-zA-Z._+-].*$/, "", v); print v; exit}')"
                [[ -n "$T" ]] || T="NA"
                [[ -n "$C" ]] || C="NA"
                echo "@@SAMPLE round=$N shape=$STAG pair=$P kind=$KIND time_us=$T checksum=$C rc=$RC"
            done
        done
    done
    echo "@@ROUND_END $N"
done
echo "@@UNLOCK ok"
REMOTE
then
    echo "ERROR: ssh 会话失败，原始输出见 $COMBINED" >&2
    # 仍尝试汇总，以便保留逐轮日志与失败原因
fi

python3 "$SUMMARIZER" \
    --combined "$COMBINED" --out-dir "$OUT_DIR" \
    --rounds "$ROUNDS" --fluct "$FLUCT" \
    --task "$TASK_ID" --group "$GROUP" --repeat "$REPEAT"
