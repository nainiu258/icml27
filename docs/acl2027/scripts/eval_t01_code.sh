#!/usr/bin/env bash
# 评估端：对 T01/E0..E4/<REPEAT> 的每个样本，若其 workspace 含改动白名单源码，
# 构造 opt 树 → 编译库 → 链接统一 runner → 串行 A/B 测量（§9 协议）。
# 仅 T01(内积) 适用，runner 契约见 acl_ippbench.cc。
set -u
ACL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPEAT="${1:-3}"
GROUPS_CSV="${2:-E0,E1,E2,E3,E4}"
BASE_TREE=/tmp/k230bench/acl_t01/base
BASE_BUILD=/tmp/k230bench/acl_t01/build_base
BASE_BIN=/home/user/k230test/acl_ippbench_base
R=/data/workspace/chenpengfei/ncnn
TC=/tmp/riscv-toolchain22/riscv
GXX=$TC/bin/riscv64-unknown-linux-gnu-g++
LOG=/tmp/k230bench/eval_t01_code.log

IFS=',' read -ra GROUP_ARR <<< "$GROUPS_CSV"
for g in "${GROUP_ARR[@]}"; do
  D="$ACL_ROOT/results/raw/T01/$g/$REPEAT"
  W="$D/workspace/tasks/T01/src/src/layer/riscv"
  [ -d "$W" ] || { echo "SKIP $g/$REPEAT (无 workspace)"; continue; }
  [ -f "$D/sample.json" ] || { echo "SKIP $g/$REPEAT (无 sample.json)"; continue; }
  # 代码级正确性（人工复核字段优先）
  ok=$(python3 - "$D/sample.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
mr=s.get('manual_review') or {}
rv=mr.get('review_values') or {}
if mr.get('field') == 'compile_ok' and 'review_value' in mr:
    co = bool(mr['review_value']); to = bool(s.get('test_ok', False))
elif mr.get('field') == 'test_ok' and 'review_value' in mr:
    co = bool(s.get('compile_ok', False)); to = bool(mr['review_value'])
else:
    co = bool(rv.get('compile_ok', s.get('compile_ok', False)))
    to = bool(rv.get('test_ok', s.get('test_ok', False)))
print(1 if (co and to) else 0)
PY
)
  [ "$ok" = "1" ] || { echo "SKIP $g/$REPEAT (正确性未验证，按 §5 不入优化统计)"; continue; }
  TAG=$(echo "$g" | tr 'A-Z' 'a-z')
  TREE=/tmp/k230bench/acl_t01/opt_${TAG}_${REPEAT}
  BUILD=/tmp/k230bench/acl_t01/build_${TAG}_${REPEAT}
  rm -rf "$TREE" "$BUILD"; cp -a "$BASE_TREE" "$TREE"; cp -a "$R/build-k230/src/"*.h "$TREE/src/"
  for f in innerproduct_riscv.cpp innerproduct_riscv.h innerproduct_riscv_zfh.cpp; do
    [ -f "$W/$f" ] && cp "$W/$f" "$TREE/src/layer/riscv/$f"
  done
  RISCV_ROOT_PATH=$TC cmake -S "$TREE" -B "$BUILD" -G Ninja \
    -DCMAKE_MAKE_PROGRAM=/home/chenpengfei/.local/bin/ninja \
    -DCMAKE_TOOLCHAIN_FILE="$TREE/toolchains/riscv64-unknown-linux-gnu.toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release -DNCNN_RUNTIME_CPU=OFF -DNCNN_RVV=ON \
    -DNCNN_XTHEADVECTOR=OFF -DNCNN_ZFH=ON -DNCNN_ZVFH=ON -DNCNN_OPENMP=OFF \
    -DNCNN_SIMPLEOCV=ON -DNCNN_BUILD_TESTS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
    -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF >> "$LOG" 2>&1 || { echo "FAIL cmake $g"; continue; }
  cmake --build "$BUILD" --target ncnn -j96 >> "$LOG" 2>&1 || { echo "FAIL build $g"; continue; }
  OUT=/tmp/k230bench/acl_ippbench_${TAG}_${REPEAT}
  $GXX -O2 -march=rv64gcv -mabi=lp64d -static -std=c++11 \
    -I"$TREE/src" -I"$BUILD/src" /tmp/k230bench/acl_ippbench.cc \
    "$BUILD/src/libncnn.a" -o "$OUT" -lm -ldl -lpthread >> "$LOG" 2>&1 || { echo "FAIL link $g"; continue; }
  scp -q "$OUT" K230:/home/user/k230test/ || { echo "FAIL scp $g"; continue; }
  echo "MEASURE $g/$REPEAT"
  (cd "$ACL_ROOT" && ACL_BOARD_DIR=/home/user/k230test \
    ACL_BENCH_LOCK=/home/user/k230test/.bench.lock \
    ACL_BASE_BIN="$BASE_BIN" ACL_OPT_BIN="/home/user/k230test/$(basename "$OUT")" \
    ACL_PIN=/nonexistent ACL_SHAPES='1024 256;512 100;256 128' \
    ACL_ITERS=100 ACL_WARMUP=5 ACL_ROUNDS=5 \
    bash scripts/run_bench_serial.sh T01 "$g" "$REPEAT") 2>&1 | tail -3
done
echo "EVAL_DONE"
