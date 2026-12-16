#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# build_task.sh <TASK_ID>
#
# 用固定工具链（GCC 15.1.0 / -march=rv64gcv -mabi=lp64d -static）编译该任务
# scope.md 白名单内的源码；编译日志落 results/raw/<TASK_ID>/compile.log。
# 编译失败退出码非 0（4），并保留完整日志。只写 docs/acl2027/results/ 下的路径。

set -euo pipefail

usage() {
    cat <<'EOF'
用法: build_task.sh <TASK_ID>
      build_task.sh --help
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="${ACL_REPO_ROOT:-$(cd "$ACL_ROOT/../.." && pwd)}"
RAW_ROOT="$ACL_ROOT/results/raw"

GXX="${ACL_GXX:-/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++}"
CXXFLAGS_STR="${ACL_CXXFLAGS:--march=rv64gcv -mabi=lp64d -static}"
STD="${ACL_STD:-c++11}"
BASE_COMMIT="${ACL_BASE_COMMIT:-71f73185}"
BUILD_REF="${ACL_BUILD_REF:-$REPO_ROOT/build-k230/src}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then usage; exit 0; fi
if [[ $# -ne 1 ]]; then
    echo "ERROR: 需要且仅需要 1 个参数 <TASK_ID>" >&2
    exit 2
fi
TASK_ID="$1"
if [[ ! "$TASK_ID" =~ ^T(0[1-9]|1[0-5])$ ]]; then
    echo "ERROR: TASK_ID 必须是 T01..T15，收到 '$TASK_ID'" >&2
    exit 2
fi

TASK_DIR="$ACL_ROOT/tasks/$TASK_ID"
SCOPE="$TASK_DIR/scope.md"
SRC_OVERLAY="${ACL_SRC_OVERLAY:-$TASK_DIR/src}"
OUT_DIR="$RAW_ROOT/$TASK_ID"
OBJ_DIR="$OUT_DIR/obj"
BUILD_TREE="$OUT_DIR/build_tree"
LOG="$OUT_DIR/compile.log"

[[ -d "$TASK_DIR" ]]   || { echo "ERROR: 任务目录不存在: $TASK_DIR" >&2; exit 3; }
[[ -f "$SCOPE" ]]      || { echo "ERROR: 缺少 $SCOPE（scope.md 定义白名单）" >&2; exit 3; }
[[ -d "$SRC_OVERLAY" ]] || { echo "ERROR: 缺少源码覆盖树: $SRC_OVERLAY" >&2; exit 3; }
[[ -x "$GXX" ]]        || { echo "ERROR: 固定工具链不可执行: $GXX" >&2; exit 3; }
[[ -d "$BUILD_REF" ]]  || { echo "ERROR: 缺少参考构建生成头目录: $BUILD_REF" >&2; exit 3; }

WHITELIST_FILE="$OUT_DIR/whitelist.txt"
mkdir -p "$OUT_DIR" "$OBJ_DIR"
if [[ -f "$TASK_DIR/whitelist.txt" ]]; then
    cp "$TASK_DIR/whitelist.txt" "$WHITELIST_FILE"
else
    awk '
      tolower($0) ~ /^##.*(允许修改|白名单|whitelist)/ { insec=1; next }
      /^##/ { insec=0 }
      insec && /^[[:space:]]*-/ {
        line = $0
        if (match(line, /`[^`]+`/)) {
          s = substr(line, RSTART + 1, RLENGTH - 2)
        } else {
          sub(/^[[:space:]]*-[[:space:]]*/, "", line)
          s = line
          sub(/[[:space:]].*$/, "", s)
        }
        gsub(/[[:space:]]/, "", s)
        if (s ~ /^src\/.*\.(h|hpp|cpp|cc|c)$/) print s
      }
    ' "$SCOPE" > "$WHITELIST_FILE"
fi
if [[ ! -s "$WHITELIST_FILE" ]]; then
    echo "ERROR: 无法从 $SCOPE 解析出白名单" >&2
    exit 3
fi

rm -rf "$BUILD_TREE"
mkdir -p "$BUILD_TREE"
git -C "$REPO_ROOT" archive "$BASE_COMMIT" src | tar -x -C "$BUILD_TREE"
cp "$BUILD_REF"/*.h "$BUILD_TREE/src/" 2>/dev/null || true
N_OVERLAY=0
while IFS= read -r REL; do
    [[ -n "$REL" ]] || continue
    if [[ -f "$SRC_OVERLAY/$REL" ]]; then
        mkdir -p "$(dirname "$BUILD_TREE/$REL")"
        cp "$SRC_OVERLAY/$REL" "$BUILD_TREE/$REL"
        N_OVERLAY=$((N_OVERLAY + 1))
    fi
done < "$WHITELIST_FILE"

{
    echo "# build_task.sh 编译日志"
    echo "# task=$TASK_ID"
    echo "# gxx=$GXX"
    echo "# cxxflags=$CXXFLAGS_STR -std=$STD"
    echo "# base_commit=$BASE_COMMIT (git archive，未用工作区 src/)"
    echo "# build_ref=$BUILD_REF (CMake 生成头)"
    echo "# src_overlay=$SRC_OVERLAY (仅白名单 $N_OVERLAY 个文件覆盖)"
    echo "# build_tree=$BUILD_TREE"
    echo "# whitelist=$(tr '\n' ' ' < "$WHITELIST_FILE")"
} > "$LOG"

read -r -a CXXFLAG_ARRAY <<< "$CXXFLAGS_STR"
INCLUDES=(-I"$BUILD_TREE" -I"$BUILD_TREE/src" -I"$BUILD_TREE/src/layer" -I"$BUILD_TREE/src/layer/riscv")
EXT_MARCH="${ACL_EXT_MARCH:-rv64gcv_zfh_zvfh}"
EXT_DEFINES=(-D__fp16=_Float16)

STATUS=0
N=0
while IFS= read -r REL; do
    [[ -n "$REL" ]] || continue
    SRC="$BUILD_TREE/$REL"
    N=$((N + 1))
    echo "@@COMPILE $REL" >> "$LOG"
    if [[ ! -f "$SRC" ]]; then
        echo "ERROR: 白名单源码不存在于构建树: $SRC" >> "$LOG"
        echo "@@COMPILE_STATUS=fail file=$REL" >> "$LOG"
        STATUS=4
        continue
    fi
    OBJ="$OBJ_DIR/${REL//\//_}.o"
    FLAGS=("${CXXFLAG_ARRAY[@]}")
    DEFS=()
    if [[ "$REL" =~ _zfh|_zvfh|_zvfbfmin|_fp16s|_bf16s ]]; then
        for ((i = 0; i < ${#FLAGS[@]}; i++)); do
            [[ "${FLAGS[i]}" == -march=* ]] && FLAGS[i]="-march=$EXT_MARCH"
        done
        DEFS=("${EXT_DEFINES[@]}")
        echo "# ISA_PROFILE extended (-march=$EXT_MARCH, ${DEFS[*]}) for $REL" >> "$LOG"
    fi
    case "$REL" in
        *.h|*.hpp)
            TU="$OBJ_DIR/${REL//\//_}.tu.cpp"
            {
                for H in platform.h mat.h cpu.h layer.h; do printf '#include "%s"\n' "$H"; done
                printf '#include "riscv_usability.h"\n#include "riscv_activation.h"\n'
                if grep -q '^namespace ncnn' "$SRC"; then
                    printf '#include "%s"\n' "${REL#src/}"
                else
                    printf 'namespace ncnn {\n#include "%s"\n}\n' "${REL#src/}"
                fi
            } > "$TU"
            CMD=("${FLAGS[@]}" "-std=$STD" "${INCLUDES[@]}" "${DEFS[@]}" -x c++ -fsyntax-only "$TU")
            ;;
        *)
            CMD=("${FLAGS[@]}" "-std=$STD" "${INCLUDES[@]}" "${DEFS[@]}" -c "$SRC" -o "$OBJ")
            ;;
    esac
    if "$GXX" "${CMD[@]}" >> "$LOG" 2>&1; then
        echo "@@COMPILE_STATUS=ok file=$REL" >> "$LOG"
    else
        echo "@@COMPILE_STATUS=fail file=$REL" >> "$LOG"
        STATUS=4
    fi
done < "$WHITELIST_FILE"

if [[ "$N" -eq 0 || "$N_OVERLAY" -eq 0 ]]; then
    echo "ERROR: 白名单为空或覆盖文件数为 0" >> "$LOG"
    STATUS=4
fi
if [[ "$STATUS" -eq 0 ]]; then
    echo "@@COMPILE_STATUS=ok task=$TASK_ID" >> "$LOG"
    echo "OK: $TASK_ID 白名单 $N 个源码全部编译通过，日志 $LOG"
else
    echo "@@COMPILE_STATUS=fail task=$TASK_ID" >> "$LOG"
    echo "FAIL: $TASK_ID 编译失败，详见 $LOG" >&2
fi
exit "$STATUS"
