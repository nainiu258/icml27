#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# build_task.sh <TASK_ID>
#
# 用固定工具链（GCC 15.1.0 / -march=rv64gcv -mabi=lp64d -static）编译该任务
# scope.md 白名单内的源码；编译日志落 results/raw/<TASK_ID>/compile.log。
# 编译失败退出码非 0（4），并保留完整日志。只写 docs/acl2027/results/ 下的路径。
#
# 构建树构成（避免工作区已优化头文件进入编译、造成答案泄漏）：
#   1) git archive 71f73185 src 解包成基线整树；
#   2) 从 build-k230/CMakeCache.txt 对应的参考构建拷贝 CMake 生成头（platform.h 等）；
#   3) 仅把白名单文件从 tasks/<ID>/src/（或 ACL_SRC_OVERLAY，Agent 改动后的源码树）覆盖上去；
#   4) 白名单 .cpp/.c 编译成 .o；白名单 .h 用生成的 TU 做 -fsyntax-only 检查。
# 未列入白名单的头文件/源文件一律来自 git 基线，绝不使用当前工作区 src/。
set -euo pipefail

usage() {
    cat <<'EOF'
用法: build_task.sh <TASK_ID>
      build_task.sh --help

参数:
  TASK_ID   T01..T15（与 02-experiment-plan.md §1 表格一致）

行为:
  读取 tasks/<TASK_ID>/scope.md 的「## 允许修改的文件」小节，逐行取形如
  `- src/layer/riscv/xxx.h` 的白名单路径；路径相对 ncnn 仓库根，源码树镜像在
  tasks/<TASK_ID>/src/ 下（即 tasks/T01/src/src/layer/riscv/...）。
  编译日志标记（供 evaluate.py / normalize_trajectory.py 解析）:
    @@COMPILE <相对路径>
    @@COMPILE_STATUS=ok|fail [file=<相对路径>|task=<TASK_ID>]

环境变量（均有固定默认值，跨组必须一致）:
  ACL_GXX          固定交叉编译器，默认 /tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-g++
  ACL_CXXFLAGS     固定编译选项，默认 "-march=rv64gcv -mabi=lp64d -static"
  ACL_STD          C++ 标准，默认 c++11
  ACL_BASE_COMMIT  基线 git 提交，默认 71f73185
  ACL_BUILD_REF    参考构建的生成头目录，默认 <repo>/build-k230/src
  ACL_REPO_ROOT    git 基线所在仓库根，默认 <acl_root>/../..
  ACL_SRC_OVERLAY  覆盖白名单文件的源码树，默认 tasks/<TASK_ID>/src
                   （run_agent.sh 会指向 Agent 工作区，用于编译 Agent 改动后的代码）
  ACL_EXT_MARCH    参考构建对 _zfh/_zvfbfmin/_fp16s/_bf16s 文件附加的 ISA，
                   默认 rv64gcv_zfh_zvfh（CMakeCache NCNN_ZFH=ON 同款），其余文件严格用 ACL_CXXFLAGS

退出码: 0 成功 / 2 参数错误 / 3 契约文件缺失 / 4 编译失败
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
    echo "ERROR: 需要且仅需要 1 个参数 <TASK_ID>（用 --help 查看用法）" >&2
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
command -v git >/dev/null 2>&1 || { echo "ERROR: 未找到 git（需要 git archive 取基线整树）" >&2; exit 3; }
git -C "$REPO_ROOT" cat-file -e "$BASE_COMMIT^{commit}" 2>/dev/null || {
    echo "ERROR: 基线提交 $BASE_COMMIT 不存在于 $REPO_ROOT" >&2; exit 3; }

# 白名单解析：优先 scope.md 的「允许修改的文件」小节，其次 tasks/<ID>/whitelist.txt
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
    echo "ERROR: 无法从 $SCOPE 解析出白名单（需要 '## 允许修改的文件' 小节，每行 '- src/... .h'；也可提供 tasks/$TASK_ID/whitelist.txt）" >&2
    exit 3
fi

# ---- 基线整树 + 生成头 + 白名单覆盖 ----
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

# shellcheck disable=SC2206  # 固定选项串按空格分词是有意的
read -r -a CXXFLAG_ARRAY <<< "$CXXFLAGS_STR"
INCLUDES=(-I"$BUILD_TREE" -I"$BUILD_TREE/src" -I"$BUILD_TREE/src/layer" -I"$BUILD_TREE/src/layer/riscv")
# 参考构建 build-k230（CMakeCache: NCNN_ZFH=ON）对 fp16/bf16 源文件附加的 ISA 扩展与宏。
# 这是固定工具链配置的一部分，不是实验变量；仅按文件名模式启用，其余文件严格用
# ACL_CXXFLAGS 的 -march=rv64gcv -mabi=lp64d -static。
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
        echo "ERROR: 白名单源码不存在于构建树: $SRC（检查 $SRC_OVERLAY 或 git 基线）" >> "$LOG"
        echo "@@COMPILE_STATUS=fail file=$REL" >> "$LOG"
        STATUS=4
        continue
    fi
    OBJ="$OBJ_DIR/${REL//\//_}.o"
    FLAGS=("${CXXFLAG_ARRAY[@]}")
    DEFS=()
    if [[ "$REL" =~ _zfh|_zvfh|_zvfbfmin|_fp16s|_bf16s ]]; then
        # 与 build-k230 参考构建一致的 fp16/bf16 ISA 扩展（CMake: RISCV_MARCH_FLAG）
        for ((i = 0; i < ${#FLAGS[@]}; i++)); do
            [[ "${FLAGS[i]}" == -march=* ]] && FLAGS[i]="-march=$EXT_MARCH"
        done
        DEFS=("${EXT_DEFINES[@]}")
        echo "# ISA_PROFILE extended (-march=$EXT_MARCH, ${DEFS[*]}) for $REL" >> "$LOG"
    fi
    case "$REL" in
        *.h|*.hpp)
            # 头文件在 ncnn 中并非自包含：按其被 .cpp 包含时的上下文生成 TU 做语法检查
            TU="$OBJ_DIR/${REL//\//_}.tu.cpp"
            {
                for H in platform.h mat.h cpu.h layer.h; do printf '#include "%s"\n' "$H"; done
                printf '#include "riscv_usability.h"\n#include "riscv_activation.h"\n'
                if grep -q '^namespace ncnn' "$SRC"; then
                    # 自带 namespace ncnn 的类声明头，不再包裹（避免 ncnn::ncnn）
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
        # 不中断：继续编译其余白名单文件，便于一次拿到完整错误集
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
