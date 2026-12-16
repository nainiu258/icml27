#!/bin/bash
# 主实验批量串行运行（统一 config_v2，避免真机/CPU 互相干扰）
# 用法: run_grid.sh <TASKS_CSV> <GROUPS_CSV> <REPEATS_CSV> [TIMEOUT_PER_SAMPLE]
# 例:   run_grid.sh T01,T12,T15 E0,E2,E3 1 1800
set -u
cd "$(dirname "$0")/.."
export ACL_MAX_TOKENS=20000000 ACL_MAX_ITERATIONS=200
TS=${1:-T01}; GS=${2:-E0,E2,E3}; RS=${3:-1}; TO=${4:-1800}
LOG=/tmp/k230bench/grid_progress.log
IFS=',' read -ra tasks <<< "$TS"; IFS=',' read -ra groups <<< "$GS"; IFS=',' read -ra reps <<< "$RS"
for t in "${tasks[@]}"; do for g in "${groups[@]}"; do for r in "${reps[@]}"; do
  d="results/raw/$t/$g/$r"
  if [ -f "$d/sample.json" ]; then echo "SKIP $t/$g/$r (已有)" | tee -a "$LOG"; continue; fi
  echo "START $(date +%H:%M:%S) $t/$g/$r" | tee -a "$LOG"
  timeout "$TO" bash scripts/run_agent.sh "$t" "$g" "$r" >> /tmp/k230bench/grid_detail.log 2>&1
  rc=$?
  echo "DONE  $(date +%H:%M:%S) $t/$g/$r EXIT=$rc" | tee -a "$LOG"
done; done; done
echo "GRID_DONE $(date +%H:%M:%S)" | tee -a "$LOG"
