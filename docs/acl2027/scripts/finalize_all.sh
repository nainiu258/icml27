#!/usr/bin/env bash
# 冻结样本后的统一全链路刷新（纯本地重算，不跑真机、不生成新样本、不 commit）。
# 用法: cd docs/acl2027 && bash scripts/finalize_all.sh
# 顺序：去泄漏扫描 → 指标 → 失败分类 → 表格 → 统计效力 → 停止判据 → 覆盖表
#       → 三口径越权 → 论文图 → 14 项数值溯源/脚本自检。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
FAILED=0
run() {
  echo "=== $* ==="
  "$@" || { echo "FAIL: $*"; FAILED=1; }
}
run python3 knowledge/check_leakage.py
run python3 scripts/evaluate.py --observed-only
run python3 scripts/classify_failures.py
run python3 scripts/make_tables.py
run python3 scripts/statistical_power.py
run python3 scripts/statistical_power_deep.py
run python3 scripts/power_stopping_rule.py
run python3 scripts/coverage_table.py
run python3 scripts/privilege_dual_metric.py
run python3 figures/make_paper_figures.py

echo "=== 脚本语法自检 ==="
for f in scripts/*.sh; do bash -n "$f" || { echo "FAIL bash -n $f"; FAILED=1; }; done
python3 - <<'PY' || FAILED=1
import glob, py_compile
files = glob.glob('scripts/*.py') + ['figures/make_paper_figures.py',
                                    'figures/plot_paper.py', 'knowledge/check_leakage.py']
for f in files:
    py_compile.compile(f, cfile='/tmp/acl_finalize_pycache.pyc', doraise=True)
print('py_compile OK:', len(files), 'files')
PY

echo "=== 权威数字快照 ==="
python3 - <<'PY'
import json
m = json.load(open('results/structured/metrics.json'))
p = json.load(open('results/structured/power_stopping_rule.json'))
print('N=%s planned=%s enumerated=%s correct_code=%s measured=%s' % (
    m['design']['N'], m['design']['planned_grid_size'], m['design']['enumerated_grid_size'],
    sum(1 for s in m['samples'] if s['correct_code']),
    sum(1 for s in m['samples'] if s['speedup'] is not None)))
print('stopping_rule state=%s stop=%s C=%s' % (
    p['stopping_rule']['state'], p['stopping_rule']['stop'],
    [c['continue'] for c in p['stopping_rule']['criteria'][:3]]))
PY
echo "FINALIZE_ALL FAILED=$FAILED"
exit "$FAILED"
