#!/bin/bash
# One command for the whole open test suite (TESTS.md: T0 compliance, T1 numerical correctness, round time):
#   bash run_all.sh [--force] [--dry-run] [out_prefix]   (default $NMB_RUNS/all; environment: env.sh)
# A tree whose content hash already passed is not re-run (tests/result_cache.py); --force re-runs it.
# CPU first (preflight, static checks), then one GPU ticket: tests/run_suite.sh (one persistent engine for every
# job, then the block-precision gate); report: tests/report.py -> <out>.report.{json,md}.
set -e
cd "$(dirname "$0")"
. ./env.sh
if [ -n "${USB_HANDOFF_DIR:-}" ] && [ -z "${USB_HANDOFF_CHILD:-}${NMB_EVAL_RUNTIME:-}" ]; then
  exec "$NMB_PY" dev/handoff.py suite "$PWD" "$@"
fi
FORCE=0
while [ "${1:-}" = --dry-run ] || [ "${1:-}" = --force ]; do
  [ "$1" = --dry-run ] && export DRYRUN=1
  [ "$1" = --force ] && FORCE=1
  shift
done
OUT=${1:-$NMB_RUNS/all}
mkdir -p "$(dirname "$OUT")"
if [ "${DRYRUN:-0}" != 1 ]; then
  rm -f "$OUT.report.json" "$OUT.report.md"
fi
DRYRUN=1 bash tests/run_suite.sh $OUT.pc_pre > $OUT.preflight.log 2>&1 || { cat $OUT.preflight.log; echo "PREFLIGHT FAILED"; exit 3; }
grep PREFLIGHT "$OUT.preflight.log"
# T0.4 static part: binary scan, static rules, forbidden imports (no GPU)
$NMB_PY tests/trust_check.py cpu "$(pwd)" > "$OUT.static.json" || { cat "$OUT.static.json"; echo "STATIC CHECKS FAILED (T0.4)"; exit 3; }
echo "STATIC CHECKS PASS (T0.4)"
[ "${DRYRUN:-0}" != 1 ] || exit 0
# identical tree already passed: reuse that report instead of the GPU run (--force re-runs)
TREE=$($NMB_PY tests/result_cache.py hash "$(pwd)")
if [ "$FORCE" != 1 ] && PREV=$($NMB_PY tests/result_cache.py lookup "$NMB_RUNS" run_all "$TREE"); then
  cp "$PREV" "$OUT.report.json"; cp "${PREV%.json}.md" "$OUT.report.md" 2>/dev/null || true
  echo "REUSED: tree $TREE already passed run_all.sh ($PREV); bash run_all.sh --force re-runs"
  cat "$OUT.report.md" 2>/dev/null
  exit 0
fi
$NMB_GPU_WRAPPER bash -c "cd $(pwd) && bash tests/run_suite.sh $OUT && $NMB_PY tests/report.py $OUT $OUT.static.json"
$NMB_PY tests/result_cache.py record "$NMB_RUNS" run_all "$TREE" "$OUT.report.json"
echo "tree $TREE recorded as passing"
