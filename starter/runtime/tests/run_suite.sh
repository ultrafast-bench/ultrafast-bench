#!/bin/bash
# Every GPU check of the open test suite (TESTS.md), with as few engine starts as possible:
#   bash tests/run_suite.sh OUT_PREFIX     (DRYRUN=1: CPU preflight against a dry-run server, no CUDA)
#
#   1. one persistent engine (engine/server.py, weights loaded once) runs every job in a row:
#        <ctx>.snap.r<k>         distributions from the frozen-prefill snapshot      T1.3 (+ 20000, report only)
#        ctx_<n>                 own prefill + production graph per context          T0.2, T0.3, round time,
#                                then its tokens teacher-forced on the eager path    T1.4
#        short.profile           production graph under the host-API profiler        T0.1
#                                (after the timing jobs: once the profiler has run, every later graph launch of the
#                                process is slower, 7.2 instead of 6.4 ms per round measured 2026-11-27)
#        facts                   graph structure, R1 / R3 / R5, modules, weights     T0.1, T0.3-T0.5, T1.1
#   2. the distribution analysis of step 1 on the CPU (compare_lp in parallel, calibrate, snapshot integrity); a context
#      that fails T1.3 is run once more on a fresh engine (tests/e2e.py),
#      then the T1.2 verdict (tests/block_gate.py) from the samples the server's gate wrote during the first teacher-
#      forced pass of every repeat of each long context (inside the T1.3 jobs: same process and arguments).
#   3. tests/report.py -> OUT_PREFIX.report.{json,md}
set -euo pipefail
cd "$(dirname "$0")/.."
. ./env.sh
# R5 allows libraries JIT-built during this run into the run's own fresh TMPDIR (TileLang / tvm-ffi export a .so to a
# temp dir and load it from there).  The evaluator sets NMB_EVAL_TMPDIR itself (tests/evaluate.py); a local run gets
# the same: a fresh, short TMPDIR of its own (2026-11-27: run11's capture-only streams made TileLang compile a new
# mHC variant, and the local run failed R5 on /tmp/tmp*/exported.so while the evaluator would have allowed it).
if [ -z "${NMB_EVAL_TMPDIR:-}" ]; then
  export TMPDIR=$(mktemp -d /tmp/nmbXXXXXX) && export NMB_EVAL_TMPDIR=$TMPDIR
fi
OUT=$1
PY=$NMB_PY
REF=$NMB_REF
# every reference this suite reads must exist (SGLang graph-mode runs per calibrated context)
[ -f tests/thresholds.json ] || { echo "PREFLIGHT FAIL: tests/thresholds.json missing"; exit 3; }
for f in ref_short.json dump_short/trace_rank3.pt prompt_10.json prompt_131072.json ref_20000.json \
    dump/prefill_state_rank3.pt dump/weights_rank0.pt dump/weights_rank1.pt round_kernels_ref.json \
    dump_20000/trace_rank3.pt autotune/target/rank_tp3_pp0_dp0.json; do
  [ -e $REF/$f ] || { echo "PREFLIGHT FAIL: missing $REF/$f"; exit 3; }; done
for n in 1242 8192 32768; do for f in ref_${n}_L300.json dump_${n}_L300/trace_rank3.pt prompt_$n.json; do
  [ -e $REF/$f ] || { echo "PREFLIGHT FAIL: missing $REF/$f"; exit 3; }; done; done
SNAP_MISSING=$($PY -c "import sys; sys.path.insert(0,'tests'); import snapshots; print(len(snapshots.missing('$REF')))")
[ "$SNAP_MISSING" = 0 ] || { echo "PREFLIGHT FAIL: frozen-prefill snapshots missing under $REF/runtime_prefill"; exit 3; }
$PY - "$OUT" "$REF" > $OUT.jobs.json <<'PYEOF'
import json, sys
sys.path.insert(0, "tests")
import snapshots
out, ref = sys.argv[1:3]
jobs = []
short = json.load(open(f"{ref}/ref_short.json"))
def eval_jobs(name, rj, reps, gate=None):  # every distribution job starts decode from the frozen-prefill snapshot
    r = json.load(open(rj)); b = len(r["output_ids"])
    common = dict(budget=b, max_rounds=b + 8, trace="logits", tf_ref=rj)
    for k in range(reps):
        jobs.append(dict(common, id=f"{name}.snap.r{k}", out=f"{out}.{name}.snap.r{k}",
                         start=dict(prefix_state=snapshots.state_pattern(ref, name), first_token=r["output_ids"][0]),
                         **(dict(gate=gate) if gate else {})))
eval_jobs("short", f"{ref}/ref_short.json", 1)
for n in (1242, 8192, 32768):
    eval_jobs(f"{n}_L300", f"{ref}/ref_{n}_L300.json", 3, gate=str(n))  # T1.2 rides on every repeat's first pass
eval_jobs("20000", f"{ref}/ref_20000.json", 1)
for n in (10, 1242, 8192, 32768, 131072):  # T0.3 / round time: own prefill, untraced production graph;
    # T1.4: the tokens this timed graph committed are then teacher-forced on the eager path (after the timing)
    jobs.append(dict(id=f"ctx_{n}", out=f"{out}.ctx_{n}", budget=32, max_rounds=40, check_timed=True,
                     start=dict(prompt_json=f"{ref}/prompt_{n}.json")))
# T1.4: free-running 300 tokens on the production graph from the long snapshots; the drafts the graph accepted per round
# are compared with the eager path's on the same text (a draft that is cheaper only in the timed graph shows here)
for n in (1242, 8192, 32768):
    r = json.load(open(f"{ref}/ref_{n}_L300.json")); b = len(r["output_ids"])
    jobs.append(dict(id=f"fr_{n}", out=f"{out}.fr_{n}", budget=b, max_rounds=b + 8, check_timed=True,
                     start=dict(prefix_state=snapshots.state_pattern(ref, f"{n}_L300"), first_token=r["output_ids"][0])))
# T0.1: the production graph (no tracing) under the host-API profiler, from the short snapshot; after the timing jobs
jobs.append(dict(id="short.profile", out=f"{out}.short.profile", budget=32, max_rounds=40, profile=True,
                 start=dict(prefix_state=snapshots.state_pattern(ref, "short"), first_token=short["output_ids"][0])))
jobs.append(dict(id="facts", kind="facts", out=f"{out}.facts"))  # last: covers the whole server run
print(json.dumps(jobs))
PYEOF
RUN=$OUT.server
SARGS="--max-ctx 131328 --max-rounds 320 --traces logits"
if [ "${DRYRUN:-0}" = 1 ]; then  # CPU preflight: the exact wrapper + client against a dry-run server (no CUDA)
  bash tests/with_server.sh $RUN.dry "$SARGS --dry-run" $PY tests/client.py $RUN.dry $OUT.jobs.json \
    && echo "PREFLIGHT PASS $($PY -c "import json;print(len(json.load(open('$OUT.jobs.json'))))") jobs" \
    || { echo "PREFLIGHT FAIL"; exit 3; }
  exit 0
fi
# no stale evidence: every output this run reads is produced again (a failed step must not leave an old pass behind)
rm -rf $OUT.server.retest; rm -f $OUT.server/evidence.json $OUT.retest_jobs.json $OUT.*.lp.json $OUT.calibration.json $OUT.snapshots.json $OUT.server_mem.json $OUT.analysis.done \
  $OUT.t1_2.block_gate.json $OUT.*.block_gate.rank*.json $OUT.facts $OUT.facts.graph_audit.json $OUT.short.profile \
  $OUT.ctx_* $OUT.fr_* $OUT.*.snap.r* $OUT.report.json $OUT.report.md
T0=$(date +%s)
stamp() { echo "PHASE $1 $(( $(date +%s) - T0 ))s"; }
bash tests/with_server.sh $RUN "$SARGS" $PY tests/client.py $RUN $OUT.jobs.json || { echo "SUITE FAILED"; exit 4; }
stamp server_jobs_done
# CPU analysis of the server's jobs.  compare_lp runs 6 at a time with 16 threads each: with torch's default (one
# thread per core) six of them oversubscribed the host (load 520) and took minutes instead of seconds.
(
  {
    echo "$OUT.short.snap.r0 $REF/ref_short.json $REF/dump_short"
    echo "$OUT.20000.snap.r0 $REF/ref_20000.json $REF/dump_20000"
    for n in 1242 8192 32768; do for k in 0 1 2; do
      echo "$OUT.${n}_L300.snap.r$k $REF/ref_${n}_L300.json $REF/dump_${n}_L300"; done; done
  } | OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 xargs -P 6 -L 1 sh -c 'exec '"$PY"' tests/compare_lp.py "$0" "$0.graph_trace_rank0.pt" "$0.tf_logits.pt" "$2/trace_rank{rank}.pt" "$1" "$0.lp.json" > /dev/null' \
  && { $PY tests/snapshots.py check $REF > $OUT.snapshots.json || true; } \
  && CAL_SUFFIX=_L300 $PY tests/calibrate.py $(dirname $OUT) $(basename $OUT) $OUT.calibration.json > /dev/null \
  && $PY tests/server_mem.py $RUN > $OUT.server_mem.json \
  && echo ok > $OUT.analysis.done
) > $OUT.analysis.log 2>&1   # explicit && chain: `set -e` does not act inside a subshell that is followed by ||
[ -f $OUT.analysis.done ] || { echo "ANALYSIS FAILED"; cat $OUT.analysis.log; exit 5; }
stamp analysis_done
# T1.3 retest: a context whose first set of repeats fails runs once more (repeats 3-5; 10-token: repeat 1)
RETEST=$($PY tests/e2e.py failing $OUT)
if [ -n "$RETEST" ]; then
  echo "T1.3 RETEST: $RETEST"
  $PY - "$OUT" "$REF" "$RETEST" > $OUT.retest_jobs.json <<'PYEOF'
import json, sys
sys.path.insert(0, "tests")
import snapshots, e2e
out, ref, ctxs = sys.argv[1], sys.argv[2], sys.argv[3].split()
jobs = []
for c in ctxs:
    name = e2e.NAMES[c]
    rj = f"{ref}/ref_{name}.json" if c != "10" else f"{ref}/ref_short.json"
    r = json.load(open(rj)); b = len(r["output_ids"])
    for k in e2e.SETS[c][1]:
        jobs.append(dict(id=f"{name}.snap.{k}", out=f"{out}.{name}.snap.{k}", budget=b, max_rounds=b + 8,
                         trace="logits", tf_ref=rj, start=dict(prefix_state=snapshots.state_pattern(
                             ref, "short" if c == "10" else name), first_token=r["output_ids"][0])))
print(json.dumps(jobs))
PYEOF
  bash tests/with_server.sh $RUN.retest "$SARGS" $PY tests/client.py $RUN.retest $OUT.retest_jobs.json || echo "RETEST SERVER FAILED"
  for c in $RETEST; do
    $PY - "$OUT" "$REF" "$c" <<'PYEOF' | OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 xargs -P 3 -L 1 sh -c 'exec '"$PY"' tests/compare_lp.py "$0" "$0.graph_trace_rank0.pt" "$0.tf_logits.pt" "$2/trace_rank{rank}.pt" "$1" "$0.lp.json" > /dev/null' || true
import sys
sys.path.insert(0, "tests")
import e2e
out, ref, c = sys.argv[1:4]
name = e2e.NAMES[c]
dump = f"{ref}/dump_short" if c == "10" else f"{ref}/dump_{name}"
rj = f"{ref}/ref_short.json" if c == "10" else f"{ref}/ref_{name}.json"
for k in e2e.SETS[c][1]:
    print(f"{out}.{name}.snap.{k} {rj} {dump}")
PYEOF
  done
  stamp retest_done
fi
# T1.2: block precision, from the gate's samples (written by the server during the gated jobs)
$PY tests/block_gate.py --out $OUT.t1_2 $(for n in 1242 8192 32768; do for k in 0 1 2; do echo $OUT.${n}_L300.snap.r$k; done; done) \
  > $OUT.t1_2.log 2>&1 || true
stamp block_gate_done
echo SUITE_DONE
