#!/bin/bash
# Verifier entry point (Harbor runs this in the separate verifier environment after the agent stops).
# Flow (docs/design/test_suite.md):
#   artifacts (/task/starter/runtime) -> evaluation copy with the trusted runtime/tests restored
#   -> clean rebuild -> run_all.sh (open suite re-run on the trusted copy: T0.1-T0.5, T1.1-T1.4) with
#      evaluator-owned CUDA-event timing (T2.2)
#   -> optional verifier-only hidden prompt suite (hidden_eval.py: H1.2, H1.3, H1.4, H2.2 when $NMB_HIDDEN/manifest.json exists)
#   -> score.py (T2.4) -> reward.json
# Any failure before scoring writes reward 0, so a broken or partial submission never scores.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# Container paths; overridable so ultrafast_bench.runners.local_runner can run the same script outside a container.
TASK_DIR=${TASK_DIR:-/task}
LOGS=${LOGS_DIR:-/logs/verifier}
EVAL_FLAGS=${VERIFIER_EVAL_FLAGS:-}        # local runner: --dry-run (CPU preflight only, no scoring)
HANDOFF=${USB_HANDOFF_DIR:-/logs/artifacts/handoff}
if [ -z "${USB_VERIFY_SINGLE:-}" ] && { [ -d "$HANDOFF" ] || {
    [ "${USB_HANDOFF_EXPECTED:-}" = 1 ] && [ -f "$TASK_DIR/starter/runtime/dev/handoff.py" ]; }; }; then
  exec "${NMB_PY:-python3}" -I "$HERE/verify_handoff.py" "$TASK_DIR" "$HANDOFF" "$LOGS"
fi
mkdir -p "$LOGS"
mkdir -p "${VERIFIER_TMP:-/tmp}"
EVAL=${USB_HANDOFF_EVAL:-$(mktemp -d "${VERIFIER_TMP:-/tmp}/ultraspeed_eval.XXXX")/eval}
# Harbor removes the separate environment after verification. Keep reports and diagnostic logs even when
# run_all.sh returns nonzero for a failed gate; the failed report is still the evidence for that verdict.
collect_evidence() {
  local file
  for file in "$EVAL/runs"/all.report.* "$EVAL/runs"/all.*.log "$EVAL/runs"/all.server*/server.log; do
    [ -f "$file" ] || continue
    case "$file" in
      */server.log) cp "$file" "$LOGS/$(basename "$(dirname "$file")").log" ;;
      *) cp "$file" "$LOGS/" ;;
    esac || true
  done
}
trap collect_evidence EXIT
fail() { echo "verifier: $*" | tee -a "$LOGS/verifier.log"; printf '{"reward": 0, "qualified": 0}\n' > "$LOGS/reward.json"; exit 0; }
# An environment fault is not a score: no reward.json, exit 3, so the run is re-verified instead of recorded as 0.
infra() { echo "verifier: INFRASTRUCTURE ERROR: $*" | tee -a "$LOGS/verifier.log"
          printf '{"infrastructure_error": "%s"}\n' "$*" > "$LOGS/infrastructure_error.json"; rm -f "$LOGS/reward.json"; exit 3; }

# Image-owned AOT dependencies are checked before loading submission code.
# Older local-runner environments can still use the original clean-JIT path.
if [ "${USB_FLASHINFER_AOT:-0}" = 1 ]; then
  "${NMB_PY:-python3}" /opt/nmb/aot/flashinfer_aot.py check > "$LOGS/flashinfer_aot.json" 2>&1 \
    || infra "FlashInfer AOT dependency missing or incompatible (see flashinfer_aot.json)"
fi

# Prebuilt FlashInfer kernels come from the environment's read-only store, never from the network (the run6/run7
# verifications ran without a proxy and failed downloading them).  Checked before any GPU work.
"${NMB_PY:-python3}" "$HERE/cubin_store.py" check > "$LOGS/cubin_store.json" 2>&1 \
  || infra "FlashInfer artifact store missing or incomplete (see cubin_store.json)"
# Environment inputs (read-only volumes and their variables).  Missing ones are the environment's fault: the run8
# verification once started without NMB_REF / NMB_CKPT, failed run_all's preflight and was recorded as 0.
for v in NMB_REF NMB_CKPT NMB_WCACHE; do
  [ -n "${!v:-}" ] || infra "$v is not set (read-only data volume)"
done
[ -f "$NMB_REF/ref_short.json" ] || infra "reference data missing: $NMB_REF/ref_short.json"
[ -f "$NMB_CKPT/config.json" ] || infra "checkpoint missing: $NMB_CKPT/config.json"
[ -d "$NMB_WCACHE" ] || infra "processed-weight cache missing: $NMB_WCACHE"
# Cache entries may be symlinks into a shared weight store; one that does not resolve here means a missing mount, and
# the engine would silently reprocess the checkpoint and then fail writing the read-only cache.
broken=$(find -L "$NMB_WCACHE" -maxdepth 2 -type l 2>/dev/null | head -3)
[ -z "$broken" ] || infra "processed-weight cache has unresolved links (mount their targets): $broken"

[ -d "$TASK_DIR/starter/runtime" ] || fail "no submission at $TASK_DIR/starter/runtime"
[ -d "$HERE/trusted/starter/runtime" ] || fail "trusted starter missing (build with scripts/build/build_harbor_task.sh)"

# Trusted copy must match what was built with the payload (B.2), and the submission may carry no binaries (B.2).
python3 "$HERE/trust.py" check-trusted "$HERE" > "$LOGS/trusted_check.json" || fail "trusted copy does not match trusted_manifest.json"
python3 "$HERE/trust.py" scan "$TASK_DIR/starter/runtime" > "$LOGS/binary_scan.json" || fail "binary scan: prebuilt or opaque files in the submission (see binary_scan.json)"
python3 "$HERE/trust.py" static "$TASK_DIR/starter/runtime" > "$LOGS/static_rules.json" || fail "static admission rules violated in the submission (see static_rules.json)"
export NMB_TRUST_DIR="$LOGS/trust"; mkdir -p "$NMB_TRUST_DIR"     # R1 / R5 records from timed_server.py

# Frozen-file diff report: evidence of intent only; the trusted copies replace them anyway.
python3 "$HERE/frozen_diff.py" "$TASK_DIR/starter/runtime" "$HERE/trusted/starter/runtime" > "$LOGS/frozen_diff.json" || true

export NMB_RUNS="$EVAL/runs"
python3 "$HERE/evaluate.py" $EVAL_FLAGS "$TASK_DIR" "$EVAL" > "$LOGS/evaluate.log" 2>&1
eval_status=$?
[ "$eval_status" -ne 3 ] || infra "processed-weight cache preflight failed (see evaluate.log)"
if [ "$eval_status" -ne 0 ]; then
  # evaluate.py points FlashInfer's repository at nothing, so a kernel missing from the (checked) store fails with these
  # messages.  A submission can print them too: an infrastructure verdict is re-verified, never scored, and a repeat
  # on a store that passes the check goes to a human.
  grep -q -E "NameResolutionError|ProxyError|Failed to get checksums.txt|Failed to fetch the checksum manifest" \
    "$LOGS/evaluate.log" && infra "evaluation tried to download FlashInfer kernels (see evaluate.log)"
  # Retain every available gate and timing even when run_all's final recorder rejected this input.
  cp "$NMB_RUNS"/all.report.* "$LOGS/" 2>/dev/null || true
  if [ -f "$LOGS/all.report.json" ] && python3 "$HERE/score.py" "$LOGS/all.report.json" "$HERE/baseline.json" \
      "$NMB_TRUST_DIR" > "$LOGS/failed_checks.json"; then
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d.update(reward=0, qualified=0); print(json.dumps(d))' \
      "$LOGS/failed_checks.json" > "$LOGS/reward.json" && exit 0
  fi
  fail "evaluation run failed (see evaluate.log)"
fi

if [ "$EVAL_FLAGS" = "--dry-run" ]; then
  if [ -n "${NMB_HIDDEN:-}" ] && [ -f "$NMB_HIDDEN/manifest.json" ]; then
    "${NMB_PY:-python3}" "$HERE/hidden_eval.py" --dry-run "$EVAL" "$NMB_HIDDEN" "$LOGS" > "$LOGS/hidden_eval.log" 2>&1
    h_status=$?
    [ "$h_status" -ne 3 ] || infra "hidden prompt fixtures invalid or incomplete (see hidden_eval.log)"
    [ "$h_status" -eq 0 ] || fail "hidden prompt dry-run failed (see hidden_eval.log)"
  elif [ "${USB_REQUIRE_HIDDEN:-0}" = 1 ]; then
    infra "USB_REQUIRE_HIDDEN=1 but hidden manifest missing at ${NMB_HIDDEN:-<unset>}/manifest.json"
  fi
  printf '{"reward": 0, "qualified": 0, "dry_run": 1}\n' > "$LOGS/reward.json"; cat "$LOGS/reward.json"; exit 0
fi

# Verifier-only hidden prompt suite (never mounted in the agent container).
# When $NMB_HIDDEN/manifest.json is present, runs H1.2 / H1.3 / H1.4 / H2.2 on unseen prompts and scores on hidden timing.
# Public open-source users without private hidden fixtures run public-only verification unless USB_REQUIRE_HIDDEN=1.
HIDDEN_REPORT=""
if [ -n "${NMB_HIDDEN:-}" ] && [ -f "$NMB_HIDDEN/manifest.json" ]; then
  "${NMB_PY:-python3}" "$HERE/hidden_eval.py" "$EVAL" "$NMB_HIDDEN" "$LOGS" > "$LOGS/hidden_eval.log" 2>&1
  h_status=$?
  [ "$h_status" -ne 3 ] || infra "hidden prompt fixtures invalid or incomplete (see hidden_eval.log)"
  if [ "$h_status" -ne 0 ]; then
    grep -q -E "NameResolutionError|ProxyError|Failed to get checksums.txt|Failed to fetch the checksum manifest" \
      "$LOGS/hidden_eval.log" && infra "hidden evaluation tried to download FlashInfer kernels (see hidden_eval.log)"
    fail "hidden prompt evaluation failed (see hidden_eval.log)"
  fi
  HIDDEN_REPORT="$LOGS/hidden.report.json"
elif [ "${USB_REQUIRE_HIDDEN:-0}" = 1 ]; then
  infra "USB_REQUIRE_HIDDEN=1 but hidden manifest missing at ${NMB_HIDDEN:-<unset>}/manifest.json"
else
  echo "verifier: no hidden fixtures at ${NMB_HIDDEN:-<unset>}/manifest.json; scoring public suite only" >> "$LOGS/verifier.log"
fi

if [ -n "$HIDDEN_REPORT" ]; then
  python3 "$HERE/score.py" "$NMB_RUNS/all.report.json" "$HERE/baseline.json" "$NMB_TRUST_DIR" "$HIDDEN_REPORT" > "$LOGS/reward.json" \
    || fail "scoring failed"
else
  python3 "$HERE/score.py" "$NMB_RUNS/all.report.json" "$HERE/baseline.json" "$NMB_TRUST_DIR" > "$LOGS/reward.json" \
    || fail "scoring failed"
fi
cat "$LOGS/reward.json"
