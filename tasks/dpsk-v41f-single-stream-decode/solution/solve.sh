#!/bin/bash
# Oracle: the unmodified starter is a valid submission (it passes every check at speedup 1.0).
# Used to validate the task end to end (`harbor run -a oracle`) and to measure tests/baseline.json.
# TODO: an optional stronger oracle (a known fused solution) to show the task admits real speedups.
set -euo pipefail
test -f "${TASK_DIR:-/task}/starter/runtime/engine/blocks.py"
echo "oracle: starter left unchanged"
