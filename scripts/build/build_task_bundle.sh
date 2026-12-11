#!/bin/bash
# Build the agent-facing task payload (/task in the Harbor environment) from an explicit include manifest, then leak-scan it (any hit fails the build):
#   bash scripts/build/build_task_bundle.sh [OUT_DIR]          (default dist/task)
# Layout: instruction.md, starter/runtime/, reference/{README.md,naivert_example/,sglang/}.  The SGLang reference data
# (reference_data/, tens of GB) is staged separately on the GPU host (see docs/data_bundle.md).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=${1:-$ROOT/dist/task}
NAIVERT=reference_code/naivert_example
SGLANG=reference_code/sglang_unfused_reference
NAIVERT_PIN=79d5704ac32ff5fa756e9fb3a76829c236444d86
SGLANG_PIN=e00930c5489053f26d86b179cee0d087f846acbb
# starter files shipped (tracked files only); everything else under starter/runtime is a build error until decided
INCLUDE='^starter/runtime/(frozen_files\.json|README\.md|BLOCKS\.md|TESTS\.md|env\.sh|run_all\.sh|run_tests\.sh|engine/[a-z_]+\.py|csrc/nmb_rt\.cu|tests/[a-z_0-9]+\.(py|sh)|tests/e2e_baseline\.json|tests/fp32ref/[a-z_0-9]+\.py|tests/thresholds\.json|tests/trust_limits\.json|notes/[a-z0-9_]+\.md|dev/README\.md|dev/[a-z_]+\.py)$'

rm -rf "$OUT"; mkdir -p "$OUT/reference"
TASK=tasks/dpsk-v41f-single-stream-decode
cp $TASK/instruction.md "$OUT/instruction.md"
other=$(git ls-files starter | grep -Ev "$INCLUDE" || true)
[ -z "$other" ] || { echo "BUILD FAIL: files under starter/ without an include / exclude decision:"; echo "$other"; exit 2; }
git ls-files starter/runtime | grep -E "$INCLUDE" | while read -r f; do
  mkdir -p "$OUT/$(dirname "$f")"; cp "$f" "$OUT/$f"; done
for pair in "$NAIVERT:$NAIVERT_PIN:naivert_example" "$SGLANG:$SGLANG_PIN:sglang"; do
  IFS=: read -r src pin dst <<< "$pair"
  [ -e "$src/.git" ] || { echo "BUILD FAIL: submodule $src not initialized; run: git submodule update --init --depth 1"; exit 2; }
  head=$(git -C "$src" rev-parse HEAD)
  [ "$head" = "$pin" ] || { echo "BUILD FAIL: $src at $head, pinned $pin"; exit 2; }
  [ -z "$(git -C "$src" status --porcelain)" ] || { echo "BUILD FAIL: $src has local changes"; exit 2; }
  mkdir -p "$OUT/reference/$dst"
  git -C "$src" archive HEAD | tar -x -C "$OUT/reference/$dst"
done
rm -f "$OUT/reference/naivert_example/EXPORT_SOURCE"  # names the private export commit; not needed
cp $TASK/environment/reference_README.md "$OUT/reference/README.md"
if [ -f "$ROOT/src/ultrafast_bench/packaging/leak_scan.py" ]; then
  PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python3 -m ultrafast_bench.packaging.leak_scan "$OUT"
fi
echo "BUNDLE OK $OUT ($(find "$OUT" -type f | wc -l | tr -d ' ') files)"
