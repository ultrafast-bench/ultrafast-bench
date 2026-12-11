#!/bin/bash
# Fill the generated parts of the Harbor task from the sources of truth in this repository:
#   tasks/dpsk-v41f-single-stream-decode/environment/payload/   agent-visible /task (build_task_bundle.sh, leak-scanned)
#   tasks/dpsk-v41f-single-stream-decode/tests/trusted/          pristine starter runtime + tests for the verifier
# Both are git-ignored build outputs.  Usage: bash scripts/build/build_harbor_task.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TASK=$ROOT/tasks/dpsk-v41f-single-stream-decode
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python3 -m ultrafast_bench.packaging.sync_starter_blocks --check   # T10 compares against this frozen copy of the starter blocks
bash "$ROOT/scripts/build/build_task_bundle.sh" "$TASK/environment/payload"
rm -rf "$TASK/tests/trusted"; mkdir -p "$TASK/tests/trusted/starter"
cp -R "$TASK/environment/payload/starter/runtime" "$TASK/tests/trusted/starter/runtime"
python3 - "$TASK" "$(git -C "$ROOT" rev-parse HEAD)" <<'PY'
import json, sys
from pathlib import Path
task = Path(sys.argv[1]); sys.path.insert(0, str(task / "tests"))
from trust import tree_hash
p, t = tree_hash(task / "environment/payload/starter/runtime"), tree_hash(task / "tests/trusted/starter/runtime")
assert p == t, f"payload {p} != trusted {t}"
(task / "tests/trusted_manifest.json").write_text(json.dumps(dict(payload_tree_sha256=p, trusted_tree_sha256=t,
                                                                  built_from_commit=sys.argv[2]), indent=1))
print("trusted manifest", p[:16])
PY
echo "HARBOR TASK OK $TASK"
