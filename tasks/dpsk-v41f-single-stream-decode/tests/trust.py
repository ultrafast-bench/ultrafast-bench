"""Verifier trust checks (docs/test_suite.md §5.2 / §5.3).

The checks themselves (binary scan, static rules, R1, R3, R5) live in the starter's tests/trust_check.py and are
imported here from the TRUSTED copy (tests/trusted/starter/runtime/tests/), so the agent's local T9 and the verifier
apply identical rules.  Verifier-only: tree hash of the trusted copy against trusted_manifest.json.

  python trust.py scan RUNTIME_DIR                 binary / opaque-blob scan of the submitted tree (B.2)
  python trust.py static RUNTIME_DIR               static admission rules on the submitted editable sources
  python trust.py tree-hash DIR                    content hash of a tree (payload <-> tests/trusted check, B.2)
  python trust.py check-trusted TESTS_DIR          trusted copy still matches trusted_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_TRUSTED_TESTS = _HERE / "trusted" / "starter" / "runtime" / "tests"
sys.path.insert(0, str(_TRUSTED_TESTS))
try:  # absent only while scripts/build/build_harbor_task.sh is still creating the trusted copy (tree-hash needs no checks)
    from trust_check import (EVAL_RUNTIME, FROZEN, cpu_checks, default_allowed, r3_check, r3_measure,  # noqa: E402,F401
                             r5_check, runtime_allowed, scan, snapshot, static_rules, verify)
except ModuleNotFoundError:
    if not (len(sys.argv) > 1 and sys.argv[1] == "tree-hash"):
        raise
SKIP_DIRS = {"build", "__pycache__", ".git"}


def verify_timed(before, extra):
    return verify(before, runtime_root=EVAL_RUNTIME, extra=extra, module_files={
        "__main__": _HERE / "timed_server.py",
        "trust_check": _TRUSTED_TESTS / "trust_check.py",
    })

# ------------------------------------------------------------------------------------------------ tree hash (B.2)
def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or not p.is_file() or p.name.startswith("._"):
            continue
        h.update(str(rel).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def check_trusted(tests_dir: Path) -> dict:
    man = tests_dir / "trusted_manifest.json"
    if not man.exists():
        return dict(ok=False, why="trusted_manifest.json missing")
    m = json.loads(man.read_text())
    got = tree_hash(tests_dir / "trusted/starter/runtime")
    return dict(ok=got == m.get("trusted_tree_sha256") == m.get("payload_tree_sha256"), got=got, manifest=m)



def main():
    cmd, arg = sys.argv[1], Path(sys.argv[2])
    if cmd == "scan":
        r = scan(arg)
    elif cmd == "static":
        r = static_rules(arg)
    elif cmd == "tree-hash":
        print(tree_hash(arg))
        return
    elif cmd == "check-trusted":
        r = check_trusted(arg)
    else:
        sys.exit(__doc__)
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
