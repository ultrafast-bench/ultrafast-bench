"""Reuse a passing check result for an identical source tree (run_all.sh and dev/fast_gate.sh).

    python tests/result_cache.py hash RUNTIME                     -> content hash of the tree
    python tests/result_cache.py lookup RUNS KIND HASH            -> path of a passing report, exit 1 if none
    python tests/result_cache.py record RUNS KIND HASH REPORT     -> remember REPORT as passing for HASH

The hash covers every file under starter/runtime (sources, kernels, tests, thresholds) except build outputs and
caches, plus the NMB_* environment knobs that can change results; a recorded result keeps its own copy of the
passing report (the original path may be overwritten by a later run) and is checked again on lookup.  The evaluator never reuses results (NMB_RESULT_REUSE=0).
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

SKIP_DIRS = {"build", "__pycache__", ".pytest_cache", "runs", "cache"}


# environment knobs that change results (paths of outputs / wrappers / the reuse switch itself do not)
ENV_SKIP = {"NMB_RUNS", "NMB_GPU_WRAPPER", "NMB_RESULT_REUSE", "NMB_HOME", "NMB_PY", "NMB_WCACHE", "NMB_EVAL_TMPDIR",
            "NMB_SERVER_LAUNCHER", "NMB_EVAL_RUNTIME"}


def tree_hash(root):
    root = Path(root)
    h = hashlib.sha256()
    for k in sorted(os.environ):
        if k.startswith("NMB_") and k not in ENV_SKIP:
            h.update(f"env {k}={os.environ[k]}\0".encode())
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or p.name.startswith("._") or p.suffix == ".pyc":
            continue
        if p.is_file():
            h.update(str(rel).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:20]


def passed(doc):
    """fast gate report: {"passed": bool, ...}; run_all report: {test: {"passed": bool}, ...} (all must pass)."""
    if "passed" in doc:
        return doc["passed"] is True
    tests = [v for v in doc.values() if isinstance(v, dict) and "passed" in v]
    return bool(tests) and all(v["passed"] is True for v in tests)


def _path(runs, kind, digest):
    return Path(runs) / "passed" / f"{kind}.{digest}.json"


def main():
    cmd = sys.argv[1]
    if cmd == "hash":
        print(tree_hash(sys.argv[2]))
        return 0
    runs, kind, digest = sys.argv[2:5]
    p = _path(runs, kind, digest)
    if cmd == "lookup":
        if os.environ.get("NMB_RESULT_REUSE", "1") == "0" or not p.exists():
            return 1
        rec = json.loads(p.read_text())
        rep = Path(rec.get("copy", ""))
        if rec.get("hash") != digest or not rep.exists() or not passed(json.loads(rep.read_text())):
            return 1
        print(rep)
        return 0
    if cmd == "record":
        src = Path(sys.argv[5]).resolve()
        doc = json.loads(src.read_text())
        if not passed(doc):
            raise SystemExit(f"{src} is not a passing report: not recorded")
        p.parent.mkdir(parents=True, exist_ok=True)
        copy = p.with_name(f"{kind}.{digest}.report.json")  # own copy: later runs may overwrite the original
        shutil.copyfile(src, copy)
        md = Path(str(src)[:-5] + ".md")
        if md.exists():
            shutil.copyfile(md, str(copy)[:-5] + ".md")
        p.write_text(json.dumps(dict(report=str(src), copy=str(copy), hash=digest, kind=kind, time=time.time())))
        return 0
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
