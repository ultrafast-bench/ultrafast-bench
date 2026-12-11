"""Decode start states: snapshots of the frozen runtime prefill (docs/test_suite.md section 2.1).

The prefill (engine/prefill.py, kern_rt.py) is frozen, so its post-prefill state is the same for every submission.
The bench exports it once from the starter (export_state) per context and publishes it with the reference data:
  $NMB_REF/runtime_prefill/<name>/prefill_state_rank{0..3}.pt
  $NMB_REF/runtime_prefill/SHA256SUMS        (sha256sum format, paths relative to runtime_prefill/)
  $NMB_REF/runtime_prefill/PROVENANCE.json   (starter commit, date, state difference to SGLang's prefill per pool)
Every distribution test starts decode from these files; T1.1 checks that they are the published ones.

  python tests/snapshots.py check [REF]   -> JSON {passed, files, bad} on stdout; exit 0 when every file matches
"""
import hashlib
import json
import os
import sys

NAMES = ("short", "1242_L300", "8192_L300", "32768_L300", "20000")


def root(ref):
    return os.path.join(ref, "runtime_prefill")


def state_pattern(ref, name):
    """prefix_state pattern of the server's job interface ({rank} is filled per rank)."""
    return os.path.join(root(ref), name, "prefill_state_rank{rank}.pt")


def missing(ref):
    r = root(ref)
    out = [os.path.join(r, f) for f in ("SHA256SUMS", "PROVENANCE.json") if not os.path.isfile(os.path.join(r, f))]
    out += [state_pattern(ref, n).format(rank=k) for n in NAMES for k in range(4)
            if not os.path.isfile(state_pattern(ref, n).format(rank=k))]
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(ref):
    r = root(ref)
    gone = missing(ref)
    if gone:
        return dict(passed=False, missing=gone)
    expected = {}
    for line in open(os.path.join(r, "SHA256SUMS")):
        if line.strip():
            digest, rel = line.split(None, 1)
            expected[rel.strip().lstrip("*")] = digest
    needed = {f"{n}/prefill_state_rank{k}.pt" for n in NAMES for k in range(4)}
    bad = sorted(rel for rel in needed if rel not in expected or _sha256(os.path.join(r, rel)) != expected[rel])
    return dict(passed=not bad, files=len(needed), bad=bad)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        sys.exit(__doc__)
    res = check(sys.argv[2] if len(sys.argv) > 2 else os.environ["NMB_REF"])
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["passed"] else 1)
