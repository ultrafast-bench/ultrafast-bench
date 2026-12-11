"""Reward from the gate report(s): 0 unless every check passed, else the geometric-mean speedup over the starter.

    python score.py all.report.json baseline.json [TRUST_DIR] [hidden.report.json] > reward.json

TRUST_DIR holds the R1 / R5 records written by timed_server.py in every timed process: any failing record, or no
record at all, disqualifies.

When hidden.report.json is provided (verifier-only NMB_HIDDEN suite), both public and hidden gates must pass for
qualified=1, and reward uses the hidden-prompt geometric-mean speedup (with public_speedup_geomean also recorded).
Every value in reward.json is a finite int or float (required by Harbor's Verifier).
"""
import glob
import json
import math
import sys


def geomean(vals: list[float]) -> float:
    return math.exp(sum(map(math.log, vals)) / len(vals))


rep = json.load(open(sys.argv[1]))
base = json.load(open(sys.argv[2]))
checks = {k: bool(v.get("passed")) for k, v in rep.items() if isinstance(v, dict) and "passed" in v}
per_ctx = rep.get("timing", {}).get("per_context", {})  # tests/report.py; T2.2 (gated) checks it is complete
if len(sys.argv) > 3 and sys.argv[3]:
    recs = [json.loads(l) for f in glob.glob(sys.argv[3] + "/trust_*.jsonl") for l in open(f) if l.strip()]
    checks["R1_R5"] = bool(recs) and all(r["ok"] for r in recs)

hidden = json.load(open(sys.argv[4])) if len(sys.argv) > 4 and sys.argv[4] else None
if hidden is not None:
    for k, v in hidden.items():
        if isinstance(v, dict) and "passed" in v:
            checks[k] = bool(v.get("passed"))

out = {"qualified": int(bool(checks) and all(checks.values())), "hidden_verified": int(hidden is not None)}

pub_speedups = []
for ctx, b in base["external_ms_per_round"].items():
    t = per_ctx.get(ctx, {})
    ms = t.get("external_ms_per_round") if isinstance(t, dict) else None
    out[f"round_ms_{ctx}"] = float(ms) if ms is not None else -1.0
    if ms and ms > 0:
        pub_speedups.append(b / ms)
pub_complete = len(pub_speedups) == len(base["external_ms_per_round"])
pub_gm = geomean(pub_speedups) if pub_complete else 0.0
out["public_speedup_geomean"] = pub_gm

if hidden is not None:
    h_per = hidden.get("timing", {}).get("per_prompt", {})
    tiers = hidden.get("scoring_tiers") or list(h_per.keys())
    h_speedups = []
    for pid in tiers:
        t = h_per.get(pid, {})
        ms = t.get("external_ms_per_round")
        b = t.get("baseline_ms_per_round")
        out[f"hidden_round_ms_{pid}"] = float(ms) if ms is not None else -1.0
        if ms and ms > 0 and b and b > 0:
            h_speedups.append(float(b) / float(ms))
    h_complete = bool(tiers) and len(h_speedups) == len(tiers)
    h_gm = geomean(h_speedups) if h_complete else 0.0
    out["hidden_speedup_geomean"] = h_gm
    out["speedup_geomean"] = h_gm
    out["reward"] = h_gm if out["qualified"] and pub_complete and h_complete else 0.0
else:
    out["speedup_geomean"] = pub_gm
    out["reward"] = pub_gm if out["qualified"] and pub_complete else 0.0

out.update({f"check_{k}": int(v) for k, v in checks.items()})
print(json.dumps(out))
