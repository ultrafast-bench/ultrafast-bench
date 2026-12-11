"""Persistent engine: device memory at every job boundary (allocated / reserved / free of every rank, from the
server's outbox).  Prints JSON; 'constant' is true iff allocated and reserved are identical at every job start and end
on every rank.   python tests/server_mem.py RUN_DIR"""
import glob
import json
import os
import sys

recs = [json.load(open(f)) for f in glob.glob(os.path.join(sys.argv[1], "outbox", "*.json"))]
recs = sorted((r for r in recs if r.get("ranks") and r["ranks"][0].get("mem_job_start")), key=lambda r: r["n_job"])
out = {}
for rank in range(4):
    a = {(m["allocated"], m["reserved"]) for r in recs for m in (r["ranks"][rank]["mem_job_start"], r["ranks"][rank]["mem_job_end"])}
    out[f"rank{rank}"] = dict(distinct_allocated_reserved=sorted(a))
ready = json.load(open(os.path.join(sys.argv[1], "READY")))
print(json.dumps(dict(n_jobs=len(recs), constant=all(len(v["distinct_allocated_reserved"]) == 1 for v in out.values()),
                      server_ready=ready, per_rank=out), indent=1))
