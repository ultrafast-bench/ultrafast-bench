"""Fast gate (~10 minutes): the numerical and timing checks of run_all.sh on one repeat per context.

    cd starter/runtime && source env.sh && $NMB_PY dev/fast_gate.py [--out ../../runs/fg1] [--force]

One persistent engine (static state for 32K, no 128K) runs, for the short prompt and 1242 / 8192 / 32768:
  * one job that starts decode from the frozen-prefill snapshot (tests/snapshots.py), with the teacher-forced pass
    and the free-running decode (distribution checks with the official thresholds, one repeat instead of three,
    judged per job; run_all.sh pools the three repeats for KL p99 and acceptance);
  * the round time per context (own prefill, production graph) with T0.3's conditions (constant loop memory, no
    device launch error); no 131072.
Not covered: T0.1, T0.2, T0.4, T0.5, T1.1, T1.2 (structure, rows, code, weights, block precision), the 20000
diagnostic, the 131072 context
and the 2nd / 3rd repeats.  It is a filter for candidates between full checks, not a checkpoint: only a passing
run_all.sh makes a checkpoint.  The GPU part goes through $NMB_GPU_WRAPPER like run_all.sh.  A tree whose content hash
already passed the fast gate is not re-run (tests/result_cache.py; --force re-runs).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RT / "tests")]
CTX = {"10": "short", "1242": "1242_L300", "8192": "8192_L300", "32768": "32768_L300"}
SARGS = "--max-ctx 33280 --max-rounds 320 --traces logits --warm-lengths 16,1242,8192,32768"


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(shlex.quote, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), cwd=RT, **kw)


def jobs(out, ref):
    sys.path.insert(0, str(RT / "tests"))
    import snapshots
    js = []
    for ctx, name in CTX.items():  # one teacher-forced job per context, decode from the frozen-prefill snapshot
        rj = f"{ref}/ref_{name}.json"
        r = json.load(open(rj))
        b = len(r["output_ids"])
        common = dict(budget=b, max_rounds=b + 8, trace="logits", tf_ref=rj)
        js.append(dict(common, id=f"{name}.snap.r0", out=f"{out}.{name}.snap.r0",
                       start=dict(prefix_state=snapshots.state_pattern(ref, name), first_token=r["output_ids"][0])))
    for n in CTX:
        js.append(dict(id=f"ctx_{n}", out=f"{out}.ctx_{n}", budget=32, max_rounds=40,
                       start=dict(prompt_json=f"{ref}/prompt_{n}.json")))
    return js


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(os.environ.get("NMB_RUNS", str(RT.parents[1] / "runs")), "fast"))
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    py, ref, runs = os.environ.get("NMB_PY", sys.executable), os.environ["NMB_REF"], os.environ["NMB_RUNS"]
    out = str(Path(a.out).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    import result_cache
    tree = result_cache.tree_hash(RT)
    if not a.force:
        prev = sh([py, "tests/result_cache.py", "lookup", runs, "fast_gate", tree], capture_output=True, text=True)
        if prev.returncode == 0:
            path = prev.stdout.strip()
            print(f"REUSED: tree {tree} already passed the fast gate ({path}); --force re-runs")
            print(Path(path[:-5] + ".md").read_text() if Path(path[:-5] + ".md").exists() else "")
            return 0
    Path(out + ".jobs.json").write_text(json.dumps(jobs(out, ref)))
    run = out + ".server"
    wrapper = os.environ.get("NMB_GPU_WRAPPER", "")
    inner = "cd %s && bash tests/with_server.sh %s %s %s tests/client.py %s %s.jobs.json" % (
        RT, run, shlex.quote(SARGS), py, run, out)
    cmd = "%s bash -c %s" % (wrapper, shlex.quote(inner))
    if sh(cmd).returncode != 0:
        print("FAST GATE: suite failed")
        return 4
    # analysis (CPU)
    from checks import distribution_check, thresholds
    res, ok = {}, True
    for ctx, name in CTX.items():
        dump = f"{ref}/dump_{name}"
        o = f"{out}.{name}.snap.r0"
        sh([py, "tests/compare_lp.py", o, o + ".graph_trace_rank0.pt", o + ".tf_logits.pt",
            dump + "/trace_rank{rank}.pt", f"{ref}/ref_{name}.json", o + ".lp.json"],
           check=True, stdout=subprocess.DEVNULL)
        d = distribution_check(json.load(open(o + ".lp.json")), thresholds(ctx))
        timing = json.load(open(f"{out}.ctx_{ctx}"))
        ranks_t = timing if isinstance(timing, list) else [timing]
        g = ranks_t[0]["graph"]
        t4 = len(ranks_t) == 4 and all(r_["graph"]["mem_before"] == r_["graph"]["mem_after"]
                                       and r_["graph"]["ctrl"][4] == 0 for r_ in ranks_t)  # as tests/report.py T0.3
        stamps = [s_[0] for s_ in g["stamps_ns"]]
        dd = [(b_ - a_) / 1e6 for a_, b_ in zip(stamps[2:], stamps[3:]) if b_ > a_]
        res[ctx] = dict(dist=d["passed"], t4=t4, ms_per_round=round(statistics.median(dd), 3) if dd else None,
                        failed_checks=[k for k, v in d["checks"].items() if not v[2]])
        ok &= res[ctx]["dist"] and t4
    lines = ["# fast gate (one repeat per context, per-job rule; not a checkpoint: run_all.sh makes checkpoints)", "",
             f"tree {tree}: {'PASS' if ok else 'FAIL'}", "",
             "| context | TF / FR from snapshot (T1.3) | memory (T0.3) | ms / round | failed checks |", "|---|---|---|---|---|"]
    for ctx, r in res.items():
        lines.append(f"| {ctx} | {'PASS' if r['dist'] else 'FAIL'} | {'PASS' if r['t4'] else 'FAIL'} | "
                     f"{r['ms_per_round']} | {', '.join(r['failed_checks']) or '-'} |")
    Path(out + ".fast.json").write_text(json.dumps(dict(tree=tree, passed=ok, contexts=res), indent=1))
    Path(out + ".fast.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if ok:
        sh([py, "tests/result_cache.py", "record", runs, "fast_gate", tree, out + ".fast.json"], check=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
