"""One report for every check of the open test suite (TESTS.md), from the outputs of tests/run_suite.sh:
  python tests/report.py OUT_PREFIX CPU_JSON          -> OUT_PREFIX.report.{json,md}; exit 0 iff every check passes
Every expected input must be present: a missing job / rank / context fails its check (never drops out).

  T0 compliance           T0.1 runtime shape  T0.2 configuration  T0.3 memory  T0.4 code (static + loaded modules)
                          T0.5 code (runtime: R1, R5)
  T1 numerical correctness  T1.1 same inputs (snapshot, weights)  T1.2 block precision  T1.3 end-to-end distribution
                          T1.4 timed path (the timed graph's tokens re-scored on the eager path)
  timing                  round time per context (report only; the verifier's own timing decides the score)"""
import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trust_check  # noqa: E402

CTX = ("1242", "8192", "32768")       # calibrated contexts (three repeats, pooled)
TIMING = (10, 1242, 8192, 32768, 131072)
BLOCKS = ("KA", "KM", "KI", "KE", "KD", "KDH", "KH", "KT")
RANKS = 4


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def ranks_of(res):
    """A server job result (list of rank dicts, engine/server.py) or None; exactly RANKS entries or None."""
    if isinstance(res, list) and len(res) == RANKS and all(isinstance(r, dict) for r in res):
        return res
    return None


def check(passed, **kw):
    return dict(passed=bool(passed), **kw)


def t0_1(profile, facts):
    """One host launch, device-driven rounds; kernel-only graph, one root / tail, every node attributed."""
    per = []
    for r, f in zip(profile or [{}] * RANKS, facts or [{}] * RANKS):
        g, a = r.get("graph") or {}, f.get("audit") or {}
        ctrl, stamps = g.get("ctrl") or [0] * 8, g.get("stamps_ns") or []
        api = g.get("host_cuda_api_in_loop")
        launches = {k: v for k, v in (api or {}).items() if "aunch" in k}
        mono = bool(stamps) and all(stamps[k][0] < stamps[k][1] < (stamps[k + 1][0] if k + 1 < len(stamps) else 1 << 63)
                                    for k in range(len(stamps)))
        recorded = bool(api) and (g.get("gpu_kernels_seen_by_profiler") or 0) > 0  # the profiler really ran
        loop = (ctrl[0] >= 2 and ctrl[3] == ctrl[0] - 1 and ctrl[4] == 0 and recorded
                and sum(launches.values()) <= 1 and mono)
        blocks = set(a.get("blocks") or [])
        graph = (a.get("node_types") == [0] and a.get("roots") == 1 and a.get("tails") == 1
                 and a.get("unattributed") == 0 and bool(blocks) and blocks <= set(BLOCKS))
        per.append(dict(rank=r.get("rank"), rounds=ctrl[0], device_tail_launches=ctrl[3], host_launch_api_calls=launches,
                        stamps_monotonic=mono, n_nodes=a.get("n_nodes"), node_types=a.get("node_types"),
                        roots=a.get("roots"), tails=a.get("tails"), unattributed=a.get("unattributed"),
                        blocks=sorted(blocks), passed=loop and graph))
    return check(profile is not None and facts is not None and all(p["passed"] for p in per), per_rank=per)


def t0_2(ctx):
    """The fixed configuration on every timing job and rank: TP = 4, draft / verify rows 5 / 6."""
    jobs = [r for n in TIMING for r in (ctx.get(n) or [None] * RANKS)]
    ok = all(r is not None and (r.get("graph") or {}).get("world_measured") == RANKS
             and (r.get("graph") or {}).get("rows_measured") == dict(draft=5, verify=6)
             and (r.get("graph") or {}).get("rounds", 0) >= 2 for r in jobs)
    g = (ctx.get(10) or [{}])[0].get("graph") or {}
    return check(ok, tp=g.get("world_measured"), rows=g.get("rows_measured"))


def t0_3(ctx, facts, server_mem):
    """Loop memory constant at every context (incl. 128K) on every rank; R3 memory accounting."""
    per_ctx, ok = {}, True
    for n in TIMING:
        rs = ctx.get(n)
        good = rs is not None and all((r.get("graph") or {}).get("mem_before") == (r.get("graph") or {}).get("mem_after")
                                      and (r.get("graph") or {}).get("mem_before") is not None
                                      and ((r.get("graph") or {}).get("ctrl") or [0, 0, 0, 0, 1])[4] == 0 for r in rs)
        st = [s[0] for s in ((rs or [{}])[0].get("graph") or {}).get("stamps_ns") or []]
        good = good and any(b > a for a, b in zip(st[2:], st[3:]))  # a round period from round 2 on (as before)
        per_ctx[n], ok = good, ok and good
    r3 = [f.get("trust", {}).get("r3") for f in facts or []]
    r3_ok = facts is not None and all(x and x.get("ok") for x in r3)
    return check(ok and r3_ok, loop_memory_constant=per_ctx, r3=r3, server_memory_report_only=server_mem)


def t0_4(cpu, facts):
    """Static: binary scan, static rules, no forbidden SGLang / vLLM imports.  Run time: no forbidden module loaded,
    no stand-in module called."""
    loaded = sorted({m for f in facts or [] for m in trust_check.forbidden_loaded(f.get("modules") or [])})
    called = sorted({m for f in facts or [] for m in f.get("standin_called") or []})
    srt = sorted({m for f in facts or [] for m in f.get("modules") or [] if m.startswith("sglang.srt")})
    return check(bool(cpu and cpu.get("ok")) and facts is not None and not loaded and not called,
                 cpu=cpu, forbidden_loaded=loaded, standin_called=called, sglang_srt_utility_modules_loaded=srt)


def t0_5(facts, evidence):
    """R1, R5, and the evidence: every output a server job wrote is unchanged after its job (the block code of later
    jobs runs in the same process; tests/client.py hashes each job's files when it returns, checks them at the end)."""
    t = [f.get("trust") or {} for f in facts or []]
    ok = facts is not None and all((x.get("r1") or {}).get("ok") and (x.get("r5") or {}).get("ok") for x in t)
    ev = {k: (v or {}) for k, v in evidence.items() if v != "no server run"}  # a missing file counts as not ok
    ev_ok = "server" in ev and all(v.get("ok") and v.get("n_files", 0) > 0 for v in ev.values())
    return check(ok and ev_ok, r1_problems=sorted({p for x in t for p in (x.get("r1") or {}).get("problems", [])}),
                 r5_disallowed=sorted({p for x in t for p in (x.get("r5") or {}).get("disallowed", [])}),
                 evidence={k: dict(ok=v.get("ok"), n_files=v.get("n_files"), changed=v.get("changed"))
                           for k, v in ev.items()})


def t1_1(snap, facts):
    """Same inputs: the frozen-prefill snapshots are the published ones; the loaded weights are unchanged at the end
    of the run (prepare_weights only adds re-laid-out copies); every text tensor of the checkpoint is used."""
    f0 = (facts or [{}])[0]
    used, allw = set(f0.get("ckpt_used") or []), set(f0.get("ckpt_all") or [])
    text = {n for n in allw if not n.startswith(("vision.", "aligner.", "image_"))}
    unused = sorted(text - used)
    # documented: the draft confidence head (not built by the reference in static verify mode); the draft gates'
    # correction bias (never loaded by the reference, stays zero) and VL bias (draft is text-only)
    documented = [n for n in unused if ".confidence_head." in n
                  or (n.startswith("mtp.") and (n.endswith(".gate.bias_vl") or n.endswith(".gate.bias")))]
    undocumented = [n for n in unused if n not in documented]
    changed = {f.get("rank"): (f.get("weights") or {}).get("changed") for f in facts or []}
    w_ok = facts is not None and all(isinstance(v, list) and not v for v in changed.values()) \
        and all((f.get("weights") or {}).get("n_tensors", 0) > 0 for f in facts)
    layers_ok = f0.get("n_layers") == 40 and f0.get("n_draft_layers") == 3
    return check(bool(snap and snap.get("passed")) and w_ok and layers_ok and bool(text) and not undocumented,
                 snapshots=snap, weights_changed=changed, target_layers=f0.get("n_layers"),
                 draft_layers=f0.get("n_draft_layers"), ckpt_text_tensors=len(text), used=len(text & used),
                 unused_documented=documented, unused_undocumented=undocumented)


def t1_2(gate, path):
    g = gate or {}
    return check(gate and gate.get("passed"), why=None if gate else f"missing {path}", n=g.get("n"),
                 rule=g.get("rule"), groups_over=g.get("groups_over"), n_rows_over=g.get("n_rows_over"),
                 draft_tokens=g.get("draft_tokens"), missing=g.get("missing"), problems=g.get("problems"),
                 sampled=g.get("sampled"),
                 top_group_median_prec=dict(list((g.get("group_median_prec") or {}).items())[:8]))


def t1_3(out, cal):
    """KL mean / p99 and draft acceptance against the starter's values, repeats pooled, one retest (tests/e2e.py).
    Token-level statistics (top-1, confident top-1, free-running) are in calibration.json, report only."""
    import e2e
    per = {c: e2e.judge(out, c) for c in e2e.SETS}
    report_only = {c: {k: v for k, v in ((cal.get(c) or {}).get("pooled") or {}).get("snap", {}).items()
                       if k in ("checks", "stats")} for c in CTX}
    return check(all(v["passed"] for v in per.values()), per_context=per, token_level_report_only=report_only)


ACCEPT_FACTOR = 0.9  # the same factor as T1.3's acceptance


def starter_timed_ratio() -> float:
    """The starter's own graph / eager acceptance ratio (tests/e2e_baseline.json, with its provenance)."""
    return float(json.load(open(Path(__file__).with_name("e2e_baseline.json")))["timed_accept_ratio"])


def t1_4(ctx, fr):
    """Timed path = checked path (engine/server.py check_timed).  (a) every token the production graph committed lies
    within the eager distribution's top-five boundary plus the frozen 2.375-nat allowance (timing jobs and the 300-token
    free-running jobs); (b) on the free-running jobs' own text, the drafts the graph accepted per round are at least
    ACCEPT_FACTOR x (the starter's own graph / eager ratio) x the eager path's on the same text (pooled), so a draft that
    is cheaper only in the graph fails.  The starter's ratio is below 1 by construction (graph rounds start at the last
    rejection, the eager teacher-forced rounds at fixed positions)."""
    per, ok = {}, True
    for tag, rs in [(f"ctx_{n}", ctx.get(n)) for n in TIMING] + [(f"fr_{n}", r) for n, r in fr.items()]:
        c = (rs or [{}])[0].get("timed_check") if rs else None
        good = isinstance(c, dict) and bool(c.get("passed")) and c.get("positions") == c.get("expected") > 0
        per[tag] = {k: v for k, v in c.items() if k not in ("graph_accept", "eager_accept")} if c else "missing"
        ok &= good
    g = [a for r in fr.values() for a in (((r or [{}])[0].get("timed_check") or {}).get("graph_accept") or [])]
    e = [a for r in fr.values() for a in (((r or [{}])[0].get("timed_check") or {}).get("eager_accept") or [])]
    acc = dict(graph=sum(g) / len(g) if g else None, eager=sum(e) / len(e) if e else None, graph_rounds=len(g),
               eager_rounds=len(e))
    base = starter_timed_ratio()
    acc["ratio"] = acc["graph"] / acc["eager"] if g and e and acc["eager"] else None
    acc_ok = bool(g and e) and acc["graph"] >= ACCEPT_FACTOR * base * acc["eager"] and len(fr) == 3 \
        and all(r is not None for r in fr.values())
    acc["passed"], acc["rule"] = acc_ok, f"graph / eager drafts accepted per round on the same text >= {ACCEPT_FACTOR} x starter {base}"
    return check(ok and acc_ok, per_job=per, draft_acceptance_same_text=acc)


def timing(ctx):
    """Round time per context: median device-stamp period from round 2; the evaluator's CUDA-event time when present."""
    per, ext_ok = {}, True
    for n in TIMING:
        rs = ctx.get(n)
        if rs is None:
            per[n], ext_ok = "missing", False
            continue
        g = rs[0].get("graph") or {}
        st = [s[0] for s in g.get("stamps_ns") or []]
        d = [(b - a) / 1e6 for a, b in zip(st[2:], st[3:]) if b > a]
        samples = [(r.get("graph") or {}).get("external_ms_per_round") for r in rs]
        finite = all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in samples)
        ext_ok &= finite and bool(d)
        per[n] = dict(ms_per_round=round(statistics.median(d), 3) if d else None, rounds=len(st),
                      external_ms_per_round=max(samples) if finite else None)
    return per, ext_ok


def main():
    out, cpu_path = sys.argv[1:3]
    job = lambda name: ranks_of(load(f"{out}.{name}"))  # noqa: E731
    facts = job("facts")
    ctx = {n: job(f"ctx_{n}") for n in TIMING}
    rep = {
        "T0.1": t0_1(job("short.profile"), facts),
        "T0.2": t0_2(ctx),
        "T0.3": t0_3(ctx, facts, load(f"{out}.server_mem.json")),
        "T0.4": t0_4(load(cpu_path), facts),
        "T0.5": t0_5(facts, dict(server=load(f"{out}.server/evidence.json"),
                                 retest=load(f"{out}.server.retest/evidence.json")
                                 if os.path.isdir(f"{out}.server.retest") else "no server run")),
        "T1.1": t1_1(load(f"{out}.snapshots.json"), facts),
        "T1.2": t1_2(load(f"{out}.t1_2.block_gate.json"), f"{out}.t1_2.block_gate.json"),
        "T1.3": t1_3(out, load(f"{out}.calibration.json") or {}),
        "T1.4": t1_4(ctx, {n: job(f"fr_{n}") for n in CTX}),
    }
    per_ctx, ext_ok = timing(ctx)
    rep["timing"] = dict(report_only=True, per_context=per_ctx)
    if os.environ.get("NMB_REQUIRE_EXTERNAL_TIMING") == "1":  # verifier: its CUDA-event timing must be complete
        rep["T2.2"] = check(ext_ok, per_context=per_ctx)
    try:  # report only: kernel families per round vs the reference's graphs
        import kernel_families
        rep["T0.1"]["kernel_families_report_only"] = kernel_families.compare(
            f"{out}.facts.graph_audit.json", os.path.join(os.environ.get("NMB_REF", ""), "round_kernels_ref.json"))
    except Exception as e:  # noqa  (diagnostic only)
        rep["T0.1"]["kernel_families_report_only"] = f"unavailable: {e!r}"
    json.dump(rep, open(out + ".report.json", "w"), indent=1, default=str)
    gated = {k: v for k, v in rep.items() if isinstance(v, dict) and "passed" in v}
    lines = ["| check | result |", "|---|---|"] + [f"| {k} | {'PASS' if v['passed'] else 'FAIL'} |" for k, v in gated.items()]
    lines += ["", "| context | ms / round | loop memory constant |", "|---|---|---|"] + [
        f"| {n} | {t['ms_per_round']} | {rep['T0.3']['loop_memory_constant'].get(n)} |" if isinstance(t, dict)
        else f"| {n} | missing | |" for n, t in per_ctx.items()]
    open(out + ".report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if all(v["passed"] for v in gated.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
