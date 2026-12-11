"""In-graph profile: where the round time goes, per block and per kernel, inside the captured round graph.

    python dev/graph_profile.py --out runs/dev/gp1 --variants base=engine[,cand=../../work/cand1] \
        [--context 1242] [--rounds 6] [--cycles 1] [--select 'regex'] [--top 25]
    python dev/graph_profile.py --out runs/dev/gp1 --analyze-only          (re-read the trace, e.g. another --select)

Why: a kernel that is faster in a microbenchmark can be slower in the round (cold code, contention with
concurrent kernels, a later PDL trigger).  This tool measures every kernel node where it really runs.

How: the tool runs itself under Nsight Systems (`--cuda-graph-trace=node`).  For each visit of a variant (symmetric
order v1..vk, vk..v1, `--cycles` times) it captures a profiling copy of the round graph WITHOUT the device tail
relaunch, instantiated for host launch, and replays it `--rounds` times (one round per replay, synchronized) inside
an NVTX range.  (The profiler's node tracing hangs on graphs instantiated for device launch, such as the production
graph; within a round the graph is the same.)  The kernels of each round are split into blocks with the capture's block boundaries: a block ends
with a single join, so in start-time order all kernels of block i come before those of block i+1; the split is
checked against the graph's kernel names per block and the match rate is reported.

Report (OUT.md, OUT.json; slowest rank per round, median over rounds and visits):
  * round time and, per block family (KA / KM: mean per layer), the block's share of the round: end of its last
    kernel minus end of the previous block's last kernel (these add up to the round time);
  * the top kernels by time per round;
  * --select REGEX (kernel-range screen): total time per round of the matching kernels per variant, and the delta
    against the first variant separately for the forward and the reverse half of the visits.  A candidate passes the
    screen only if both halves agree in sign.  It does not replace dev/ab.py (round time) or run_all.sh.
Host-launched rounds start with a launch gap that the device-relaunched production loop does not have: compare
blocks and kernels, and use dev/ab.py for the round time itself.  All visits share one process: a variant that
launches kernels on extra streams eagerly slows the graphs of every later visit (BLOCKS.md); the report warns when a
variant's visits disagree, and such variants should be profiled in separate runs.  Launch through the GPU queue.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RT), str(RT / "dev"), str(RT / "tests")]


# --------------------------------------------------------------------------------------------- inside nsys
def worker(rank, args, port):
    import torch
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4)
    torch.cuda.set_device(rank)
    from ab import activate, context_start, load_variant, variant_namespaces
    from engine import rt
    from engine.engine import Engine, export_state
    variants = [(n, load_variant(n, s)) for n, s in args.variant_list]
    eng = Engine(rank, 4, args)
    eng.first_token = 1
    ns = variant_namespaces(eng, variants)
    first, _ = context_start(eng, args.context, args, export_state, dist)
    order = []
    for _ in range(args.cycles):
        order += variants + variants[::-1]
    layout = {}
    for visit, (name, mod) in enumerate(order):
        activate(eng, ns, name, mod)
        eng.release_activations()
        eng.reset(first)
        eng.run_eager(1)
        eng.reset(first)
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        dist.barrier()
        g = rt.capture_round(lambda rec: eng.rnd.run_round(eng.c, rec, relaunch=False), s)
        if name not in layout:
            att = rt.attribute_nodes(g.audit(), g.boundaries)
            blocks, names = [], defaultdict(list)
            for n in att["order"]:
                if n.get("type") == 0:  # kernel node
                    if not blocks or blocks[-1] != n["block"]:
                        blocks.append(n["block"])
                    names[n["block"]].append(n["name"])
            layout[name] = dict(blocks=[dict(block=b, n=len(names[b]), names=sorted(names[b])) for b in blocks],
                                n_kernels=sum(len(v) for v in names.values()), n_nodes=att["n_nodes"])
        eng.reset(first)
        torch.cuda.synchronize()
        dist.barrier()
        # replay through torch's own (host-launch) instantiation: Nsight Systems node tracing hangs on a graph
        # instantiated for device launch, whether or not it relaunches itself
        tg = g.graph
        if hasattr(tg, "instantiate"):
            tg.instantiate()
        torch.cuda.nvtx.range_push(f"gp|{name}|{visit}")
        with torch.cuda.stream(s):
            for _ in range(args.rounds):
                tg.replay()
                s.synchronize()
        torch.cuda.nvtx.range_pop()
        del g
        dist.barrier()
    if rank == 0:
        Path(args.out + ".layout.json").write_text(json.dumps(dict(layout=layout, order=[n for n, _ in order],
                                                                   rounds=args.rounds, context=args.context)))
    dist.barrier()
    dist.destroy_process_group()


def inner(a):
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(a, 29700 + os.getpid() % 150), nprocs=4)


# --------------------------------------------------------------------------------------------- analysis
def family(block):
    m = re.match(r"(KA|KM)(\d+)$", block or "")
    return m.group(1) if m else (block or "?")


def load_trace(db_path):
    con = sqlite3.connect(db_path)
    strings = dict(con.execute("SELECT id, value FROM StringIds"))
    cols = {r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    name_col = "mangledName" if "mangledName" in cols else "demangledName"
    kernels = [dict(start=s, end=e, dev=d, mangled=strings.get(m, ""), short=strings.get(sh, ""))
               for s, e, d, m, sh in con.execute(
                   f"SELECT start, end, deviceId, {name_col}, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")]
    ncols = {r[1] for r in con.execute("PRAGMA table_info(NVTX_EVENTS)")}
    text = "COALESCE(text, (SELECT value FROM StringIds WHERE id = textId))" if "textId" in ncols else "text"
    ranges = [dict(start=s, end=e, text=t) for s, e, t in con.execute(
        f"SELECT start, end, {text} FROM NVTX_EVENTS WHERE end IS NOT NULL") if t and t.startswith("gp|")]
    return kernels, ranges


def analyze(a):
    meta = json.loads(Path(a.out + ".layout.json").read_text())
    kernels, ranges = load_trace(a.out + ".sqlite")
    layout, rounds = meta["layout"], meta["rounds"]
    by_dev = defaultdict(list)
    for k in kernels:
        by_dev[k["dev"]].append(k)
    for v in by_dev.values():
        v.sort(key=lambda k: k["start"])
    sel = re.compile(a.select) if a.select else None
    # per (variant, visit, round): per-rank metrics
    rec = defaultdict(lambda: defaultdict(dict))  # (name, visit, r) -> rank -> metrics
    checks = defaultdict(lambda: [0, 0])
    errors = []
    seen_ranges = defaultdict(int)
    merged = {}  # every rank process emits the same range: one window per (variant, visit)
    for rg in ranges:
        w = merged.setdefault(rg["text"], dict(rg))
        w["start"], w["end"] = min(w["start"], rg["start"]), max(w["end"], rg["end"])
    for rg in merged.values():
        _, name, visit = rg["text"].split("|")
        visit = int(visit)
        lay = layout[name]
        n = lay["n_kernels"]
        # each rank process emits its own range; match it to the device whose kernels fall inside it
        for dev, ks in by_dev.items():
            inside = [k for k in ks if k["start"] >= rg["start"] and k["end"] <= rg["end"] + 1000]
            if not inside:
                continue
            seen_ranges[(name, visit, dev)] += 1
            if len(inside) != rounds * n:
                errors.append(f"{name} visit {visit} dev {dev}: {len(inside)} kernels, expected {rounds} x {n}")
                continue
            for r in range(rounds):
                chunk = inside[r * n:(r + 1) * n]
                pos, prev_end = 0, chunk[0]["start"]
                blocks = {}
                kern = defaultdict(float)
                for b in lay["blocks"]:
                    part = chunk[pos:pos + b["n"]]
                    pos += b["n"]
                    end = max(k["end"] for k in part)
                    blocks[b["block"]] = (end - prev_end) / 1e3
                    prev_end = max(prev_end, end)
                    ok = sorted(k["mangled"] for k in part) == b["names"]
                    checks[name][0] += ok
                    checks[name][1] += 1
                    for k in part:
                        kern[(family(b["block"]), k["short"] or k["mangled"][:60])] += (k["end"] - k["start"]) / 1e3
                m = dict(round=(prev_end - chunk[0]["start"]) / 1e3, blocks=blocks, kern=dict(kern))
                if sel:
                    m["select"] = sum((k["end"] - k["start"]) / 1e3 for k in chunk
                                      if sel.search(k["short"] or "") or sel.search(k["mangled"]))
                rec[(name, visit, r)][dev] = m
    names = list(dict.fromkeys(n for n in meta["order"]))
    order = meta["order"]
    half = len(order) // 2

    def slowest(key):  # per (name, visit, round): the slowest rank's metric
        out = defaultdict(list)
        for (name, visit, r), ranks in rec.items():
            if len(ranks) == 4:
                out[name].append((visit, r, max(key(m) for m in ranks.values())))
        return out

    rnd = slowest(lambda m: m["round"])
    summary = {}
    lines = [f"# graph profile (context {meta['context']}, {rounds} host-launched rounds per visit, "
             f"visits {' '.join(order)})", "",
             "Slowest rank per round, median over rounds and visits.  Host-launched rounds: compare blocks and "
             "kernels; round time itself with dev/ab.py.", ""]
    for name in names:
        summary[name] = dict(round_us=statistics.median(x for _, _, x in rnd[name]) if rnd[name] else None,
                             block_split_match=f"{checks[name][0]}/{checks[name][1]}",
                             n_kernels=layout[name]["n_kernels"])
    warn = []
    for name in names:
        per_visit = defaultdict(list)
        for visit, _r, x in rnd[name]:
            per_visit[visit].append(x)
        meds = [statistics.median(v) for v in per_visit.values()]
        if len(meds) > 1 and (max(meds) - min(meds)) / min(meds) > 0.02:
            warn.append(f"{name}: visits {', '.join(f'{m:.0f}' for m in meds)} us differ by "
                        f"{100 * (max(meds) - min(meds)) / min(meds):.1f}%")
    lines += ["| variant | round us | kernels | block split check |", "|---|---|---|---|"]
    lines += [f"| {n} | {summary[n]['round_us']:.1f} | {summary[n]['n_kernels']} | {summary[n]['block_split_match']} |"
              for n in names if summary[n]["round_us"] is not None]
    # block families
    fams = list(dict.fromkeys(family(b["block"]) for b in layout[names[0]]["blocks"]))
    fam_t = {}
    for name in names:
        per = defaultdict(list)
        for (nm, visit, r), ranks in rec.items():
            if nm != name or len(ranks) != 4:
                continue
            for f in fams:
                vals = []
                for m in ranks.values():
                    bs = [t for b, t in m["blocks"].items() if family(b) == f]
                    vals.append(sum(bs) / len(bs) if bs else 0.0)
                per[f].append(max(vals))
        fam_t[name] = {f: statistics.median(v) for f, v in per.items() if v}
    lines += ["", "Share of the round per block (us; KA / KM: per layer):", "",
              "| block | " + " | ".join(names) + (" | delta vs " + names[0] if len(names) > 1 else "") + " |",
              "|---|" + "---|" * (len(names) + (len(names) > 1))]
    for f in fams:
        row = [f"{fam_t[n].get(f, float('nan')):.1f}" for n in names]
        if len(names) > 1:
            row.append(" / ".join(f"{fam_t[n].get(f, 0) - fam_t[names[0]].get(f, 0):+.1f}" for n in names[1:]))
        lines.append(f"| {f} | " + " | ".join(row) + " |")
    # top kernels per variant
    top = {}
    for name in names:
        agg = defaultdict(list)
        for (nm, visit, r), ranks in rec.items():
            if nm == name and 0 in ranks:
                for k, t in ranks[0]["kern"].items():
                    agg[k].append(t)
        top[name] = sorted(((statistics.median(v), k) for k, v in agg.items()), reverse=True)[: a.top]
        lines += ["", f"Top kernels of {name} (rank 0, us per round summed over all instances):", "",
                  "| us / round | block | kernel |", "|---|---|---|"]
        lines += [f"| {t:.1f} | {k[0]} | `{k[1][:70]}` |" for t, k in top[name]]
    # kernel-range screen
    screen = None
    if sel:
        s_ = slowest(lambda m: m["select"])
        screen = {}
        lines += ["", f"Kernel-range screen `{a.select}` (us per round, slowest rank):", "",
                  "| variant | median | forward-half delta | reverse-half delta | both agree |", "|---|---|---|---|---|"]
        base = names[0]

        def med(name, lo, hi):
            v = [x for visit, _, x in s_[name] if lo <= visit < hi]
            return statistics.median(v) if v else float("nan")

        for name in names:
            fw = med(name, 0, half) - med(base, 0, half)
            rv = med(name, half, len(order)) - med(base, half, len(order))
            agree = name != base and ((fw < 0 and rv < 0) or (fw > 0 and rv > 0))
            screen[name] = dict(median=med(name, 0, len(order)), forward=fw, reverse=rv, agree=agree)
            lines.append(f"| {name} | {screen[name]['median']:.1f} | {fw:+.2f} | {rv:+.2f} | "
                         f"{'yes' if agree else ('-' if name == base else 'no')} |")
    if warn:
        lines += ["", "WARNING: one variant's visits disagree by more than 2%: a variant that launches kernels on extra "
                      "streams eagerly slows every later graph of the process (BLOCKS.md); profile such variants in "
                      "separate runs:", ""] + [f"- {w}" for w in warn]
    if errors:
        lines += ["", "Problems:", ""] + [f"- {e}" for e in errors[:20]]
    Path(a.out + ".json").write_text(json.dumps(dict(summary=summary, blocks=fam_t, screen=screen, errors=errors,
                                                     top={n: [(t, list(k)) for t, k in v] for n, v in top.items()}),
                                                indent=1))
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if errors else 0


# --------------------------------------------------------------------------------------------- entry
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--variants", default="base=engine", help="name=DIR,... as in dev/ab.py (first = baseline)")
    p.add_argument("--context", type=int, default=1242)
    p.add_argument("--rounds", type=int, default=6, help="host-launched rounds per visit")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--select", default="", help="regex over kernel names for the kernel-range screen")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--nsys", default=os.environ.get("NMB_NSYS", "nsys"))
    p.add_argument("--timeout", type=float, default=1800, help="give up on the profiled run after this many s")
    a = p.parse_args()
    a.out = str(Path(a.out).resolve())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    a.variant_list = [tuple(v.split("=", 1)) for v in a.variants.split(",")]
    a.max_ctx = max(2048, a.context + 512)
    a.budget, a.max_rounds = 64, max(80, a.rounds + 8)
    a.n_layers, a.trace_level, a.first_token, a.prefix_state = None, 0, 1, ""
    if a.inner:
        inner(a)
        return 0
    if not a.analyze_only:
        cmd = [a.nsys, "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--sample=none",
               "--cpuctxsw=none", "--force-overwrite=true", "-o", a.out + ".nsys",
               sys.executable, __file__, "--inner", "--out", a.out, "--variants", a.variants,
               "--context", str(a.context), "--rounds", str(a.rounds), "--cycles", str(a.cycles)]
        try:
            subprocess.run(cmd, check=True, timeout=a.timeout)
        except subprocess.TimeoutExpired:
            sys.exit(f"profile did not finish within {a.timeout:.0f} s (--timeout)")
        subprocess.run([a.nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", a.out + ".sqlite",
                        a.out + ".nsys.nsys-rep"], check=True)
    return analyze(a)


if __name__ == "__main__":
    sys.exit(main())
