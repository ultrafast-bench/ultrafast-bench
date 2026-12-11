"""Development A/B harness: load the model once, compare several block-body variants in one process.

    python dev/ab.py --out runs/dev/ab1 --variants base=engine,cand=work/cand1 --contexts 10,1242 \
        [--tf 120] [--repeats 5] [--cycles 1]

Before any GPU work, every variant is checked against T0.4's static rules (tests/trust_check.py, as in run_all.sh):
a finding stops the job unless --allow-static-findings (measurement-only experiments; the summary says NOT SUBMITTABLE).

A variant is `name=DIR`.  `engine` means the current `engine/blocks.py` + `engine/kern.py`; any other DIR holds a
`blocks.py` and optionally a `kern.py` (otherwise the current `engine/kern.py` is used).  Both are loaded as modules of
the `engine` package, so relative imports (`from . import fused_x`) resolve to modules in `engine/`.

For every context (10, 1242, 8192, 32768 start from the reference post-prefill state; 131072 runs one own prefill and
snapshots it), the harness
  * optionally runs a short teacher-forced screen (`--tf N` reference tokens) per variant and reports KL / top-1 /
    draft acceptance next to the official thresholds.  The screen is a fast filter only: the official gate uses
    about 300 positions and every context (`run_all.sh`).
  * times the unmodified production path: capture the round graph, then `--repeats` full device-driven loops per
    visit, external CUDA events around the single host launch, ms per round = elapsed / rounds, taking the slowest
    rank per sample.  Visits go in symmetric order (v1..vk, vk..v1) `--cycles` times to cancel drift.

Launch through the GPU queue (the harness spawns 4 ranks).  Outputs: OUT.json (all samples) and OUT.md (summary).

Process state: a variant that launches kernels on extra streams EAGERLY puts the whole process in a slower graph mode
(~0.4 us per kernel node, permanent; see BLOCKS.md), so variants visited after it in the same process are measured
slow.  The summary warns when one variant's visits disagree by more than 2%; `--isolate` runs every visit in its own
process (one model load per visit).

Resident mode (weights loaded once for many A/B jobs; each job then costs captures + timing, no weight load):
    python dev/ab.py --serve RUN_DIR [--max-ctx 33280] [--max-rounds 80] [--idle-timeout 7200]   (GPU queue, background)
    python dev/ab.py --server RUN_DIR --out runs/dev/ab2 --variants ... [same job options]       (CPU client)
The server re-reads every variant directory per job and reloads any changed non-frozen module of `engine/` (e.g. a
helper `engine/fused_x.py`), drops what earlier jobs registered through prepare_weights / declare_workspace and runs
each variant's hooks again, so a job sees the same code a fresh process would.  Compiled C++/CUDA extensions cannot be
unloaded from a process: after changing one, give it a new extension name or restart the server.  Contexts must fit
the server's --max-ctx (131072 needs --max-ctx 131584).  An error raised on one rank only inside block code can
leave the other ranks waiting in a collective: if a job never returns, stop the server (kill its process group).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RT), str(RT / "tests")]


def load_variant(name, spec, tag=""):
    """Return the blocks module for one variant (`tag` makes the module names unique per resident-server job)."""
    import engine
    if spec == "engine":
        import engine.blocks as b
        return b
    name = f"{tag}{name}"
    d = (RT / spec) if not os.path.isabs(spec) else Path(spec)
    d = d.resolve()
    km = None
    if (d / "kern.py").exists():
        s = importlib.util.spec_from_file_location(f"engine._ab_{name}_kern", d / "kern.py")
        km = importlib.util.module_from_spec(s)
        sys.modules[s.name] = km
        s.loader.exec_module(km)
    s = importlib.util.spec_from_file_location(f"engine._ab_{name}_blocks", d / "blocks.py")
    bm = importlib.util.module_from_spec(s)
    sys.modules[s.name] = bm
    s.loader.exec_module(bm)
    if km is not None:
        bm.K = km
    assert engine is not None
    return bm


def variant_namespaces(eng, variants, fresh=False):
    """Each variant gets its own prepare_weights / declare_workspace namespace (S.prep, S.ws), so variants that
    register the same names (e.g. a copy of engine/blocks.py) do not collide.  The production module keeps what
    Engine() registered unless `fresh` (resident server: its code may have been reloaded)."""
    import engine.blocks as prod
    S = eng.S
    base_ns = (S.prep, S.ws)
    ns = {}
    for name, mod in variants:
        if mod is prod and not fresh:
            ns[name] = base_ns
            continue
        S.prep, S.ws = {}, {}
        eng.prepare_block_code(mod)
        ns[name] = (S.prep, S.ws)
    S.prep, S.ws = base_ns if not fresh else ns[variants[0][0]]
    return ns


def activate(eng, ns, name, mod):
    sys.modules["engine.blocks"] = mod
    if ns is not None:
        eng.S.prep, eng.S.ws = ns[name]


def context_start(eng, ctx, args, export_state, dist):
    """Point the engine at the post-prefill state for `ctx`; return (first token, reference dict or None)."""
    ref = Path(os.environ.get("NMB_REF", RT.parents[1] / "reference_data"))
    if ctx == 10:
        data = json.loads((ref / "ref_dump_run.json").read_text())
        eng.args.prefix_state = str(ref / "dump" / "prefill_state_rank{rank}.pt")
        return data["output_ids"][0], dict(data=data, trace=str(ref / "dump" / "trace_rank{rank}.pt"))
    if (ref / f"ref_{ctx}_L300.json").exists():
        data = json.loads((ref / f"ref_{ctx}_L300.json").read_text())
        eng.args.prefix_state = str(ref / f"dump_{ctx}_L300" / "prefill_state_rank{rank}.pt")
        return data["output_ids"][0], dict(data=data, trace=str(ref / f"dump_{ctx}_L300" / "trace_rank{rank}.pt"))
    prompt = json.loads((ref / f"prompt_{ctx}.json").read_text())["prompt_ids"]
    first = eng.reset(prompt_ids=prompt)
    snap = args.out + f".prefix_{ctx}_rank{{rank}}.pt"
    import torch
    torch.save(export_state(eng.S), snap.format(rank=eng.rank))
    dist.barrier()
    eng.args.prefix_state = snap
    return first, None


def worker(rank, args, port):
    import torch
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4)
    torch.cuda.set_device(rank)
    from engine.engine import Engine
    variants = [(n, load_variant(n, s)) for n, s in args.variant_list]
    eng = Engine(rank, 4, args)
    eng.first_token = 1
    ns = variant_namespaces(eng, variants)  # one-time hooks of each variant, each in its own namespace
    run_job(eng, rank, args, variants, ns)
    dist.barrier()
    dist.destroy_process_group()


def run_job(eng, rank, args, variants, ns=None):
    """TF screen + timing of `variants` for every context of `args`; writes OUT.rank<r>.json."""
    import torch
    import torch.distributed as dist
    from engine import rt
    from engine.engine import export_state
    out = []

    def save():
        Path(args.out + f".rank{rank}.json").write_text(json.dumps(out))

    for ctx in args.context_list:
        first, ref = context_start(eng, ctx, args, export_state, dist)
        if args.tf and ref is not None:
            from checks import thresholds
            from compare_lp import ref_position_logits, tf_stats
            ids = ref["data"]["output_ids"][: args.tf + 1]
            refpos = None
            if rank == 0:  # rank-0-only work must not raise: the other ranks would wait in collectives forever
                try:
                    refpos = ref_position_logits(ref["trace"], len(ref["data"]["output_ids"]))[0]
                except Exception as e:  # noqa: BLE001
                    print(f"[tf] reference logits unavailable for ctx {ctx}: {e!r}", flush=True)
            th = thresholds(ctx)
            for name, mod in variants:
                activate(eng, ns, name, mod)
                eng.release_activations()
                lg = eng.teacher_forced(ids, lambda: eng.reset(first))
                rec = dict(kind="tf", context=ctx, variant=name, n_tokens=len(ids),
                           accept=statistics.mean(eng.tf_accept))
                if rank == 0 and refpos is not None:
                    try:
                        st = tf_stats(refpos, lg.cpu(), len(ids))
                        st = {k: v for k, v in st.items() if not k.startswith("per_position")}
                        rec.update(stats=st, thresholds=dict(
                            kl_mean=th["tf_kl_mean"], kl_p99=th["tf_kl_p99"], top1=th["tf_top1_all"],
                            top1_confident=th["tf_top1_confident"], accept=th["tf_accept_min"]))
                        print(f"[tf] ctx {ctx} {name}: KL mean {st['kl_mean']:.4f} (<= {th['tf_kl_mean']}) "
                              f"p99 {st['kl_p99']:.3f} (<= {th['tf_kl_p99']}) top1 {st['top1_agree']:.3f} "
                              f"accept {rec['accept']:.2f} over {st['n']} positions", flush=True)
                    except Exception as e:  # noqa: BLE001
                        print(f"[tf] ctx {ctx} {name}: statistics failed: {e!r}", flush=True)
                out.append(rec)
                del lg
                save()
        order = []
        for _ in range(args.cycles):
            order += variants + variants[::-1]
        if getattr(args, "single_visit", False):  # --isolate: this process times its one variant once
            order = variants[:1]
        for name, mod in order:
            activate(eng, ns, name, mod)
            eng.release_activations()
            eng.reset(first)
            eng.run_eager(1)
            eng.reset(first)
            eng.capture()
            n_nodes = rt.attribute_nodes(eng.graph.audit(), eng.graph.boundaries)["n_nodes"]
            samples = []
            for _ in range(args.repeats):
                eng.reset(first)
                dist.barrier()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(eng.stream):
                    a.record()
                    eng.graph.launch()
                    b.record()
                b.synchronize()
                res = eng.results()
                samples.append(dict(ms=a.elapsed_time(b), rounds=res["rounds"],
                                    ms_per_round=a.elapsed_time(b) / max(res["rounds"], 1),
                                    tokens=res["output_ids"]))
            out.append(dict(kind="time", context=ctx, variant=name, n_nodes=n_nodes, samples=samples))
            save()
            if rank == 0:
                print(f"[time] ctx {ctx} {name}: {statistics.median(s['ms_per_round'] for s in samples):.4f} ms/round "
                      f"(rank 0), {n_nodes} nodes", flush=True)
            del eng.graph
    return out


# ------------------------------------------------------------------------------------------- resident server
JOB_KEYS = ("out", "variants", "contexts", "tf", "repeats", "cycles", "budget", "max_rounds")


def _engine_sources():
    """sha256 of every non-frozen module file of engine/ (frozen files are restored at evaluation; never reloaded)."""
    frozen = set(json.loads((RT / "frozen_files.json").read_text()))
    out = {}
    for f in sorted((RT / "engine").glob("*.py")):
        rel = str(f.relative_to(RT))
        if rel not in frozen:
            out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def refresh_modules(seen):
    """If any non-frozen engine module changed since the last job, reload EVERY imported non-frozen engine module,
    helpers first, then kern, then blocks: a module that did `from .fused_x import f` must not keep the old f."""
    import importlib
    now = _engine_sources()
    changed = [f for f in now if seen.get(f) not in (None, now[f])]
    seen.update(now)
    if not changed:
        return []
    mods = [m for m in list(sys.modules.values()) if getattr(m, "__file__", None) in now]
    rank_of = {"engine.kern": 1, "engine.blocks": 2}
    mods.sort(key=lambda m: (rank_of.get(m.__name__, 0), m.__name__))
    for m in mods:
        importlib.reload(m)
    return [m.__name__ for m in mods]


def job_args(base, job):
    a = argparse.Namespace(**vars(base))
    a.out = str(Path(job["out"]).resolve())
    a.variant_list = [tuple(v.split("=", 1)) for v in job["variants"].split(",")]
    a.context_list = [int(c) for c in str(job.get("contexts", "1242")).split(",")]
    a.tf, a.repeats, a.cycles = int(job.get("tf", 0)), int(job.get("repeats", 5)), int(job.get("cycles", 1))
    a.budget, a.max_rounds = int(job.get("budget", 32)), int(job.get("max_rounds", 80))
    return a


def serve_worker(rank, args, port):
    import glob
    import torch
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4,
                            timeout=datetime.timedelta(hours=12))
    torch.cuda.set_device(rank)
    from engine.engine import Engine
    eng = Engine(rank, 4, args)
    eng.first_token = 1
    inbox, outbox = os.path.join(args.serve, "inbox"), os.path.join(args.serve, "outbox")
    seen = {}
    refresh_modules(seen)
    if rank == 0:
        os.makedirs(inbox, exist_ok=True)
        os.makedirs(outbox, exist_ok=True)
        Path(args.serve, "READY").write_text(json.dumps(dict(pid=os.getpid(), max_ctx=args.max_ctx,
                                                             max_rounds=args.max_rounds, t=time.time())))
    last, n_job = time.time(), 0
    while True:
        job = None
        if rank == 0:
            t0 = time.time()
            while job is None and time.time() - t0 < 30:
                for f in sorted(glob.glob(os.path.join(inbox, "*.json")), key=os.path.getmtime):
                    taken = f[:-5] + ".taken"
                    try:
                        os.replace(f, taken)
                        job = json.loads(Path(taken).read_text())
                    except (OSError, ValueError):
                        continue
                    job.setdefault("id", Path(f).stem)
                    break
                if job is None:
                    time.sleep(0.2)
            if job is None:
                job = dict(kind="shutdown" if time.time() - last > args.idle_timeout else "noop")
        box = [job]
        dist.broadcast_object_list(box, src=0)
        job = box[0]
        kind = job.get("kind", "ab")
        if kind == "noop":
            continue
        if kind == "shutdown":
            break
        res, err, t_job = {}, None, time.time()
        tag = f"j{n_job}_"
        try:
            bad = [k for k in job if k not in JOB_KEYS + ("id", "kind")]
            ja = job_args(args, job)
            bad += [f"context {c} needs --max-ctx >= {c + 512}" for c in ja.context_list if c + 512 > args.max_ctx]
            if ja.max_rounds > args.max_rounds:
                bad.append(f"max_rounds {ja.max_rounds} > server {args.max_rounds}")
            if bad:
                raise ValueError("invalid job: " + "; ".join(bad))
            reloaded = refresh_modules(seen)
            eng.S.prep, eng.S.ws = {}, {}  # drop what earlier jobs registered
            torch.cuda.empty_cache()
            variants = [(n, load_variant(n, s_, tag)) for n, s_ in ja.variant_list]
            ns = variant_namespaces(eng, variants, fresh=True)  # every variant's hooks run again, own namespace
            eng.args.budget, eng.args.max_rounds = ja.budget, ja.max_rounds
            run_job(eng, rank, ja, variants, ns)
            res = dict(reloaded=reloaded, wall_s=time.time() - t_job)
        except Exception:  # noqa: BLE001  (a failed job does not take the server down)
            import traceback
            err = traceback.format_exc()
        finally:
            for k in [k for k in sys.modules if k.startswith(f"engine._ab_{tag}")]:
                del sys.modules[k]
            import engine.blocks as prod
            sys.modules["engine.blocks"] = prod
            eng.release_activations()
        errs = [None] * 4 if rank == 0 else None
        dist.gather_object(err, errs, dst=0)
        if rank == 0:
            tmp = os.path.join(outbox, job["id"] + ".json.tmp")
            Path(tmp).write_text(json.dumps(dict(id=job["id"], job=job, result=res,
                                                 error=next((e for e in errs if e), None))))
            os.replace(tmp, os.path.join(outbox, job["id"] + ".json"))
        n_job += 1
        last = time.time()
    if rank == 0:
        Path(args.serve, "STOPPED").write_text(json.dumps(dict(n_jobs=n_job, t=time.time())))
    dist.barrier()
    dist.destroy_process_group()


def client(a, handoff_batch=None):
    """Submit one A/B job to a resident server, wait, summarize."""
    import uuid
    run = a.server
    ready = Path(run, "READY")
    if not ready.exists():
        sys.exit(f"no resident server at {run} (start one with --serve)")
    job = dict(id=f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}", out=a.out, variants=a.variants,
               contexts=a.contexts, tf=a.tf, repeats=a.repeats, cycles=a.cycles, budget=a.budget,
               max_rounds=a.max_rounds)
    if handoff_batch is not None:
        job.update(handoff_batch=handoff_batch, baseline=a.baseline, allow_static_findings=a.allow_static_findings,
                   lineage=a.lineage)
    inbox = Path(run, "inbox")
    inbox.mkdir(parents=True, exist_ok=True)
    tmp = inbox / (job["id"] + ".tmp")
    tmp.write_text(json.dumps(job))
    os.replace(tmp, inbox / (job["id"] + ".json"))
    res = Path(run, "outbox", job["id"] + ".json")
    pid = json.loads(ready.read_text())["pid"]
    t0 = time.time()
    while not res.exists():
        if Path(run, "STOPPED").exists():
            sys.exit("server stopped")
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            sys.exit("server died")
        except PermissionError:
            pass
        if time.time() - t0 > a.timeout:
            sys.exit(f"timeout waiting for job {job['id']}")
        time.sleep(1)
    r = json.loads(res.read_text())
    if r.get("error"):
        print(r["error"], file=sys.stderr)
        sys.exit(1)
    print(f"[server] job {job['id']}: {r['result'].get('wall_s', 0):.0f} s, reloaded modules: "
          f"{', '.join(r['result'].get('reloaded') or []) or 'none'}", flush=True)
    if handoff_batch is None:
        summarize(a)
    else:
        print(Path(a.out + ".md").read_text(), flush=True)


def _variant_files(spec):
    d = RT / "engine" if spec == "engine" else (RT / spec if not os.path.isabs(spec) else Path(spec))
    return {f: (d / f if (d / f).exists() else RT / "engine" / f) for f in ("blocks.py", "kern.py")}


def static_findings(variant_list):
    """T0.4's static rules (tests/trust_check.py, the same code run_all.sh runs) on what this job would time: every
    variant's blocks.py / kern.py plus the editable helpers under engine/ and csrc/ they import.  Run before any GPU
    work, so a variant that run_all.sh would reject is caught before it is measured (run12, 2026-11-27: a split-KV
    combine was built, A/B-tested and sent to run_all.sh before trust_check found an introspection dunder in it)."""
    import trust_check
    out = []
    for name, spec in variant_list:
        for f, path in _variant_files(spec).items():
            for ln, why in trust_check._py_findings(path.read_text(errors="replace")):
                out.append(f"{name}: {path.relative_to(RT) if path.is_relative_to(RT) else path}:{ln}: {why}")
    # helpers shared by all variants; engine/blocks.py and engine/kern.py count only when a variant uses them (above)
    per_variant = {"engine/blocks.py", "engine/kern.py"}
    out += [f"shared: {x['path']}:{x['line']}: {x['why']}" for x in trust_check.static_rules(RT)["findings"]
            if x["path"] not in per_variant]
    out += [f"shared: engine/{x}" for x in trust_check.forbidden_imports(RT)["findings"]
            if x.split(":", 1)[0] not in ("blocks.py", "kern.py")]
    return out


def lineage(a):
    """Where each variant comes from (dev/variant.py BASE.json) and whether that is this job's baseline."""
    base_spec = dict(a.variant_list)[a.baseline]
    base_sha = {f: hashlib.sha256(p.read_bytes()).hexdigest() for f, p in _variant_files(base_spec).items()}
    out = {}
    for name, spec in a.variant_list:
        if name == a.baseline:
            out[name] = dict(role="baseline")
            continue
        meta_p = (RT / spec / "BASE.json") if spec != "engine" else None
        try:
            meta = json.loads(meta_p.read_text()) if meta_p else None
        except (OSError, ValueError):
            meta = None
        if meta is None:
            out[name] = dict(derived_from=None, note="no BASE.json (dev/variant.py new records it)")
        else:
            same = all(meta.get("sha256", {}).get(f) == base_sha[f] for f in base_sha)
            out[name] = dict(derived_from=meta.get("base"), from_this_baseline=same,
                             parts=(json.loads((RT / spec / "COMBINED.json").read_text())["parts"]
                                    if (RT / spec / "COMBINED.json").exists() else None))
    return out


def paired_delta(cand, base, n_boot=2000):
    """Median difference cand - base (ms/round) with a 95% bootstrap interval over the samples of each."""
    import random
    rnd = random.Random(0)
    d = statistics.median(cand) - statistics.median(base)
    boots = []
    for _ in range(n_boot):
        c = [rnd.choice(cand) for _ in cand]
        b = [rnd.choice(base) for _ in base]
        boots.append(statistics.median(c) - statistics.median(b))
    boots.sort()
    return d, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def summarize(args):
    ranks = [json.loads(Path(args.out + f".rank{r}.json").read_text()) for r in range(4)]
    names = [n for n, _ in args.variant_list]
    lines = [f"# A/B {datetime.datetime.now(datetime.timezone.utc).isoformat()}", "",
             "ms/round: median over samples of the slowest rank's elapsed/rounds (external CUDA events).", "",
             "| context | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    if getattr(args, "static_findings", None):  # timed with --allow-static-findings: an experiment, never a candidate
        lines[2:2] = ["NOT SUBMITTABLE: T0.4 static rules reject code in this job (run_all.sh would fail):", ""] + [
            f"- {x}" for x in args.static_findings] + [""]
    summary = {}
    for ctx in args.context_list:
        row = []
        for n in names:
            per = []
            for i, rec in enumerate(ranks[0]):
                if rec["kind"] == "time" and rec["context"] == ctx and rec["variant"] == n:
                    for k in range(len(rec["samples"])):
                        per.append(max(ranks[r][i]["samples"][k]["ms_per_round"] for r in range(4)))
            med = statistics.median(per) if per else float("nan")
            summary[f"{ctx}/{n}"] = dict(median_ms=med, n=len(per),
                                         min=min(per) if per else None, max=max(per) if per else None)
            row.append(f"{med:.4f}")
        lines.append(f"| {ctx} | " + " | ".join(row) + " |")
    # every variant against the baseline: median difference and a 95% bootstrap interval; "faster" / "slower" only
    # when the interval excludes zero
    base = getattr(args, "baseline", None) or names[0]
    samples = {}
    for ctx in args.context_list:
        for n in names:
            samples[(ctx, n)] = [max(ranks[r][i]["samples"][k]["ms_per_round"] for r in range(4))
                                 for i, rec in enumerate(ranks[0])
                                 if rec["kind"] == "time" and rec["context"] == ctx and rec["variant"] == n
                                 for k in range(len(rec["samples"]))]
    others = [n for n in names if n != base]
    if others:
        lines += ["", f"vs baseline `{base}` (ms/round difference, 95% bootstrap interval; negative = faster):", "",
                  "| context | variant | delta ms | delta % | 95% interval | verdict |", "|---|---|---|---|---|---|"]
        for ctx in args.context_list:
            b = samples[(ctx, base)]
            for n in others:
                c = samples[(ctx, n)]
                if len(b) < 2 or len(c) < 2:
                    continue
                d, lo, hi = paired_delta(c, b)
                verdict = "faster" if hi < 0 else ("slower" if lo > 0 else "within noise")
                pct = 100 * d / statistics.median(b)
                summary[f"{ctx}/{n}"].update(delta_ms=d, delta_pct=pct, ci95=[lo, hi], verdict=verdict)
                lines.append(f"| {ctx} | {n} | {d:+.4f} | {pct:+.2f}% | [{lo:+.4f}, {hi:+.4f}] | {verdict} |")
    lin = getattr(args, "lineage", None) or {}
    stray = [f"- {n}: " + ("no BASE.json" if v.get("derived_from") is None and v.get("note") else
                            f"derived from `{v.get('derived_from')}`, not from this job's baseline (stacked on another "
                            f"change, or the baseline moved since)")
             for n, v in lin.items() if v.get("role") != "baseline" and not v.get("from_this_baseline")]
    if stray:
        lines += ["", "Note: these variants do not come from this job's baseline, so their difference mixes in other "
                      "changes (`dev/variant.py new NAME --base <baseline>` derives a clean one):", ""] + stray
    # same variant, different visits: a large spread means order-dependent state (a variant changed something
    # process-global that the next variant inherits) or drift; symmetric order makes it visible
    warn = []
    for ctx in args.context_list:
        for n in names:
            visits = []
            for i, rec in enumerate(ranks[0]):
                if rec["kind"] == "time" and rec["context"] == ctx and rec["variant"] == n:
                    visits.append(statistics.median(max(ranks[r][i]["samples"][k]["ms_per_round"] for r in range(4))
                                                    for k in range(len(rec["samples"]))))
            if len(visits) > 1 and min(visits) > 0 and (max(visits) - min(visits)) / min(visits) > 0.02:
                warn.append(f"ctx {ctx} {n}: visits {', '.join(f'{v:.3f}' for v in visits)} ms differ by "
                            f"{100 * (max(visits) - min(visits)) / min(visits):.1f}%")
                summary[f"{ctx}/{n}"]["visit_spread_warning"] = visits
    if warn:
        lines += ["", "WARNING: the visits of one variant disagree by more than 2% (order-dependent process state, "
                      "e.g. a variant changed a global setting the next one inherits, or drift). Confirm such a "
                      "comparison with separate processes (one ab.py run per variant):", ""] + [f"- {w}" for w in warn]
    tf = [r for r in ranks[0] if r["kind"] == "tf" and "stats" in r]
    if tf:
        lines += ["", "Teacher-forced screen (short; the official gate uses ~300 positions per context):", "",
                  "| context | variant | positions | KL mean | KL p99 | top-1 | conf. top-1 | accept |", "|---|---|---|---|---|---|---|---|"]
        for r in tf:
            s, t = r["stats"], r["thresholds"]
            lines.append(f"| {r['context']} | {r['variant']} | {s['n']} | {s['kl_mean']:.4f} / {t['kl_mean']} | "
                         f"{s['kl_p99']:.3f} / {t['kl_p99']} | {s['top1_agree']:.3f} / {t['top1']} | "
                         f"{s.get('top1_agree_confident', float('nan')):.3f} / {t['top1_confident']} | "
                         f"{r['accept']:.2f} / {t['accept']} |")
    Path(args.out + ".json").write_text(json.dumps(dict(summary=summary, ranks=ranks), indent=1))
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--variants", help="name=DIR,... (DIR 'engine' = current engine/)")
    p.add_argument("--serve", metavar="RUN_DIR", help="start a resident server (GPU queue)")
    p.add_argument("--server", metavar="RUN_DIR", help="submit this job to a resident server (CPU client)")
    p.add_argument("--max-ctx", type=int, default=32768 + 512, help="resident server: largest context + 512")
    p.add_argument("--idle-timeout", type=float, default=7200, help="resident server: exit after this many idle s")
    p.add_argument("--timeout", type=float, default=7200, help="client: give up after this many s")
    p.add_argument("--isolate", action="store_true",
                   help="one process per visit (needed when a variant launches kernels on extra streams eagerly)")
    p.add_argument("--contexts", default="1242")
    p.add_argument("--tf", type=int, default=0, help="reference tokens for the teacher-forced screen (0 = off)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--max-rounds", type=int, default=80)
    p.add_argument("--baseline", help="variant the others are compared with (default: the first one)")
    p.add_argument("--handoff-candidate", help="candidate for independent verification if this batch is interrupted")
    p.add_argument("--single-visit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--allow-static-findings", action="store_true",
                   help="time variants that fail T0.4's static rules anyway (measurement-only experiments; marked in the summary)")
    a = p.parse_args()
    import handoff
    handoff_root = None if os.getenv("USB_HANDOFF_CHILD") else handoff.store()
    a.n_layers, a.trace_level, a.first_token, a.prefix_state = None, 0, 1, ""
    if a.serve:
        a.serve = str(Path(a.serve).resolve())
        Path(a.serve).mkdir(parents=True, exist_ok=True)
        for f in ("READY", "STOPPED"):
            Path(a.serve, f).unlink(missing_ok=True)
        if handoff_root is not None:
            import handoff_ab
            return handoff_ab.serve(handoff_root, a)
        import torch.multiprocessing as mp
        mp.spawn(serve_worker, args=(a, 29500 + os.getpid() % 400), nprocs=4)
        return
    if not (a.out and a.variants):
        p.error("--out and --variants are required (except with --serve)")
    if a.isolate and a.server:
        p.error("--isolate needs one process per visit; it cannot use a resident server")
    a.variant_list = [tuple(v.split("=", 1)) for v in a.variants.split(",")]
    a.baseline = a.baseline or a.variant_list[0][0]
    if a.baseline not in [n for n, _ in a.variant_list]:
        p.error(f"--baseline {a.baseline} is not one of the variants")
    if handoff_root is not None:
        import handoff_ab
        return handoff_ab.run(handoff_root, RT, a)
    a.static_findings = static_findings(a.variant_list)
    if a.static_findings:
        print("T0.4 static rules (tests/trust_check.py) reject code this job would time; run_all.sh would fail:",
              *[f"  {x}" for x in a.static_findings], sep="\n", flush=True)
        if not a.allow_static_findings:
            sys.exit("not timed. Fix the findings, or pass --allow-static-findings for a measurement-only experiment "
                     "that will never be submitted.")
    a.context_list = [int(c) for c in a.contexts.split(",")]
    a.max_ctx = max(2048, max(a.context_list) + 512)
    a.out = str(Path(a.out).resolve())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__)] + sorted((RT / "engine").rglob("*.py")) + [
        (RT / s / f) for _, s in a.variant_list if s != "engine" for f in ("blocks.py", "kern.py")
        if (RT / s / f).exists()]
    a.lineage = lineage(a)
    Path(a.out + ".manifest.json").write_text(json.dumps(dict(
        time=time.time(), batch=f"{Path(a.out).name}@{time.strftime('%Y%m%dT%H%M%S')}", baseline=a.baseline,
        lineage=a.lineage, args={k: v for k, v in vars(a).items()},
        sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}), indent=1, default=str))
    if a.server:
        client(a)
        return
    import torch.multiprocessing as mp
    if a.isolate:
        isolate(a, mp)
    else:
        mp.spawn(worker, args=(a, 29500 + os.getpid() % 400), nprocs=4)
    summarize(a)


def isolate(a, mp):
    """One process per visit (symmetric order, --cycles times): no variant inherits another's process state.
    Costs one model load per visit."""
    import copy
    order = []
    for _ in range(a.cycles):
        order += a.variant_list + a.variant_list[::-1]
    parts, seen = [], set()
    for k, (name, spec) in enumerate(order):
        sub = copy.copy(a)
        sub.variant_list, sub.single_visit, sub.out = [(name, spec)], True, f"{a.out}.visit{k}"
        sub.tf = a.tf if name not in seen else 0
        seen.add(name)
        print(f"[isolate] visit {k + 1}/{len(order)}: {name} (own process)", flush=True)
        mp.spawn(worker, args=(sub, 29500 + (os.getpid() + k) % 400), nprocs=4)
        parts.append(sub.out)
    for r in range(4):
        merged = []
        for p in parts:
            merged += json.loads(Path(f"{p}.rank{r}.json").read_text())
        Path(f"{a.out}.rank{r}.json").write_text(json.dumps(merged))


if __name__ == "__main__":
    main()
