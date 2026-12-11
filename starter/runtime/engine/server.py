"""Persistent engine: one long-lived TP=4 process serving jobs from a file-drop queue.

  python -m engine.server --run-dir DIR [--max-ctx 131328] [--max-rounds 400] [--traces logits,full]
                          [--warm-prefill N] [--idle-timeout 1800]

Start-up (once): weights (processed-weight cache), static state for max_ctx, production round graph captured once,
plus one instrumented copy per requested trace configuration ("logits": logits only; "full": every traced tensor),
each captured once.  Then rank 0 polls DIR/inbox/*.json (oldest first), broadcasts the job to all ranks, every rank
runs it on the same static state, rank 0 writes DIR/outbox/<id>.json (+ artifacts at the job's "out" prefix).
DIR/READY appears once serving; DIR/STOPPED on exit.  A job file is renamed to *.taken before it runs.

Job (JSON):
  id            string (default: file stem)
  kind          "decode" | "shutdown" | "ping"
  start         {"prompt_json": path} | {"prompt_ids": [...]}             own prefill
                {"prefix_state": "path/with/{rank}", "first_token": t}    ingest a post-prefill snapshot
  budget        output tokens incl. the first one (default 32); max_rounds (default budget + 8)
  graph         true: free-running decode on a captured graph (default true)
  trace         null | "logits" | "full": which captured graph runs (trace buffers dumped to <out>.graph_trace_rank0.pt)
  profile       true: host CUDA API calls in the loop window are recorded (T0.1)
  tf_ref        reference run JSON: teacher-forced logits / acceptance on its output tokens (two passes)
  export_state  true: after the own prefill, the post-prefill state of every rank -> <out>.own_state_rank{r}.pt
  check_timed   true: after the graph run, teacher-force its committed tokens on the eager path (T1.4)
  out           artifact prefix (default DIR/outbox/<id>)
Result: dict per job with results / timings / memory before and after (allocated, reserved, free) of the job."""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.paths import REF as _REF  # noqa: E402
import time

TRACES = {"logits": "logits", "full": None}  # name -> Tracer prefix filter (None: everything)


def _mem():
    import torch
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                free=torch.cuda.mem_get_info()[0])


class Server:
    def __init__(self, rank, world, args):
        import torch
        import torch.distributed as dist
        from engine import round as blocks
        from engine.engine import Engine, log
        self.rank, self.world, self.args, self.log = rank, world, args, log
        self.dist, self.torch, self.blocks = dist, torch, blocks
        t0 = time.time()
        eargs = argparse.Namespace(max_ctx=args.max_ctx, max_rounds=args.max_rounds, n_layers=None, trace_level=0,
                                   prefix_state=args.prefix_state, first_token=1, budget=32)
        self.eng = Engine(rank, world, eargs)
        self.t_load = time.time() - t0
        eng = self.eng
        # warm-up: lazy kernel state, prefill allocator peak, then the graphs (captured once each)
        n_warm = args.warm_prefill or (args.max_ctx - 64)
        warm_ids = list(range(1000, 1000 + max(n_warm, 16)))
        t1 = time.time()
        eng.c.trace = blocks.Tracer(eng.S, 0)
        eng.args.budget = 32
        eng.reset(prompt_ids=warm_ids[:16])
        eng.run_eager(1)
        eng.reset(prompt_ids=warm_ids[:16])
        eng.capture()
        self.graphs = {None: eng.graph}
        self.tracers = {None: eng.c.trace}
        for name in [t for t in args.traces.split(",") if t]:
            tr = blocks.Tracer(eng.S, 2)
            tr.only = (TRACES[name],) if TRACES[name] else ()
            eng.c.trace = tr
            eng.reset(prompt_ids=warm_ids[:16])
            eng.run_eager(1)  # allocates this tracer's buffers outside any graph pool
            eng.reset(prompt_ids=warm_ids[:16])
            eng.capture()
            self.graphs[name], self.tracers[name] = eng.graph, tr
        eng.c.trace = self.tracers[None]
        # warm-up prefills AFTER the captures (graph capture empties the caching allocator), one per length class the
        # server will see (chunk shapes differ per length), largest last: the allocator's high-water mark is reached
        # here, so serving does not grow the reserved memory
        lengths = []
        for x in args.warm_lengths.split(","):
            n_ = (args.max_ctx - 64) if x == "max" else int(x)
            if 0 < n_ <= args.max_ctx - 64:
                lengths.append(n_)
        for n_ in sorted(set(lengths)):
            eng.reset(prompt_ids=list(range(1000, 1000 + n_)))
            eng.run_eager(1)
            eng.release_activations()
        torch.cuda.synchronize()
        self.t_capture = time.time() - t1
        self.mem_ready = _mem()
        log(rank, f"server ready: load {self.t_load:.0f}s, warm-up + {len(self.graphs)} graph capture(s) "
                  f"{self.t_capture:.0f}s, mem {self.mem_ready}")

    # ---------------------------------------------------------------- one job (all ranks)
    def run(self, job):
        torch, eng, blocks = self.torch, self.eng, self.blocks
        res = dict(id=job["id"], rank=self.rank, t_start=time.time(), mem_job_start=_mem())
        start = job.get("start", {})
        ids = start.get("prompt_ids")
        if ids is None and "prompt_json" in start:
            ids = json.load(open(start["prompt_json"]))["prompt_ids"]
        if ids is None:
            eng.args.prefix_state = start["prefix_state"]
        budget = int(job.get("budget", 32))
        eng.args.budget = budget
        eng.args.max_rounds = int(job.get("max_rounds", budget + 8))
        assert eng.args.max_rounds <= eng.S.max_rounds, "job max_rounds exceeds the server's static trace / output"
        out = job.get("out") or os.path.join(self.args.run_dir, "outbox", job["id"])

        def begin():
            if ids is not None:
                return eng.reset(prompt_ids=ids)
            return eng.reset(int(start["first_token"]))

        if job.get("graph", True):
            key = job.get("trace")
            eng.graph = self.graphs[key]
            eng.c.trace = self.tracers[key]
            t0 = time.time()
            first = begin()  # the one prefill / ingest of this job: exported state = the state the decode runs from
            res["prefill_or_ingest_s"] = time.time() - t0
            if ids is not None:
                res["own_first_token"] = first
                lg = eng.prefiller.last_logits
                if self.rank == 0:
                    torch.save(dict(logits=lg.cpu(), first_token=first), f"{out}.prefill_logits.pt")
            if job.get("export_state"):
                from engine.engine import export_state
                torch.save(export_state(eng.S), f"{out}.own_state_rank{self.rank}.pt")
            st = eng.run_graph(profile=bool(job.get("profile")))
            g = eng.results()
            g.update(st)
            g["first_token"] = first
            g["rows_measured"] = dict(draft=int(eng.S.draft_ids.numel()), verify=int(eng.S.verify_ids.numel()))
            g["world_measured"] = self.dist.get_world_size()
            res["graph"] = g
            if key is not None and self.rank == 0:
                eng.trace_dump(f"{out}.graph_trace_rank{self.rank}.pt")
            eng.c.trace = self.tracers[None]
            eng.graph = self.graphs[None]
            if job.get("check_timed"):  # T1.4: the tokens of this (timed) graph run, re-scored on the eager path
                res["timed_check"] = self.check_timed(g["output_ids"], begin, g.get("commit_lens") or [])
        if job.get("tf_ref"):
            ref_toks = json.load(open(job["tf_ref"]))["output_ids"]
            gate = None
            if job.get("gate"):  # T1.2 (tests/block_gate.py) on this job's first teacher-forced pass
                import block_gate
                from engine import round as rnd_mod
                box = [int.from_bytes(os.urandom(8), "little") if self.rank == 0 else None]
                self.dist.broadcast_object_list(box, src=0)
                from engine.state import R_V
                n_rounds = len(range(0, len(ref_toks) - 1, R_V))
                gate = block_gate.Gate(eng, self.rank, job["gate"], n_rounds, out, seed=box[0])
                rnd_mod.BLOCK_HOOK = gate.hook
            try:
                tf = eng.teacher_forced(ref_toks, begin)
            finally:
                if gate is not None:
                    from engine import round as rnd_mod
                    rnd_mod.BLOCK_HOOK = None
            acc_a = list(getattr(eng, "tf_accept", []))
            tf_b = eng.teacher_forced(ref_toks, begin)
            acc_b = list(getattr(eng, "tf_accept", []))
            if gate is not None:  # written after the last block code of this job ran (the client hashes it next)
                gate.finish()
                res["gate_rounds"] = sorted(gate.rounds)
            if self.rank == 0:
                torch.save(dict(logits=tf.cpu(), logits_b=tf_b.cpu(), ref_tokens=ref_toks, accept=acc_a,
                                accept_b=acc_b), f"{out}.tf_logits.pt")
            res["tf_rounds"] = int(tf.shape[0])
        torch.cuda.synchronize()
        eng.release_activations()  # nothing of this job stays referenced: allocated memory is the same at every job
        res["mem_job_end"] = _mem()
        res["wall_s"] = time.time() - res["t_start"]
        return res

    # ---------------------------------------------------------------- T1.4: timed path vs checked path
    TOP_N, ALLOWANCE = 5, 2.375  # the frozen free-running rule (TESTS.md): top-five boundary plus 2.375 nat

    def check_timed(self, tokens, begin, commits=()):
        """Teacher-force the tokens the production graph committed (eager, the path T1.2 / T1.3 check) and require
        every one of them to lie within the eager distribution's top-five boundary plus the frozen allowance.  A
        graph that computes less than the eager path (or emits tokens it did not compute) fails here."""
        torch, eng = self.torch, self.eng
        from engine.state import R_V
        tf = eng.teacher_forced(list(tokens), begin)  # [rounds, R_V, VOCAB]; row k of round j predicts token j*R_V+k+1
        eager_accept = list(getattr(eng, "tf_accept", []))  # drafts accepted per round on this same text (frozen record)
        if self.rank != 0:
            return None
        worst, rows, top1 = None, 0, 0
        for i in range(len(tokens) - 1):
            j, k = divmod(i, R_V)
            if j >= tf.shape[0]:
                break
            lg = tf[j, k].float()
            t = int(tokens[i + 1])
            kth = float(torch.topk(lg, self.TOP_N).values[-1])
            gap = kth - float(lg[t])  # > 0: below the top-five boundary
            rank = int((lg > lg[t]).sum())
            rows += 1
            top1 += rank == 0
            if worst is None or gap > worst["gap"]:
                worst = dict(position=i + 1, token=t, rank=rank, gap=round(gap, 4))
        complete = len(tokens) == int(eng.args.budget)  # the graph ran to the budget (frozen tail stops it there)
        ok = complete and rows == len(tokens) - 1 and (worst is None or worst["gap"] <= self.ALLOWANCE)
        graph_accept = [int(c_) - 1 for c_ in commits if int(c_) >= 1]  # drafts accepted per round in the graph run
        return dict(passed=bool(ok), positions=rows, expected=len(tokens) - 1, tokens=len(tokens),
                    budget=int(eng.args.budget), top1_agree=top1, worst=worst,
                    rule=f"every committed token within the eager top-{self.TOP_N} boundary + {self.ALLOWANCE} nat",
                    graph_accept=graph_accept, eager_accept=eager_accept)

    # ---------------------------------------------------------------- end-of-run facts (all ranks)
    def facts(self, job):
        """Evidence about the whole server run, taken after the decode jobs (run it last):
        the production graph's structure (T0.1), R1 / R3 / R5 (T0.3, T0.5), the modules loaded (T0.4) and the loaded
        weights (T1.1: still identical to what the loader produced, checkpoint coverage, layer counts)."""
        import types
        torch = self.torch
        import trust_check  # tests/ is on sys.path (worker)
        from engine import isolate, rt
        from engine.engine import weights_digest
        eng = self.eng
        out = job.get("out") or os.path.join(self.args.run_dir, "outbox", job["id"])
        g = self.graphs[None]
        audit = rt.attribute_nodes(g.audit(), g.boundaries)
        per_block = {}
        for n in audit["order"]:
            per_block[n["block"] or "?"] = per_block.get(n["block"] or "?", 0) + 1
        if self.rank == 0:
            json.dump(audit, open(f"{out}.graph_audit.json", "w"))
        res = dict(id=job["id"], rank=self.rank)
        res["audit"] = dict(n_nodes=audit["n_nodes"], n_edges=audit["n_edges"], roots=audit["roots"],
                            tails=audit["tails"], node_types=sorted({n["type"] for n in audit["order"]}),
                            unattributed=sum(1 for n in audit["order"] if n["block"] is None),
                            blocks=sorted({(n["block"] or "?").rstrip("0123456789") for n in audit["order"]}),
                            per_block=per_block)
        graph_cls = [("torch.cuda.CUDAGraph", torch.cuda.CUDAGraph)]
        res["trust"] = dict(r1=trust_check.verify(self.trust_before, extra=graph_cls),
                            r3=trust_check.r3_check(trust_check.r3_measure(eng, extra=list(self.tracers.values()))),
                            r5=trust_check.r5_check(open("/proc/self/maps").read(), trust_check.runtime_allowed()))
        items = [(m, v) for m, v in list(sys.modules.items()) if isinstance(v, types.ModuleType)]
        res["modules"] = sorted(m for m, v in items if m.startswith(("sglang", "vllm"))
                                and not v.__dict__.get("__nmb_stub__", False))
        res["standin_modules"] = sorted(m for m, v in items if v.__dict__.get("__nmb_stub__", False))
        res["standin_called"] = sorted(isolate.USED)
        now = weights_digest(eng.W)
        before = eng.w_digest_loaded
        res["weights"] = dict(n_tensors=len(before),
                              changed=sorted(k for k in before if now.get(k) != before[k])[:50],
                              added_report_only=sorted(k for k in now if k not in before)[:50])
        if self.rank == 0:
            res["ckpt_used"], res["ckpt_all"] = sorted(eng.W.ckpt_used), sorted(eng.W.ckpt_all)
            res["n_layers"], res["n_draft_layers"] = len(eng.W.layers), len(eng.W.mtp)
        return res

    # ---------------------------------------------------------------- serve loop
    def serve(self):
        dist, args = self.dist, self.args
        inbox = os.path.join(args.run_dir, "inbox")
        outbox = os.path.join(args.run_dir, "outbox")
        if self.rank == 0:
            os.makedirs(inbox, exist_ok=True)
            os.makedirs(outbox, exist_ok=True)
            json.dump(dict(t_load=self.t_load, t_capture=self.t_capture, mem=self.mem_ready, pid=os.getpid(),
                           graphs=[k for k in self.graphs]), open(os.path.join(args.run_dir, "READY"), "w"))
        last = time.time()
        n_jobs = 0
        poll_timeout = 2 if getattr(args, "dry_run", False) else 30
        while True:
            job = None
            if self.rank == 0:
                t_poll = time.time()
                while job is None and time.time() - t_poll < poll_timeout:
                    files = sorted(glob.glob(os.path.join(inbox, "*.json")), key=os.path.getmtime)
                    for f in files:
                        taken = f[:-5] + ".taken"
                        try:
                            os.replace(f, taken)
                        except OSError:
                            continue
                        try:
                            job = json.load(open(taken))
                        except Exception as e:  # noqa
                            json.dump(dict(id=os.path.basename(f)[:-5], error=f"bad job file: {e!r}"),
                                      open(os.path.join(outbox, os.path.basename(f)), "w"))
                            continue
                        job.setdefault("id", os.path.basename(f)[:-5])
                        break
                    if job is None:
                        time.sleep(0.2)
                if job is None:
                    job = dict(kind="shutdown" if time.time() - last > args.idle_timeout else "noop")
            box = [job]
            dist.broadcast_object_list(box, src=0)
            job = box[0]
            kind = job.get("kind", "decode")
            if kind == "noop":
                continue
            if kind == "shutdown":
                break
            last = time.time()
            try:
                if kind == "ping":
                    res = dict(id=job["id"], rank=self.rank, mem=_mem() if not getattr(args, "dry_run", False) else {})
                elif kind == "facts":
                    res = self.facts(job) if not getattr(args, "dry_run", False) else dict(id=job["id"], rank=0)
                else:
                    bad = validate(job, args)
                    if bad:
                        raise ValueError("invalid job: " + "; ".join(bad))
                    res = self.run(job)
                err = None
            except Exception as e:  # noqa  (a failed job does not take the server down)
                import traceback
                res, err = dict(id=job["id"], rank=self.rank), traceback.format_exc()
            gathered = [None] * self.world if self.rank == 0 else None
            dist.gather_object(dict(res, error=err), gathered, dst=0)
            if self.rank == 0:
                out = dict(id=job["id"], job=job, ranks=gathered, n_job=n_jobs,
                           error=next((r["error"] for r in gathered if r.get("error")), None))
                if job.get("out") and not out["error"]:  # same format as engine/run.py (list of rank dicts)
                    json.dump(gathered, open(job["out"], "w"), default=str)
                tmp = os.path.join(outbox, job["id"] + ".json.tmp")
                json.dump(out, open(tmp, "w"), default=str)
                os.replace(tmp, os.path.join(outbox, job["id"] + ".json"))
            n_jobs += 1
            last = time.time()
        if self.rank == 0:
            json.dump(dict(n_jobs=n_jobs, t=time.time()), open(os.path.join(args.run_dir, "STOPPED"), "w"))


KINDS = ("decode", "shutdown", "ping", "noop", "facts")
JOB_KEYS = {"id", "kind", "start", "budget", "max_rounds", "graph", "trace", "profile", "tf_ref", "export_state", "out",
            "check_timed", "gate"}


def validate(job, args):
    """Schema + file checks of one job (used by --dry-run and before every real job). Returns a list of problems."""
    bad = [f"unknown key {k}" for k in job if k not in JOB_KEYS]
    kind = job.get("kind", "decode")
    if kind not in KINDS:
        bad.append(f"kind {kind!r}")
    if kind != "decode":
        return bad
    st = job.get("start")
    if not isinstance(st, dict) or sum(k in st for k in ("prompt_json", "prompt_ids", "prefix_state")) != 1:
        bad.append("start must have exactly one of prompt_json / prompt_ids / prefix_state")
    else:
        if "prompt_json" in st and not os.path.isfile(st["prompt_json"]):
            bad.append(f"missing {st['prompt_json']}")
        if "prefix_state" in st:
            if "first_token" not in st:
                bad.append("prefix_state needs first_token")
            bad += [f"missing {st['prefix_state'].format(rank=r)}" for r in range(4)
                    if not os.path.isfile(st["prefix_state"].format(rank=r))]
    if job.get("tf_ref") and not os.path.isfile(job["tf_ref"]):
        bad.append(f"missing {job['tf_ref']}")
    if job.get("trace") not in (None,) + tuple(t for t in args.traces.split(",") if t):
        bad.append(f"trace {job.get('trace')!r} not captured by this server (--traces {args.traces})")
    b, mr = int(job.get("budget", 32)), int(job.get("max_rounds", int(job.get("budget", 32)) + 8))
    if mr > args.max_rounds:
        bad.append(f"max_rounds {mr} > server {args.max_rounds}")
    out = job.get("out")
    if out and not os.access(os.path.dirname(out) or ".", os.W_OK):
        bad.append(f"out dir not writable: {out}")
    return bad


class DryServer:
    """--dry-run: same inbox / outbox / READY / STOPPED protocol, every job validated, stub results; no CUDA."""

    def __init__(self, args):
        self.args, self.rank, self.world = args, 0, 1
        self.t_load = self.t_capture = 0.0
        self.mem_ready, self.graphs = {}, {None: None}

    def run(self, job):
        bad = validate(job, self.args)
        if bad:
            raise ValueError("; ".join(bad))
        return dict(id=job["id"], rank=0, dry_run=True, wall_s=0.0, graph=dict(output_ids=[], rounds=0))


class _OneRankDist:
    @staticmethod
    def broadcast_object_list(box, src=0):
        return None

    @staticmethod
    def gather_object(obj, gathered, dst=0):
        gathered[0] = obj


def worker(rank, world, args, port):
    import torch
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(hours=12))
    torch.cuda.set_device(rank)
    # R1 (tests/trust_check.py): snapshot the frozen runtime modules before any block module is imported
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
    import importlib
    import trust_check
    for _m in trust_check.FROZEN:
        importlib.import_module(_m)
    import block_gate  # T1.2's gate, fp32 reference and starter replay: loaded (and guarded) before any block code
    import fp32ref  # noqa: F401
    block_gate.load_starter_blocks()
    before = trust_check.snapshot(trust_check.guarded(), extra=[("torch.cuda.CUDAGraph", torch.cuda.CUDAGraph)])
    srv = Server(rank, world, args)
    srv.trust_before = before
    srv.serve()
    dist.barrier()
    dist.destroy_process_group()


def main(worker_entry=worker):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-ctx", type=int, default=131072 + 256)
    ap.add_argument("--max-rounds", type=int, default=400)
    ap.add_argument("--traces", default="logits", help="instrumented graphs to capture: logits, full")
    ap.add_argument("--warm-prefill", type=int, default=0, help="(kept for compatibility; see --warm-lengths)")
    ap.add_argument("--warm-lengths", default="16,1242,8192,20000,32768,max",
                    help="prompt lengths of the allocator warm-up prefills after capture ('max' = max_ctx - 64)")
    ap.add_argument("--idle-timeout", type=float, default=1800)
    ap.add_argument("--dry-run", action="store_true", help="validate jobs, stub results, no CUDA / no ranks")
    ap.add_argument("--prefix-state", default=os.path.join(_REF,
                                                           "dump", "prefill_state_rank{rank}.pt"))
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    for f in ("READY", "STOPPED"):
        if os.path.exists(os.path.join(args.run_dir, f)):
            os.remove(os.path.join(args.run_dir, f))
    if args.dry_run:
        srv = DryServer(args)
        srv.dist = _OneRankDist()
        Server.serve(srv)
        return
    import torch.multiprocessing as mp
    port = 29900 + os.getpid() % 90
    mp.spawn(worker_entry, args=(4, args, port), nprocs=4)


if __name__ == "__main__":
    main()
