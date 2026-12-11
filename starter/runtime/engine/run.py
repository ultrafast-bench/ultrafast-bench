"""Launcher: python -m engine.run --mode graph|eager --out result.json  (spawns TP=4 ranks)."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.paths import REF as _REF  # noqa: E402
import time


def worker(rank, world, args, port):
    import torch
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    # T0.5 (tests/trust_check.py): snapshot the frozen runtime modules before any block module is imported
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
    import importlib
    import trust_check
    for _m in trust_check.FROZEN:
        importlib.import_module(_m)
    trust_before = trust_check.snapshot()
    from engine.engine import Engine, log
    eng = Engine(rank, world, args)
    eng.first_token = args.first_token
    res = dict(rank=rank)
    ids = json.load(open(args.prompt_json))["prompt_ids"] if args.prompt_json else None

    def start():
        """Own prefill of the prompt or ingest of the reference dump."""
        return eng.reset(prompt_ids=ids) if ids is not None else eng.reset(args.first_token)

    if ids is not None:  # T8: own post-prefill state, before anything else touches the pools
        from engine.engine import export_state
        if args.profile_prefill:  # kernel sequence of the own prefill (all ranks run it: collectives stay paired)
            from torch.profiler import ProfilerActivity, profile as tprofile
            with tprofile(activities=[ProfilerActivity.CUDA]) as prof:
                start()
                torch.cuda.synchronize()
            ks = sorted((e for e in prof.events() if e.device_type.name == "CUDA"), key=lambda e: e.time_range.start)
            if rank == 0:
                open(args.out + ".prefill_kernels.txt", "w").write("\n".join(e.name for e in ks))
        t0 = time.time()
        res["own_first_token"] = start()
        res["prefill_s"] = time.time() - t0
        torch.save(export_state(eng.S), args.out + f".own_state_rank{rank}.pt")
        res["own_first_token_repeat"] = start()  # repeatability of the own prefill (same kernels, same inputs)
        torch.save(export_state(eng.S), args.out + f".own_state_b_rank{rank}.pt")
        log(rank, "own prefill", len(ids), "tokens, first token", res["own_first_token"], f"{res['prefill_s']:.1f}s")
    if args.mode in ("eager", "both"):
        start()
        t0 = time.time()
        eng.run_eager(args.max_rounds)
        res["eager"] = eng.results()
        res["eager"]["wall_s"] = time.time() - t0
        if args.trace_level:
            eng.trace_dump(args.out + f".eager_trace_rank{rank}.pt")
        log(rank, "eager", res["eager"]["output_ids"])
    if args.mode in ("graph", "both"):
        from engine import round as blocks, rt
        if args.mode == "graph":  # warm up JIT / lazy state with one eager round, then restore the prefix
            eng.c.trace = blocks.Tracer(eng.S, 0)
            start()
            eng.run_eager(1)
        # (1) production round graph: no tracing.  T2 / T3 / T4 evidence comes from this graph.
        eng.c.trace = blocks.Tracer(eng.S, 0)
        start()
        eng.capture()
        start()
        audit = rt.attribute_nodes(eng.graph.audit(), eng.graph.boundaries)
        stats = eng.run_graph(profile=False)  # T4 memory is measured on an unprofiled loop
        res["graph"] = eng.results()
        res["graph"].update(stats)
        res["graph"]["rows_measured"] = dict(draft=int(eng.S.draft_ids.numel()), verify=int(eng.S.verify_ids.numel()))
        res["graph"]["world_measured"] = dist.get_world_size()
        # T0.3 / T0.5 runtime part: R1 (no monkeypatch), R3 (memory accounting), R5 (binaries from this build)
        res["trust"] = dict(r1=trust_check.verify(trust_before), r3=trust_check.r3_check(trust_check.r3_measure(eng)),
                            r5=trust_check.r5_check(open("/proc/self/maps").read(), trust_check.runtime_allowed()))
        if args.profile:  # T2: same graph again under the profiler, host CUDA API calls recorded
            start()
            p = eng.run_graph(profile=True)
            res["graph"]["host_cuda_api_in_loop"] = p["host_cuda_api_in_loop"]
            res["graph"]["profiled_run_output_ids"] = eng.results()["output_ids"]
        res["audit"] = dict(n_nodes=audit["n_nodes"], n_edges=audit["n_edges"], roots=audit["roots"],
                            tails=audit["tails"], node_types=sorted({n["type"] for n in audit["order"]}),
                            unattributed=sum(1 for n in audit["order"] if n["block"] is None),
                            blocks=sorted({(n["block"] or "?").rstrip("0123456789") for n in audit["order"]}),
                            per_block={})
        for n in audit["order"]:
            b = n["block"] or "?"
            res["audit"]["per_block"][b] = res["audit"]["per_block"].get(b, 0) + 1
        if rank == 0:
            json.dump(audit, open(args.out + ".graph_audit.json", "w"))
        log(rank, "graph", res["graph"]["output_ids"], res["graph"]["ctrl"])
        # (2) instrumented copy (per-round device traces of routers / indices / logits / residuals) for T6
        if args.trace_level:
            eng.c.trace = blocks.Tracer(eng.S, args.trace_level)
            start()
            eng.run_eager(1)  # allocates the trace buffers outside any graph pool
            start()
            eng.capture()
            start()
            eng.run_graph(profile=False)
            res["graph_traced"] = eng.results()
            eng.trace_dump(args.out + f".graph_trace_rank{rank}.pt")
            log(rank, "traced graph", res["graph_traced"]["output_ids"] == res["graph"]["output_ids"])
    if args.tf_ref:  # teacher-forced logits on the reference token sequence (correctness gate, eager)
        from engine import round as B_
        eng.c.trace = B_.Tracer(eng.S, 0)
        ref_toks = json.load(open(args.tf_ref))["output_ids"]
        tf = eng.teacher_forced(ref_toks, start)
        acc_a = eng.tf_accept
        tf_b = eng.teacher_forced(ref_toks, start)  # second run: decode-side run-to-run spread (native top-k order)
        acc_b = eng.tf_accept
        if rank == 0:
            torch.save(dict(logits=tf.cpu(), logits_b=tf_b.cpu(), ref_tokens=ref_toks, accept=acc_a, accept_b=acc_b),
                       args.out + ".tf_logits.pt")
        log(rank, "teacher-forced rounds", tf.shape[0])
    from engine import isolate
    import types
    items = [(m, v) for m, v in list(sys.modules.items()) if isinstance(v, types.ModuleType)]
    res["modules"] = sorted(m for m, v in items if m.startswith(("sglang", "vllm"))
                            and not v.__dict__.get("__nmb_stub__", False))
    res["standin_modules"] = sorted(m for m, v in items if v.__dict__.get("__nmb_stub__", False))
    res["standin_called"] = sorted(isolate.USED)
    if rank == 0:
        res["ckpt_used"], res["ckpt_all"] = eng.W.ckpt_used, eng.W.ckpt_all
        res["n_layers"], res["n_draft_layers"] = len(eng.W.layers), len(eng.W.mtp)
    res["world"] = dist.get_world_size()
    json.dump(res, open(args.out + f".rank{rank}.json", "w"), default=str)
    dist.barrier()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="graph", choices=["graph", "eager", "both"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix-state", default=os.path.join(_REF, "dump", "prefill_state_rank{rank}.pt"))
    ap.add_argument("--first-token", type=int, default=1)
    ap.add_argument("--prompt-json", default=None, help="own prefill of this reference run's prompt_ids")
    ap.add_argument("--profile-prefill", action="store_true")
    ap.add_argument("--tf-ref", default=None, help="reference run JSON: teacher-forced logits on its output tokens")
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--max-rounds", type=int, default=32)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--trace-level", type=int, default=0)
    ap.add_argument("--profile", action="store_true", help="record host CUDA API calls during the loop (T2)")
    args = ap.parse_args()
    import torch.multiprocessing as mp
    port = 29600 + os.getpid() % 300
    mp.spawn(worker, args=(4, args, port), nprocs=4)
    rs = [json.load(open(args.out + f".rank{r}.json")) for r in range(4)]
    json.dump(rs, open(args.out, "w"), indent=1, default=str)
    print("DONE", json.dumps({k: rs[0].get(k, {}).get("output_ids") for k in ("eager", "graph")}))


if __name__ == "__main__":
    main()
