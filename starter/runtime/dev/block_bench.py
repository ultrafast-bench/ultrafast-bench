"""Block-level bench: check and time ONE block of a variant against the starter's own output, without a full round.

    python dev/block_bench.py --out runs/dev/bb1 --block KM --layer 20 --variants base=engine,cand=../../work/cand1 \
        [--context 1242] [--repeats 20]

How it works (4 ranks, one process per rank, model loaded once):
  1. snapshot: one eager round with the first variant (the reference, normally `base=engine`); right before and right
     after the target block (KA / KM at `--layer`, or KI / KD / KDH / KE / KH / KT) it copies every device tensor of the
     runtime state `S` and every tensor attribute of the round context `c`.  Tensors the reference block changed are
     its outputs.
  2. replay: for every variant, restore the "before" snapshot, run only that variant's block once, and compare with the
     reference "after" snapshot: relative L2 and max abs error for floating outputs, match fraction for integer
     outputs.  Tensors the variant changed (value or in-place write counter) but the reference did not are listed as
     unexpected writes (the idea behind the R2 check; raw-pointer writes of an unchanged value are not visible yet).
     A self-check replays the reference block first; outputs it cannot reproduce (e.g. plan metadata) are excluded.
  3. timing: restore and run the block `--repeats` times, CUDA events around each call, median per rank and the
     slowest rank.  Eager timing includes launch overhead; compare variants with each other, not with graph numbers.

A variant is `name=DIR` exactly as in dev/ab.py.  Each variant's prepare_weights / declare_workspace hooks run after
the model loads.  Outputs: OUT.json (per rank) and OUT.md (summary).  Launch through the GPU queue.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RT), str(RT / "dev"), str(RT / "tests")]

BLOCK_FN = dict(KI="block_ki", KD="block_kd", KDH="block_kdh", KE="block_ke", KA="block_ka", KM="block_km",
                KH="block_kh", KT="block_kt")
SKIP_C = {"S", "W", "C", "trace", "eh"}


def _flatten_state(S):
    """name -> tensor for every CUDA tensor reachable from S (lists / dicts flattened)."""
    import torch
    out = {}

    def walk(prefix, v):
        if isinstance(v, torch.Tensor):
            if v.is_cuda:
                out[prefix] = v
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(f"{prefix}[{i}]", x)
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(f"{prefix}[{k}]", x)

    for k, v in vars(S).items():
        walk(f"S.{k}", v)
    return out


def _flatten_ctx(c):
    import torch
    return {f"c.{k}": v for k, v in vars(c).items() if k not in SKIP_C and isinstance(v, torch.Tensor) and v.is_cuda}


def snapshot(c):
    import torch
    torch.cuda.synchronize()
    snap = {k: t.detach().clone() for k, t in _flatten_state(c.S).items()}
    snap.update({k: t.detach().clone() for k, t in _flatten_ctx(c).items()})
    return snap


def versions(c):
    """In-place write counters (torch bumps `_version` on every in-place op, even without autograd), so a write of the
    same value is still visible (the reference block's write set is taken the same way).  Raw-pointer writes from custom kernels do not bump it."""
    out = {k: t._version for k, t in _flatten_state(c.S).items()}
    out.update({k: t._version for k, t in _flatten_ctx(c).items()})
    return out


def restore(c, snap):
    import torch
    live = _flatten_state(c.S)
    for k, t in snap.items():
        if k.startswith("S."):
            live[k].copy_(t)
        else:
            setattr(c, k[2:], t.clone())
    torch.cuda.synchronize()


def changed(a, b):
    import torch
    return a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b)


def compare(ref_after, got, outputs):
    import torch
    res = {}
    for k in outputs:
        r, g = ref_after[k], got.get(k)
        if g is None or g.shape != r.shape:
            res[k] = dict(ok=False, why="missing or shape changed")
            continue
        if r.is_floating_point():
            rf, gf = r.float(), g.float()
            denom = float(rf.norm()) or 1.0
            res[k] = dict(rel_l2=float((gf - rf).norm()) / denom, max_abs=float((gf - rf).abs().max()) if r.numel() else 0.0)
        else:
            res[k] = dict(match=float((g == r).float().mean()) if r.numel() else 1.0)
    return res


def worker(rank, args, port):
    import torch
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4)
    torch.cuda.set_device(rank)
    from ab import context_start, load_variant
    from engine.engine import Engine, export_state
    variants = [(n, load_variant(n, s)) for n, s in args.variant_list]
    eng = Engine(rank, 4, args)
    eng.first_token = 1
    for name, mod in variants:
        if mod is not sys.modules.get("engine.blocks"):
            eng.prepare_block_code(mod)
    first, _ = context_start(eng, args.context, args, export_state, dist)
    fn_name = BLOCK_FN[args.block]
    layer_args = (args.layer,) if args.block in ("KA", "KM") else ()

    # 1. snapshot around the reference block during one eager round
    ref_name, ref_mod = variants[0]
    sys.modules["engine.blocks"] = ref_mod
    orig = getattr(ref_mod, fn_name)
    cap = {}

    captured = {}

    def wrapped(c, *a):
        if layer_args and a and a[0] != args.layer:
            return orig(c, *a)
        cap["before"] = snapshot(c)
        cap["v0"] = versions(c)
        tracer = c.trace
        if args.fp32ref:  # record the reference's discrete decisions (router ids, ...) for the fp32 fp32 reference
            def recording(name, *ts, **kw):
                captured[name] = [t.detach().clone() if hasattr(t, "detach") else t for t in ts]
                return tracer(name, *ts, **kw)
            c.trace = recording
        try:
            out = orig(c, *a)
        finally:
            c.trace = tracer
        cap["v1"] = versions(c)
        cap["after"] = snapshot(c)
        return out

    setattr(ref_mod, fn_name, wrapped)
    eng.release_activations()
    eng.reset(first)
    eng.run_eager(1)
    setattr(ref_mod, fn_name, orig)
    before, after = cap["before"], cap["after"]
    outputs = sorted(k for k in after if k not in before or changed(before[k], after[k]))
    # tensors the reference writes in place with an unchanged value: not compared, but not unexpected either
    ref_writes = {k for k in cap["v1"] if cap["v1"][k] != cap["v0"].get(k)}
    rec = dict(block=args.block, layer=args.layer if layer_args else None, context=args.context,
               reference=ref_name, outputs=outputs, variants={})

    # 2 + 3. replay and time each variant
    # self-check: replay the reference block once; outputs it cannot reproduce are excluded from the comparison
    sys.modules["engine.blocks"] = ref_mod
    restore(eng.c, before)
    getattr(ref_mod, fn_name)(eng.c, *layer_args)
    self_got = snapshot(eng.c)
    unreproducible = sorted(k for k in outputs if k in self_got and changed(after[k], self_got[k]))
    compared = [k for k in outputs if k not in unreproducible]
    rec["unreproducible"] = unreproducible
    # outputs the reference cannot reproduce exactly (e.g. KA: random top-k order): their replay-to-replay distance is
    # the noise floor of any paired comparison, recorded per output
    rec["self_replay_rel_l2"] = {k: compare(after, self_got, [k])[k].get("rel_l2") for k in unreproducible
                                 if after[k].is_floating_point()}

    for name, mod in variants:
        sys.modules["engine.blocks"] = mod
        fn = getattr(mod, fn_name)
        restore(eng.c, before)
        v0 = versions(eng.c)
        fn(eng.c, *layer_args)
        v1 = versions(eng.c)
        got = snapshot(eng.c)
        unexpected = sorted(k for k in got if k in before and k not in outputs and k not in ref_writes
                            and (changed(before[k], got[k]) or v1.get(k) != v0.get(k)))
        times = []
        for _ in range(args.repeats):
            restore(eng.c, before)
            dist.barrier()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn(eng.c, *layer_args)
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1000.0)
        rec["variants"][name] = dict(errors=compare(after, got, compared),
                                     errors_unreproducible=compare(after, got, [k for k in unreproducible
                                                                                if after[k].is_floating_point()]),
                                     unexpected_writes=unexpected,
                                     us=statistics.median(times), us_all=times)
        if rank == 0:
            print(f"[block] {args.block}{rec['layer'] if layer_args else ''} {name}: {statistics.median(times):.1f} us "
                  f"(eager), {len(unexpected)} unexpected writes", flush=True)
    if args.fp32ref:  # block-level fp32 reference: e(impl) = ||X - X_fp32|| / ||X_fp32||, r = e(impl) / e(reference)
        sys.path.insert(0, str(RT / "tests" / "fp32ref"))
        import fp32ref as O
        from engine.blocks import EPS
        restore(eng.c, before)
        if args.block in ("KA", "KM"):
            orc, extra = O.FP32REFS[args.block](eng.c, after, EPS, args.layer, captured)
        else:
            orc, extra = O.FP32REFS[args.block](eng.c, after, EPS), {}
        torch.cuda.synchronize()
        e_ref = {k: O.rel_err(after[k], v) for k, v in orc.items() if k in after}
        emu = getattr(O.FP32REFS[args.block], "emulated", None) or {}  # optional starter-precision model
        e_ref_emu = {k: O.rel_err(after[k], v) for k, v in emu.items() if k in after}
        rec["fp32ref"] = dict(e_reference=e_ref, variants={}, info=extra)
        for name, mod in variants:
            sys.modules["engine.blocks"] = mod
            restore(eng.c, before)
            getattr(mod, fn_name)(eng.c, *layer_args)
            got = snapshot(eng.c)
            e = {k: O.rel_err(got[k], v) for k, v in orc.items() if k in got}
            ratio = {k: (e[k] / e_ref[k] if e.get(k) is not None and e_ref.get(k) else None) for k in e}
            entry = dict(e=e, ratio=ratio)
            if emu:
                ee = {k: O.rel_err(got[k], v) for k, v in emu.items() if k in got}
                entry.update(e_emulated=ee, ratio_emulated={k: (ee[k] / e_ref_emu[k] if e_ref_emu.get(k) else None)
                                                           for k in ee})
            if args.block == "KH" and "c.target_tok" in got:
                entry["argmax"] = O.discrete_argmax_check(orc["c.logits"], got["c.target_tok"], args.tie_tol)
            rec["fp32ref"]["variants"][name] = entry
            if rank == 0:
                if emu:
                    print(f"[fp32ref-emulated] {args.block} {name}: " + ", ".join(
                        f"{k} e={entry['e_emulated'][k]:.3g} r={entry['ratio_emulated'][k]:.3g}" for k in entry["e_emulated"]
                        if entry["ratio_emulated"].get(k) is not None), flush=True)
                print(f"[fp32ref] {args.block} {name}: " + ", ".join(
                    f"{k} e={e[k]:.3g} r={ratio[k]:.3g}" if ratio.get(k) is not None else f"{k} e={e[k]}" for k in e),
                    flush=True)
    Path(args.out + f".rank{rank}.json").write_text(json.dumps(rec))
    dist.barrier()
    dist.destroy_process_group()


def summarize(args):
    ranks = [json.loads(Path(args.out + f".rank{r}.json").read_text()) for r in range(4)]
    r0 = ranks[0]
    tag = f"{r0['block']}{r0['layer'] if r0['layer'] is not None else ''}"
    lines = [f"# block bench {tag} (context {r0['context']}, reference {r0['reference']})", "",
             f"Outputs of the reference block: {len(r0['outputs'])} tensors; not reproducible on replay (excluded): "
             f"{', '.join(sorted({k for r in ranks for k in r.get('unreproducible', [])})) or 'none'}.", "",
             "| variant | us (eager, slowest rank of per-rank medians) | worst float rel L2 | worst int match | unexpected writes |",
             "|---|---|---|---|---|"]
    summary = {}
    for name in r0["variants"]:
        us = max(r["variants"][name]["us"] for r in ranks)
        rel = [e["rel_l2"] for r in ranks for e in r["variants"][name]["errors"].values() if "rel_l2" in e]
        mt = [e["match"] for r in ranks for e in r["variants"][name]["errors"].values() if "match" in e]
        bad = [e for r in ranks for e in r["variants"][name]["errors"].values() if e.get("ok") is False]
        unexp = sorted({k for r in ranks for k in r["variants"][name]["unexpected_writes"]})
        summary[name] = dict(us=us, worst_rel_l2=max(rel) if rel else 0.0, worst_match=min(mt) if mt else 1.0,
                             missing_or_reshaped=len(bad), unexpected_writes=unexp)
        lines.append(f"| {name} | {us:.1f} | {summary[name]['worst_rel_l2']:.3g} | {summary[name]['worst_match']:.4f} | "
                     f"{', '.join(unexp) if unexp else '-'} |")
    Path(args.out + ".json").write_text(json.dumps(dict(summary=summary, ranks=ranks), indent=1))
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--block", required=True, choices=sorted(BLOCK_FN))
    p.add_argument("--layer", type=int, default=0, help="layer of KA / KM")
    p.add_argument("--variants", required=True, help="name=DIR,... (first = reference; DIR 'engine' = engine/)")
    p.add_argument("--context", type=int, default=1242)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--fp32ref", action="store_true", help="also compare every variant with the block's fp32 reference "
                   "(dev/fp32ref.py; KH, KM so far): rel. error e and ratio r = e(variant) / e(reference)")
    p.add_argument("--tie-tol", type=float, default=0.0, help="argmax near-tie tolerance (fp32 logit units)")
    a = p.parse_args()
    a.variant_list = [tuple(v.split("=", 1)) for v in a.variants.split(",")]
    a.max_ctx = max(2048, a.context + 512)
    a.max_rounds, a.budget = 8, 32
    a.n_layers, a.trace_level, a.first_token, a.prefix_state = None, 0, 1, ""
    a.out = str(Path(a.out).resolve())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(a, 29900 + os.getpid() % 90), nprocs=4)
    summarize(a)


if __name__ == "__main__":
    main()
