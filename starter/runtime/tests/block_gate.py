"""T1.2: block precision gate (TESTS.md; rubric v3 section 2.1; the fp32 reference in tests/fp32ref/).

Rule (rubric v3, 2026-11-27): "not less accurate than the starter", judged against the fp32 reference (tests/fp32ref/)
on the same entry state.  E_sub = ||X_sub - X_fp32|| / ||X_fp32||, E_rep = ||X_starter - X_fp32|| / ||X_fp32||:
  (a) per (segment, tensor): median over all samples (ranks x contexts x sampled rounds) of E_sub / max(E_rep, 2^-8)
      (the randomly drawn layers form one pooled group `layer_rand`; the fixed layers 0/1/13/14/20/39 one group each)
      <= sqrt(2) (the starter itself is 1; an equally accurate rewrite is ~1; a more accurate one < 1);
  (b) every row of every sample: ||x_sub - x_starter|| / ||x_starter|| <= 0.5, draft rows <= 0.9 (a row computed
      wrongly; a zeroed or wrong row is >= 1);
  (c) sampled draft rounds whose tokens differ from the starter's beyond a near tie (first differing step): <= 20% of
      the sampled draft rounds (catches a wrong draft decision rule; a flip propagated from upstream is normal);
  every segment (KI, draft, KE, KH, the sampled layers) must have samples; the frozen runtime and the libraries it
  calls (torch, flashinfer, sgl_kernel) must be unchanged at the end of the gate (the starter replay shares the process).
A near-tie flip of a router / top-k / token decision moves one sample, not a group's median.  The earlier per-sample
rule (E_sub_vs_starter <= sqrt(2) * E_rep for every sample) is reported only.

Segments (a block may be fused into a neighbour, so the gate compares at boundaries every implementation produces):
KI (draft SWA cache rows written, decoded), draft = KD + KDH (c.h_draft / c.pre_draft, required by the interface; the draft tokens:
equal to the starter's or a near tie in the fp32 logits), KE (c.engram_kv of layers 1, 14), target layer i = KA_i +
KM_i (c.h, c.prev_pre, and the KV-cache rows the layer writes this round, decoded from the runtime format: S.swa@ka,
at kv-source layers also S.ckv@ka / S.idx@ka / S.c2_state@ka) for the sampled layers, and KH (c.logits).  Inputs are the
SUBMISSION's own state (its own teacher-forced rounds from the frozen-prefill snapshot, so its workspace is its own); at each sampled
segment the gate snapshots the entry state, lets the submission run the segment, then replays the frozen starter
blocks (tests/fp32ref/starter_blocks.py, frozen kern_rt) and the fp32 fp32 reference from the same entry state.  Discrete
decisions in the fp32 reference (attention top-k, router ids) are forced to the starter replay's.

The gate runs inside the evaluation server (class Gate, job option "gate"; tests/run_suite.sh sets it on every
repeat of the long-context T1.3 jobs) and writes JOB.block_gate.rank<r>.json.  The verdict, on the CPU:
    python tests/block_gate.py --out PREFIX JOB_PREFIX [JOB_PREFIX ...]
writes PREFIX.block_gate.json; exit 0 = (a), (b), (c) and every expected sample present.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RT), str(RT / "tests"), str(RT / "tests" / "fp32ref")]

SQRT2, FLOOR, ESCAPE = math.sqrt(2.0), 2.0 ** -8, 1e-6
TIE_REL = 2.0 ** -7  # draft-token near tie: fp32 logit gap <= 2^-7 * max |logit| (two bf16 roundings)
SKIP_C = {"S", "W", "C", "trace", "eh"}
NAMES = {"1242": "1242_L300", "8192": "8192_L300", "32768": "32768_L300"}


def _flat(c):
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
    for k, v in vars(c.S).items():
        if k != "prep":  # prepared weights: read-only inputs (up to 64 GiB), not state a block writes
            walk(f"S.{k}", v)
    for k, v in vars(c).items():
        if k not in SKIP_C:
            walk(f"c.{k}", v)
    return out


def snapshot(c):
    """Every device tensor of S and of the round context (incl. tuples / dicts / lists of tensors) plus the context's
    plain attribute values, so a replay can be undone exactly."""
    import torch
    torch.cuda.synchronize()
    tens = {k: t.detach().clone() for k, t in _flat(c).items()}
    attrs = {k: _shallow(v) for k, v in vars(c).items() if k not in SKIP_C}
    return dict(tensors=tens, attrs=attrs)


def _shallow(v):
    """Copy containers (a replay appends to c.aux, writes into c.engram_kv, ...) so the snapshot is not mutated."""
    if isinstance(v, list):
        return list(v)
    if isinstance(v, dict):
        return dict(v)
    return v


def restore(c, snap):
    import torch
    for k, v in snap["attrs"].items():      # object structure first (c.pre_attn tuples, c.aux lists, ...)
        setattr(c, k, _shallow(v))
    live = _flat(c)
    skipped = []
    for k, t in snap["tensors"].items():
        if k in live and live[k].shape == t.shape:
            live[k].copy_(t)
        else:
            skipped.append(k)
    torch.cuda.synchronize()
    return skipped


def rel(a, b):
    import torch
    a, b = a.detach().float(), b.detach().float()
    if a.shape != b.shape:
        return None, None
    d = float(torch.linalg.vector_norm(a - b))
    return d / (float(torch.linalg.vector_norm(b)) or 1.0), float((a - b).abs().max()) if a.numel() else 0.0


def row_stats(sub, ref, fp32):
    """Per row (dim 0 = token row) squared norms, so a rule can be re-judged offline on a subset of rows:
    d2 = ||sub - ref||^2, r2 = ||ref||^2, rep2 = ||ref - fp32||^2, f2 = ||fp32||^2, s2 = ||sub - fp32||^2."""
    a, b, f = (t.detach().float() for t in (sub, ref, fp32))
    if a.shape != b.shape or b.shape != f.shape or a.dim() == 0:
        return None
    n = a.shape[0]
    sq = lambda x: x.reshape(n, -1).square().sum(1).tolist()  # noqa: E731
    return dict(d2=sq(a - b), r2=sq(b), rep2=sq(b - f), f2=sq(f), s2=sq(a - f))


def judge(sub, ref, fp32):
    """One tensor: the gate rule.  Returns a record with passed / E / E_rep / allowance."""
    e, mx = rel(sub, ref)
    e_rep, _ = rel(ref, fp32)
    if e is None or e_rep is None or not all(map(math.isfinite, (e, mx, e_rep))):
        import torch
        why = []
        if tuple(sub.shape) != tuple(ref.shape):
            why.append(f"shape: submission {tuple(sub.shape)} vs starter {tuple(ref.shape)}")
        if tuple(ref.shape) != tuple(fp32.shape):
            why.append(f"shape: starter {tuple(ref.shape)} vs fp32 {tuple(fp32.shape)}")
        for tag, t in (("submission", sub), ("starter", ref), ("fp32 reference", fp32)):
            bad = int((~torch.isfinite(t.float())).sum()) if t.numel() else 0
            if bad:
                why.append(f"{tag}: {bad} non-finite of {t.numel()}")
        return dict(passed=False, why="; ".join(why) or "missing, reshaped or non-finite output")
    allow = SQRT2 * max(e_rep, FLOOR)
    e_sub, _ = rel(sub, fp32)  # report only: the submission's own error against the fp32 reference (one-sided precision)
    return dict(passed=bool(e <= allow or mx <= ESCAPE), E=e, E_rep=e_rep, allowance=allow, ratio=e / allow,
                max_abs=mx, E_sub=e_sub, prec_ratio=(e_sub / max(e_rep, FLOOR)) if e_sub is not None else None,
                rows=row_stats(sub, ref, fp32))


def decision_follow(got, fp, alts):
    """Decision-following diagnostic (report only).  The fp32 reference `fp` takes every discrete decision from the
    starter replay; `alts` are fp32 references under the other legitimate decisions (fp32ref.draft_alternatives: each
    near-tie router decision taken the other way, and every decision taken by fp32 itself).  The submission is
    matched to the legitimate decision set closest to its main output (the first tensor), and its error is measured
    against the fp32 reference under that decision set: "computed correctly under a correct decision", whatever the
    starter decided.  Returns None when the main output is missing."""
    name = lambda k: k.split(".", 1)[1]  # noqa: E731  c.h_draft -> h_draft
    # tensors the alternatives recompute (a layer's KV-cache rows come before its router: decision-independent)
    keys = [k for k in got if k in fp and all(name(k) in a for a in alts or [])]
    if not keys:
        return None
    main = keys[0]
    cands = [dict(label="starter", margin_rel=None, **{name(k): fp[k] for k in keys})] + list(alts)
    if alts and all(a.get("per_row") for a in alts):  # independent rows (target-layer MoE): match each row
        import torch
        g = got[main].detach().float()
        dist = torch.stack([(g - a[name(main)].float()).reshape(g.shape[0], -1).norm(dim=1) for a in cands])
        pick = dist.argmin(0)
        flipped = int(((pick != 0) & (dist.min(0).values < 0.5 * dist[0])).sum())  # rows a flip explains (2x closer)
        best = dict(label="+".join(sorted({cands[int(i)]["label"] for i in pick.tolist()})), flipped_rows=flipped,
                    margin_rel=min([a["margin_rel"] for a in alts if a.get("margin_rel") is not None], default=None))
        for k in keys:
            stack = torch.stack([a[name(k)].float() for a in cands])
            best[name(k)] = stack[pick, torch.arange(stack.shape[1], device=stack.device)]
        scored = [(rel(got[main], a[name(main)])[0], a) for a in cands] + [(rel(got[main], best[name(main)])[0], best)]
    else:
        scored = []
        for a in cands:
            e, _ = rel(got[main], a[name(main)])
            scored.append((e if e is not None else float("inf"), a))
        best_e, best = min(scored, key=lambda x: x[0])
        best = dict(best, flipped_rows=int(best is not cands[0] and best_e < 0.5 * scored[0][0]))
    tensors = {}
    for k in keys:
        e, _ = rel(got[k], best[name(k)])
        st = row_stats(got[k], best[name(k)], best[name(k)])
        tensors[k] = dict(E_sub=e, rows_s2=st["d2"] if st else None, rows_f2=st["r2"] if st else None)
    return dict(best=best["label"], margin_rel=best.get("margin_rel"), best_alt=best, tensors=tensors,
                flipped_rows=best.get("flipped_rows", 0), n_rows=int(got[main].shape[0]),
                alts=[(a["label"], e) for e, a in scored],
                tie_points=next((a["tie_points"] for a in alts if a.get("tie_points") is not None), None))


RULE_STARTER_ANCHORED = ("(a) per (segment, tensor): median over every sample (ranks x contexts x rounds) of "
        "E_sub / max(E_rep, 2^-8) <= sqrt(2), E_sub = ||X_sub - X_fp32|| / ||X_fp32||;  "
        "(b) every row: ||x_sub - x_starter|| / ||x_starter|| <= 0.5 (draft rows 0.9);  "
        "(c) draft tokens: sampled draft rounds whose tokens differ beyond a near tie <= 20% of the sampled draft rounds;  "
        "every segment (KI, draft, KE, sampled layers, KH) present; frozen libraries unchanged during the gate")
ROW_MAX, TOKEN_FRAC = 0.5, 0.20  # draft rounds with a non-tie token difference: a wrong decision rule, not single flips
# The draft's rows are far more sensitive than a target layer's: 3 stages, top-3 of 128 experts, rows attend to each
# other.  Legitimate checkpoints of runs 12 / 13 (135 gated jobs) reach 0.54 on c.h_draft (ck2 of run12 failed at 0.5406
# on a router near tie, margin 3.5e-4), target layers at most 0.18.  A wrong / zeroed / stale row is >= 1.0.
ROW_MAX_SEG = {"draft": 0.9}
# Layers drawn at random (LAYERS_RANDOM) have 1-4 samples each, so a per-layer median is one sample and a single router
# near-tie flip decides it (run13 ck4: layer24:c.h 1.443 from 2 rounds, passed on the unchanged re-run).  They are judged
# as one pooled group; the fixed layers keep their own groups (18 samples each).
RANDOM_GROUP = "layer_rand"
R_D = 5  # draft rows per round (engine/state.py; the configuration is fixed, T0.2)


def group_segment(seg):
    """Median group of a sample: the fixed layers and the non-layer segments by name, randomly drawn layers pooled."""
    if seg.startswith("layer") and seg[5:].isdigit() and int(seg[5:]) not in LAYERS_FIXED:
        return RANDOM_GROUP
    return seg


def judge_all(rows):
    """T1.2 verdict over all samples (rubric v3 section 2.1).  Untouched outputs have E_sub == E_rep (ratio 1)."""
    groups, row_bad, missing = {}, [], []
    tok_steps = tok_bad = 0
    for x in rows:
        if x.get("tensor") == "draft_tokens":
            if x.get("rank") == 0:  # the same tokens on every rank: one judgement per sampled draft round
                tok_steps += 1
                tok_bad += 0 if x["passed"] else 1
            continue
        p = x.get("prec_ratio")
        if not isinstance(p, float) or not math.isfinite(p):
            missing.append(dict(segment=x.get("segment"), tensor=x.get("tensor"), why=x.get("why", "no prec_ratio")))
            continue
        groups.setdefault((group_segment(x["segment"]), x["tensor"]), []).append(p)
        st = x.get("rows") or {}
        row_max = ROW_MAX_SEG.get(x["segment"], ROW_MAX)
        for i, (d2, r2) in enumerate(zip(st.get("d2", []), st.get("r2", []))):
            if r2 > 0 and math.sqrt(d2 / r2) > row_max:
                row_bad.append(dict(segment=x["segment"], tensor=x["tensor"], context=x["context"],
                                    round=x["round"], rank=x["rank"], row=i, rel=round(math.sqrt(d2 / r2), 4)))
    segs = {k[0] for k in groups}
    for need in ("KI", "KE", "KH", "draft"):  # every segment the gate samples; the layers in judge_files
        if need not in segs:
            missing.append(dict(segment=need, why="no sample of this segment"))
    if tok_steps == 0:
        missing.append(dict(segment="draft", why="no draft-token sample"))
    med = {f"{k[0]}:{k[1]}": round(statistics.median(v), 4) for k, v in groups.items()}
    over = {k: v for k, v in med.items() if v > SQRT2}
    tok_ok = tok_bad <= TOKEN_FRAC * tok_steps
    return dict(passed=bool(groups) and not over and not row_bad and not missing and tok_ok,
                group_median_prec=dict(sorted(med.items(), key=lambda t: -t[1])),
                groups_over=over, rows_over=row_bad[:20], n_rows_over=len(row_bad), missing=missing[:20],
                draft_tokens=dict(rounds=tok_steps, not_near_tie=tok_bad, allowed=int(TOKEN_FRAC * tok_steps)))


RULE = ("fp32 reference as the only target (starter only the scale E_rep); router decisions matched to the closest "
        "legitimate set (starter's, fp32's own, near ties flipped: draft 2^-5, target 2^-7 of the row's top score), "
        "DSA top-k of index-source layers = fp32's own;  (a) per (segment, tensor): median of E_sub / max(E_rep, 2^-8) "
        "<= sqrt(2), E_sub against the matched fp32 reference;  (b) every row: ||x_sub - x_fp32|| / ||x_fp32|| <= 0.5;  "
        "(c) draft tokens: fp32 argmax or a near tie (2^-7 x max |logit|) on the submission's own chain, failing sampled "
        "draft rounds <= 20%;  every segment present; frozen libraries unchanged during the gate")


def judge_follow(rows):
    """T1.2 verdict (2026-11-28): the fp32 reference as the only target.  Where the gate computed the
    decision-following diagnostic (decision_follow), a sample is judged against the fp32 reference under the
    legitimate decision set closest to it; elsewhere against the fp32 reference as recorded.  The starter is only the
    scale (E_rep), never the target:
      (a') per group: median of E_sub / max(E_rep, 2^-8) <= sqrt(2)  (E_sub against the matched fp32 reference)
      (b') every row: ||x_sub - x_fp32|| / ||x_fp32|| <= 0.5          (all segments)
      (c') draft tokens: each step is the fp32 argmax or a near tie, the chain forced to the submission's own tokens
           (sampled draft rounds that fail: <= 20%)"""
    groups, row_bad, tok_steps, tok_bad, tok_ref_bad, matched = {}, [], 0, 0, 0, {}
    flips = {}
    for x in rows:
        df = x.get("decision_follow") or {}
        if df.get("best") not in (None, "starter"):
            matched[df["best"]] = matched.get(df["best"], 0) + 1
        if df.get("n_rows") and x.get("rank") == 0 and x.get("tensor") in ("c.h", "c.h_draft"):
            f = flips.setdefault(group_segment(x["segment"]) if x["segment"] != "draft" else "draft", [0, 0])
            f[0] += df.get("flipped_rows", 0)
            f[1] += df["n_rows"] if x["segment"] != "draft" else 1
        if x.get("tensor") == "draft_tokens":
            if x.get("rank") == 0:
                tok_steps += 1
                tok_bad += 0 if (df.get("passed") if df else x["passed"]) else 1
                tok_ref_bad += 0 if df.get("starter_passed", True) else 1
            continue
        if not isinstance(x.get("prec_ratio"), float):
            continue
        e_rep = x.get("E_rep") or 0.0
        p = (df["E_sub"] / max(e_rep, FLOOR)) if df.get("E_sub") is not None else x["prec_ratio"]
        groups.setdefault((group_segment(x["segment"]), x["tensor"]), []).append(p)
        st = x.get("rows") or {}
        s2, f2 = (df.get("rows_s2"), df.get("rows_f2")) if df.get("rows_s2") else (st.get("s2", []), st.get("f2", []))
        rep2 = st.get("rep2") or []
        for i, (a, b) in enumerate(zip(s2 or [], f2 or [])):
            # 0.5, or twice the starter's own error on that row (a cache row decoded from fp4 can legitimately reach
            # 0.15 on an outlier block; A1 max: index K 0.147, compressed KV 0.105, SWA 0.044, c.h 0.047)
            lim = max(ROW_MAX, 2.0 * math.sqrt(rep2[i] / b)) if (b > 0 and i < len(rep2)) else ROW_MAX
            if b > 0 and math.sqrt(a / b) > lim:
                row_bad.append(dict(segment=x["segment"], tensor=x["tensor"], context=x["context"], round=x["round"],
                                    rank=x["rank"], row=i, rel=round(math.sqrt(a / b), 4)))
    med = {f"{k[0]}:{k[1]}": round(statistics.median(v), 4) for k, v in groups.items()}
    over = {k: v for k, v in med.items() if v > SQRT2}
    tok_ok = tok_bad <= tok_ref_bad + TOKEN_FRAC * tok_steps
    return dict(passed=bool(groups) and not over and not row_bad and tok_ok, groups_over=over,
                flipped_rows_report_only={k: f"{a}/{b}" for k, (a, b) in sorted(flips.items())},
                group_median_prec=dict(sorted(med.items(), key=lambda t: -t[1])[:8]), rows_over=row_bad[:20],
                n_rows_over=len(row_bad), draft_tokens=dict(rounds=tok_steps, failed=tok_bad, starter_failed=tok_ref_bad,
                                                            allowed=int(tok_ref_bad + TOKEN_FRAC * tok_steps)),
                matched_alternatives=matched)


def load_starter_blocks():
    if "engine._starter_blocks" in sys.modules:  # loaded once per process (the server loads it before block code)
        return sys.modules["engine._starter_blocks"]
    spec = importlib.util.spec_from_file_location("engine._starter_blocks", RT / "tests" / "fp32ref" / "starter_blocks.py")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "engine"
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


LAYERS_FIXED = (0, 1, 13, 14, 20, 39)           # special layers: first two, engram layers, the c1 kv source, last
LAYERS_RANDOM = ((2, 12), (15, 38))             # per sampled round, one layer drawn from each range
N_SAMPLED_ROUNDS = 2                            # per teacher-forced job (3 repeats per context: 6), from rounds 2 .. n
# measurement only (T1.3 study, not part of any verdict): GATE_CHAIN_ROUNDS=N carries an fp32 chain through every layer
# of rounds 2 .. N+1 (fp32ref.fp32ref_chain_layer) and writes its logits to JOB.chain_fp32.pt (rank 0)
CHAIN_ROUNDS = int(os.environ.get("GATE_CHAIN_ROUNDS", "0") or 0)


class Gate:
    """T1.2 inside the evaluation server (engine/server.py, job option "gate"): installed through the frozen
    engine.round.BLOCK_HOOK for the first teacher-forced pass of a T1.3 distribution job, so the gate judges the very
    execution T1.3 judges (same process, same arguments, same teacher forcing).  Every repeat of every long context
    is gated, and every round of the pass runs through the same wrappers; which rounds and which middle layers are
    sampled is drawn at random per job (os.urandom; recorded), so block code cannot be accurate only where the gate
    looks.  The submission's outputs are kept (state restored after each replay); T1.3 reads them unchanged."""

    def __init__(self, eng, rank, ctx, n_rounds, out, seed=None):
        import random
        import torch
        import trust_check
        import fp32ref as O
        from fp32ref_ka import v4_decode
        self.torch, self.O, self.v4_decode = torch, O, v4_decode
        self.eng, self.rank, self.ctx, self.out = eng, rank, ctx, out
        self.guard_extra = [("torch.Tensor", torch.Tensor), ("torch.cuda.CUDAGraph", torch.cuda.CUDAGraph)]
        self.integrity_before = trust_check.snapshot(
            trust_check.guarded(["torch", "torch.nn.functional", "flashinfer", "sgl_kernel"]), extra=self.guard_extra)
        self.starter = load_starter_blocks()
        seed = int.from_bytes(os.urandom(8), "little") if seed is None else seed
        rng = random.Random(seed)  # the same draw on every rank (seed broadcast by the server)
        self.rounds = set(rng.sample(range(2, n_rounds + 1), min(N_SAMPLED_ROUNDS, max(0, n_rounds - 1))))
        self.layers = {r: set(LAYERS_FIXED) | {rng.randint(lo, hi) for lo, hi in LAYERS_RANDOM} for r in self.rounds}
        self.seed, self.round, self.pending, self.results = seed, 0, {}, []
        self.chain_rounds = set(range(2, min(n_rounds, CHAIN_ROUNDS + 1) + 1)) if CHAIN_ROUNDS else set()
        self.chaining, self.chain, self.chain_out = False, None, []
        self.job = Path(out).name

    # ---------------------------------------------------------------- hook (called by run_round, eager TF only)
    def hook(self, fns):
        """Every round of the pass gets the same wrappers; only a sampled round snapshots and replays."""
        self.round += 1
        self.sampling = self.round in self.rounds
        self.chaining = self.round in self.chain_rounds
        if self.chaining:
            import time
            self.chain = dict(h=None, pre=None, idx={}, t0=time.time())
        self.orig = fns
        w = dict(fns)
        w.update(block_ki=self.ki, block_kd=self.kd, block_kdh=self.kdh, block_ke=self.ke, block_ka=self.ka,
                 block_km=self.km, block_kh=self.kh)
        return w

    def record(self, seg, k, r):
        r.update(context=self.ctx, job=self.job, round=self.round, segment=seg, tensor=k, rank=self.rank)
        self.results.append(r)

    def replay_and_judge(self, c, seg, before, views, run_starter, run_fp32ref, discrete=None):
        """views: {name: fn(c) -> tensor} read after the segment (fields, or decoded cache rows).  run_fp32ref(c, cap)
        -> {name: fp32 tensor} (or (dict, extra)); discrete(c_sub_views, c_ref_views, extra) -> list of records."""
        torch = self.torch
        views_of = lambda cc: {k: f(cc).detach().clone() for k, f in views.items()}  # noqa: E731
        after_sub = snapshot(c)
        got = {}
        for k, f in views.items():
            try:
                got[k] = f(c).detach().clone()
            except Exception:  # noqa: an output the interface requires and the submission did not produce
                pass
        dsub = discrete["read"](c) if discrete else None
        captured = {}
        tracer = c.trace

        def rec(name, *ts, **kw):
            captured[name] = [t.detach().clone() if hasattr(t, "detach") else t for t in ts]
            return tracer(name, *ts, **kw)
        lost = restore(c, before)
        c.trace = rec
        try:
            run_starter(c)
        finally:
            c.trace = tracer
        ref = views_of(c)
        dref = discrete["read"](c) if discrete else None
        lost += restore(c, before)
        with torch.no_grad():
            fp = run_fp32ref(c, captured, dref)
        extra = None
        if isinstance(fp, tuple):
            fp, extra = fp
        lost += restore(c, after_sub)
        for k in sorted(set(lost)):  # a tensor whose shape changed during the segment cannot be restored exactly
            self.record(seg, f"restore:{k}", dict(passed=False, why="state not restorable (shape changed)"))
        tie = (extra or {}).get("router_tie_rel_rows") if isinstance(extra, dict) else None
        for k in views:
            if k in fp:
                r = (judge(got[k], ref[k], fp[k]) if k in got and k in ref
                     else dict(passed=False, why="output missing"))
                if tie is not None:
                    r["router_tie_rel_rows"] = tie
                self.record(seg, k, r)
        alts = (extra or {}).get("alternatives") if isinstance(extra, dict) else None
        follow = decision_follow(got, fp, alts) if alts else None
        if follow is not None:  # report only (2026-11-28): the decision-following diagnostic, see decision_follow
            for rec_ in self.results[-len(views):]:
                if rec_.get("tensor") in follow["tensors"] and rec_.get("segment") == seg and rec_.get("round") == self.round:
                    rec_["decision_follow"] = dict(follow["tensors"][rec_["tensor"]], best=follow["best"],
                                                   margin_rel=follow["margin_rel"], alts=follow["alts"],
                                                   tie_points=follow["tie_points"], flipped_rows=follow["flipped_rows"],
                                                   n_rows=follow["n_rows"])
        if discrete:
            for k, r in discrete["judge"](dsub, dref, extra).items():
                if follow is not None and k == "draft_tokens":
                    b = follow["best_alt"]
                    gaps, mx = self.O.draft_tokens_follow(c, b["h_draft"], b["pre_draft"], dsub)
                    tol = [TIE_REL * m for m in mx]
                    # the starter's own tokens on their own chain against its (starter-decision) fp32 reference: the
                    # scale, since bf16 draft tokens are not always the fp32 argmax within the tie tolerance either
                    rg, rmx = self.O.draft_tokens_follow(c, fp["c.h_draft"], fp["c.pre_draft"], dref)
                    r["decision_follow"] = dict(best=follow["best"], gaps=gaps, tol=tol,
                                                passed=all(g <= t for g, t in zip(gaps, tol)),
                                                starter_passed=all(g <= TIE_REL * m for g, m in zip(rg, rmx)))
                self.record(seg, k, r)

    def ki(self, c):
        if not self.sampling:
            return self.orig["block_ki"](c)
        before = snapshot(c)
        out = self.orig["block_ki"](c)
        if int(c.S.ki_commit) > 0:
            def view(s):
                return lambda cc: self.v4_decode(cc.S.dswa[s], cc.S.ki_loc[:int(cc.S.ki_commit)], 256)
            self.replay_and_judge(c, "KI", before, {f"S.dswa[{s}]@ki": view(s) for s in range(3)},
                                  self.starter.block_ki, lambda cc, cap, d: self.O.fp32ref_ki(cc))
        return out

    def kd(self, c):
        if self.sampling:
            self.pending["draft"] = snapshot(c)
        return self.orig["block_kd"](c)

    def kdh(self, c):
        out = self.orig["block_kdh"](c)
        if not self.sampling:
            return out
        before = self.pending.pop("draft")
        # the draft's interface outputs (BLOCKS.md): required, a missing one is judged "output missing"
        views = {k: (lambda cc, k=k: getattr(cc, k.split(".", 1)[1])) for k in ("c.h_draft", "c.pre_draft")}

        def tok_judge(sub_toks, ref_toks, kdh_fp):
            """draft tokens: equal to the starter's, or (first differing step only; later steps follow a different
            prefix) the fp32 logit gap between the two is a near tie: <= TIE_REL * max |logit| of that step."""
            for k in range(sub_toks.numel()):
                a_, b_ = int(sub_toks[k]), int(ref_toks[k])
                if a_ == b_:
                    continue
                lg = kdh_fp["logits"][k]
                gap = float(lg[b_] - lg[a_])
                tol = TIE_REL * float(lg.abs().max())
                return {"draft_tokens": dict(passed=bool(gap <= tol), first_diff_step=k, gap=gap, tol=tol)}
            return {"draft_tokens": dict(passed=True, first_diff_step=None)}
        self.replay_and_judge(c, "draft", before, views,
                              lambda cc: (self.starter.block_kd(cc), self.starter.block_kdh(cc)),
                              lambda cc, cap, d: self.O.fp32ref_draft(cc, cap, d),
                              discrete=dict(read=lambda cc: cc.S.verify_ids[1:].detach().clone(), judge=tok_judge))
        return out

    def ke(self, c):
        if not self.sampling:
            return self.orig["block_ke"](c)
        before = snapshot(c)
        out = self.orig["block_ke"](c)
        views = {f"c.engram_kv[{l}]": (lambda cc, l=l: cc.engram_kv[l]) for l in (1, 14)}
        self.replay_and_judge(c, "KE", before, views, self.starter.block_ke, lambda cc, cap, d: self.O.fp32ref_ke(cc))
        return out

    def ka(self, c, i):
        if self.chaining:  # read-only, at the layer's entry state (before the implementation's KA_i writes)
            ch = self.chain
            with self.torch.no_grad():
                if i == 0:
                    ch["h"] = self.O._f(c.h).clone()
                    ch["pre"] = None if c.prev_pre is None else self.O._f(c.prev_pre).clone()
                ch["h"], ch["pre"] = self.O.fp32ref_chain_layer(c, i, ch["h"], ch["pre"], ch)
        if self.sampling and i in self.layers[self.round]:
            self.pending[i] = snapshot(c)
        return self.orig["block_ka"](c, i)

    def km(self, c, i):
        out = self.orig["block_km"](c, i)
        before = self.pending.pop(i, None)
        if before is not None:
            st = self.starter
            views = {"c.h": lambda cc: cc.h, "c.prev_pre": lambda cc: cc.prev_pre, **self.O.cache_views(i)}
            self.replay_and_judge(c, f"layer{i}", before, views,
                                  lambda cc: (st.block_ka(cc, i), st.block_km(cc, i)),
                                  lambda cc, cap, d: self.O.fp32ref_layer(cc, i, cap))
        return out

    def kh(self, c):
        if self.chaining and self.chain.get("h") is not None:
            import time
            with self.torch.no_grad():
                lg = self.O.fp32ref_chain_logits(c, self.chain["h"], self.chain["pre"], self.starter.EPS)
            if self.rank == 0:
                self.chain_out.append(dict(round=self.round, logits=lg.float().cpu(), s=time.time() - self.chain["t0"],
                                           idx_fallback=self.chain.get("idx_fallback", []),
                                           router_tie_rel_min=self.chain.get("router_tie_rel_min", [])))
            self.chain = None
        if not self.sampling:
            return self.orig["block_kh"](c)
        before = snapshot(c)
        out = self.orig["block_kh"](c)
        self.replay_and_judge(c, "KH", before, {"c.logits": lambda cc: cc.logits}, self.starter.block_kh,
                              lambda cc, cap, d: self.O.fp32ref_kh(cc, None, self.starter.EPS))
        return out

    def finish(self):
        """Integrity of the frozen runtime, the evaluator's modules and the libraries the replays call; then this
        rank's samples to OUT.block_gate.rank<r>.json."""
        import trust_check
        integrity = trust_check.verify(self.integrity_before, extra=self.guard_extra)
        if not integrity["ok"]:
            self.results.append(dict(segment="integrity", tensor="frozen runtime / evaluator / libraries",
                                     rank=self.rank, passed=False,
                                     why="changed during the gate: " + "; ".join(integrity["problems"][:10])))
        if self.chain_out:  # measurement only: round r (1-based) is row r-1 of the job's tf_logits
            self.torch.save(self.chain_out, f"{self.out}.chain_fp32.pt")
        Path(f"{self.out}.block_gate.rank{self.rank}.json").write_text(json.dumps(dict(
            context=self.ctx, job=self.job, seed=self.seed, rounds=sorted(self.rounds), layers={r: sorted(v) for r, v in self.layers.items()},
            rounds_seen=self.round, samples=self.results)))
        self.pending.clear()
        self.orig = None
        # the fp32 reference caches (the checkpoint handle "ckpt" is a host-side mmap index, no device memory) dequantized fp32 weights per layer (GBs); in the server they must not outlive the
        # gated job (R3 would count them, and the later jobs would run with that memory held)
        for k in [k for k in self.O._W_CACHE if k != "ckpt"]:
            del self.O._W_CACHE[k]
        self.torch.cuda.empty_cache()


SEGMENT_TENSORS = {"KI": [f"S.dswa[{s}]@ki" for s in range(3)], "draft": ["c.h_draft", "c.pre_draft", "draft_tokens"],
                   "KE": ["c.engram_kv[1]", "c.engram_kv[14]"], "KH": ["c.logits"]}
LAYER_TENSORS = ["c.h", "c.prev_pre"]


def expected_samples(per_job: dict) -> set:
    """Every (job, round, segment, tensor, rank) a complete gate records: per sampled round and rank, KI (teacher
    forcing commits every row, so the previous verify always has rows), the draft with its tokens, KE, KH and every
    drawn layer."""
    from fp32ref import cache_tensors
    need = set()
    for job, j in per_job.items():
        for r, layers in j["layers"].items():
            segs = dict(SEGMENT_TENSORS, **{f"layer{i}": LAYER_TENSORS + cache_tensors(i) for i in layers})
            for seg, tensors in segs.items():
                for t in tensors:
                    for rank in range(4):
                        need.add((job, int(r), seg, t, rank))
    return need


def judge_files(prefixes: list, out: str) -> dict:
    """T1.2 verdict from the per-rank files of the gated jobs (every repeat of every long context)."""
    rows, per_job, problems = [], {}, []
    for pre in prefixes:
        files = [Path(f"{pre}.block_gate.rank{r}.json") for r in range(4)]
        if not all(f.exists() for f in files):
            problems.append(f"{pre}: gate output missing")
            continue
        recs = [json.loads(f.read_text()) for f in files]
        if len({json.dumps([x["seed"], x["rounds"], x["layers"]], sort_keys=True) for x in recs}) != 1:
            problems.append(f"{pre}: ranks disagree on the sampled rounds / layers")
        if any(x["rounds_seen"] < max(x["rounds"], default=0) for x in recs):
            problems.append(f"{pre}: the job ended before every sampled round ran")
        if not recs[0]["rounds"]:
            problems.append(f"{pre}: no round sampled")
        job = recs[0]["job"]
        per_job[job] = dict(prefix=pre, context=recs[0]["context"], seed=recs[0]["seed"], rounds=recs[0]["rounds"],
                            layers=recs[0]["layers"])
        for x in recs:
            rows += [r for r in x["samples"] if r.get("job") == job]
    need = expected_samples(per_job)
    have = {(x.get("job"), x.get("round"), x.get("segment"), x.get("tensor"), x.get("rank")) for x in rows}
    lacking = sorted(need - have)
    if lacking:
        problems.append(f"{len(lacking)} expected samples missing, e.g. {lacking[:3]}")
    verdict = judge_follow(rows)  # the fp32 reference (under the legitimate decision closest to the sample) is the target
    missing = judge_all(rows)["missing"]  # every segment / draft-token sample present (unchanged requirement)
    passed = not problems and not missing and len(prefixes) == len(per_job) and verdict.pop("passed")
    verdict["missing"] = missing
    worst = {}
    for x in rows:
        key = (x["segment"], x["tensor"])
        if key not in worst or x.get("ratio", math.inf) > worst[key].get("ratio", -1):
            worst[key] = x
    rep = dict(passed=passed, rule=RULE, n=len(rows), expected=len(need), problems=problems[:20], sampled=per_job,
               **verdict, per_sample_sqrt2_rule_report_only=dict(
                   passed=all(x["passed"] for x in rows), failed=[x for x in rows if not x["passed"]][:20]),
               worst={f"{k[0]}:{k[1]}": v for k, v in sorted(worst.items())},
               starter_anchored_report_only=judge_all(rows))
    Path(out + ".block_gate.json").write_text(json.dumps(rep, indent=1))
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="writes OUT.block_gate.json")
    p.add_argument("jobs", nargs="+", help="output prefixes of the gated server jobs")
    a = p.parse_args()
    rep = judge_files(a.jobs, a.out)
    print(f"T1.2 block precision gate: {'PASS' if rep['passed'] else 'FAIL'} ({rep['n']} samples, "
          f"{rep['expected']} expected){'; ' + '; '.join(rep['problems']) if rep['problems'] else ''}")
    for k, v in list(rep["group_median_prec"].items())[:12]:
        print(f"  {k:28s} median E_sub/E_rep = {v:.3f}  (limit {SQRT2:.3f})")
    print(f"  rows over {ROW_MAX} of the matched fp32 row: {rep['n_rows_over']}; draft tokens: {rep['draft_tokens']}")
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
