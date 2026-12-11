"""Round driver and per-round context: runtime, not an optimizable block (evaluation restores this file).
Ctx carries what a block may read besides its weights; Tracer is the test instrumentation (device-side per-round
trace); run_round fixes the block order.  Block bodies: engine/blocks.py; KT: engine/tail.py."""
from __future__ import annotations

import torch

from . import kern_rt as K
from .state import R_D, R_V, VLOC, State


class Ctx:
    """Everything a block may read besides its own weights: static state, comms, rank geometry,
    and the cross-block activations of the current round."""

    def __init__(self, S: State, W, comms: K.Comms, rank: int, world: int, engram_hasher):
        self.S, self.W, self.C = S, W, comms
        self.rank, self.world = rank, world
        self.v0 = rank * VLOC
        self.eh = engram_hasher
        # round activations (graph-pool tensors under capture)
        self.h = None
        self.prev_pre = None
        self.pre_attn = None
        self.engram_kv = {}
        self.aux = []
        self.trace = Tracer(S, 0)
        self.stamps_on = True
        self.force_verify = self.force_bonus = None  # teacher-forced evaluation (eager only, never captured)
        self.tf_draft_frozen = None  # the draft's proposals under teacher forcing, recorded by run_round (frozen)
        rows = (R_D, R_V)
        self.n_real = {r: torch.full((1,), r, dtype=torch.int32, device=S.dev) for r in rows}
        self.tune_tokens = {r: 1 << (r - 1).bit_length() for r in rows}
        from flashinfer.fused_moe import RoutingMethodType
        self.topk_routing_method = int(RoutingMethodType.TopK)


class Tracer:
    """Per-round device-side trace: buffer[name] is [max_rounds, ...], written at row ctrl[0].
    level 0 = off, 1 = discrete decisions (router ids, attention index sets), 2 = + floats."""

    DISCRETE = ("router", "attn_idx")

    def __init__(self, S, level):
        import os
        self.S, self.level, self.bufs = S, level, {}
        self.only = tuple(x for x in os.environ.get("NMB_TRACE_ONLY", "").split(",") if x)  # e.g. "logits"

    def __call__(self, name, *ts):
        if self.level == 0 or (self.level == 1 and not any(d in name for d in self.DISCRETE)):
            return
        if self.only and not name.startswith(self.only):
            return
        row = torch.clamp(self.S.ctrl[0:1], max=self.S.max_rounds - 1)
        for j, t in enumerate(ts):
            key = f"{name}#{j}"
            if key not in self.bufs:
                # persistent across rounds -> must not come from a graph's private pool (memory there is
                # reused by the round's temporaries on every replay); allocate in an eager round first
                assert not torch.cuda.is_current_stream_capturing(), f"trace buffer {key} allocated during capture"
                self.bufs[key] = torch.empty((self.S.max_rounds,) + tuple(t.shape), dtype=t.dtype, device=t.device)
            self.bufs[key].index_copy_(0, row, t.unsqueeze(0))


BLOCK_HOOK = None  # evaluator only (T1.2, tests/block_gate.py): wraps the block functions of teacher-forced rounds


def run_round(c: Ctx, rec=None, relaunch=False):
    """One speculative round in block order; rec.mark(name) closes a block during capture."""
    from .blocks import block_ka, block_kd, block_kdh, block_ke, block_kh, block_ki, block_km, target_embed
    if BLOCK_HOOK is not None and c.force_verify is not None and rec is None:
        f = BLOCK_HOOK(dict(block_ki=block_ki, block_kd=block_kd, block_kdh=block_kdh, block_ke=block_ke,
                            block_ka=block_ka, block_km=block_km, block_kh=block_kh))
        block_ki, block_kd, block_kdh, block_ke = f["block_ki"], f["block_kd"], f["block_kdh"], f["block_ke"]
        block_ka, block_km, block_kh = f["block_ka"], f["block_km"], f["block_kh"]
    from .tail import block_kt
    mark = rec.mark if rec is not None else (lambda n: None)
    block_ki(c)
    mark("KI")
    block_kd(c)
    mark("KD")
    block_kdh(c)
    mark("KDH")
    if c.force_verify is not None:  # teacher forcing (eager only, never captured): done here, in frozen code, so the
        # draft acceptance the evaluation reads cannot be rewritten by later block code (T1.3 / T1.4)
        c.tf_draft_frozen = c.S.verify_ids[1:].clone()  # what the draft proposed on the forced prefix
        c.S.verify_ids.copy_(c.force_verify)
    target_embed(c)
    block_ke(c)
    mark("KE")
    for i in range(len(c.W.layers)):
        block_ka(c, i)
        mark(f"KA{i}")
        block_km(c, i)
        mark(f"KM{i}")
    block_kh(c)
    mark("KH")
    block_kt(c, relaunch)
    mark("KT")
