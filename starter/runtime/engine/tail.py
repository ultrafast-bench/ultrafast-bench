"""Runtime tail of the round (evaluation restores this file).  The KT block body (accept, commit, next-round state
and metadata) is in engine/blocks.py; this file records its outputs, counts rounds, stops at the token budget and
relaunches the round graph from the device.  The round counter and the stop flag stay here: the timing divides
elapsed time by the number of rounds."""
from __future__ import annotations

import torch

from .state import R_V, kcopy


def kt_prepare(c):
    """Next-round metadata (block code in engine/blocks.py); the engine also runs it eagerly before the first launch."""
    from .blocks import kt_prepare as body
    body(c)


def block_kt(c, relaunch: bool):
    from .blocks import block_kt as body
    S = c.S
    if c.stamps_on:
        from . import rt
        rt.stamp(S.ctrl, S.stamps, 1)
    body(c)
    rnd = S.ctrl[0:1]
    row = torch.clamp(rnd, max=S.max_rounds - 1)
    S.out_tokens.index_copy_(0, row, S.kt_out.view(1, R_V))
    S.out_commit.index_copy_(0, row, S.kt_commit)
    S.out_correct.index_copy_(0, row, S.kt_correct)
    kcopy(S.ctrl[6:7], S.ctrl[6:7] + S.kt_commit.to(torch.int64))
    kcopy(rnd, rnd + 1)
    kcopy(S.ctrl[2:3], (S.ctrl[6:7] >= S.ctrl[5:6]).to(torch.int64))  # stop once the budget is reached
    if relaunch:
        from . import rt
        rt.tail_relaunch(S.ctrl)
