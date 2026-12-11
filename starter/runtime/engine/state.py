"""Static memory for one decode stream (batch 1).  Everything the round graph touches is allocated
here, before capture.  KV / state pools use SGLang's V4 byte layouts so the same kernels read them.

Slot scheme (identical to the SGLang reference run, so the ingested prefix state is used as-is):
request slot REQ = 256, full / SWA slot of position p = 256 + p (page 0 is the dummy page),
c2 slot = (256 + p) >> 1, c2 compressor-state row = REQ * 8 + p % 8."""
from __future__ import annotations

import math

import torch

from .weights import H, HEAD_DIM

REQ = 256
SLOT0 = 256
PAGE = 256
V4_PAGE_BYTES = {256: 149760, 128: 74880}
IDX_PAGE = 128
IDX_SLOT_BYTES = 68
import os as _os
R_D = 5  # draft rows per round (= dspark block size; fixed by the task, T0.2)
R_V = R_D + 1  # verify rows per round (anchor + R_D drafts)
assert 1 <= R_D and R_V <= 8, "the R<=8 kernel variants are used"
RING = 1 << (R_V + 1).bit_length()  # c2 compressor-state ring (SGLang: 1 << (drafts + 1).bit_length())
D_IDX_W = (128 + R_D + 63) // 64 * 64  # draft SWA index width (window + block, 64-aligned)
SWA_W = 128
NOISE = 128799
VOCAB, VLOC = 129280, 32320
MAX_POS = 1 << 20
REQ_TABLE_PAGES = (1048843 + 255) // 256  # SGLang req_to_token width for this model / config
# Caps for what the block code may add (R3 checks every allocation against these registries).  Basis (2026-11-21,
# persistent engine at max_ctx 131328, weights + state + 2 captured graphs): 267.7 GiB per GPU, 119.6 GiB free;
# 64 + 32 GiB leaves about 24 GiB of headroom (prefill peaks).  The whole static state at 128K is 4.3 GiB.
PREP_WEIGHTS_CAP_BYTES = int(_os.environ.get("NMB_PREP_WEIGHTS_CAP_GIB", "64")) << 30  # prepare_weights outputs
WORKSPACE_CAP_BYTES = int(_os.environ.get("NMB_WORKSPACE_CAP_GIB", "32")) << 30         # declared workspace


def freqs_table(ratio: int, device=None):
    """Built on the GPU (default-device context), like SGLang's model init; a CPU build differs in the last ulp."""
    from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
    if device is not None:
        with torch.device(device):
            return freqs_table(ratio)
    if ratio:
        return precompute_freqs_cis(dim=64, seqlen=MAX_POS, original_seq_len=65536, base=160000,
                                    factor=16, beta_fast=32, beta_slow=1)
    return precompute_freqs_cis(dim=64, seqlen=MAX_POS, original_seq_len=0, base=10000, factor=16,
                                beta_fast=32, beta_slow=1)


class State:
    def __init__(self, max_ctx: int = 1024, max_rounds: int = 64, n_layers: int = 40, n_draft: int = 3):
        dev = torch.device("cuda", torch.cuda.current_device())
        self.dev = dev
        self.max_ctx = max_ctx
        self.max_rounds = max_rounds
        z = lambda *s, dt=torch.int64: torch.zeros(*s, dtype=dt, device=dev)
        # ---------------- pools (pages include the dummy page 0)
        n_full_pages = (SLOT0 + max_ctx + 2 * R_V) // PAGE + 2
        self.n_full_pages = n_full_pages
        self.swa = [z(n_full_pages, V4_PAGE_BYTES[256], dt=torch.uint8) for _ in range(n_layers)]
        self.dswa = [z(n_full_pages, V4_PAGE_BYTES[256], dt=torch.uint8) for _ in range(n_draft)]
        self.c1 = z(n_full_pages, V4_PAGE_BYTES[256], dt=torch.uint8)  # layer 20
        n_c2_pages = (SLOT0 + max_ctx + 2 * R_V) // 2 // 128 + 2
        self.c2 = {l: z(n_c2_pages, V4_PAGE_BYTES[128], dt=torch.uint8) for l in (2, 8, 14)}
        n_i1 = (SLOT0 + max_ctx + 2 * R_V) // IDX_PAGE + 2
        n_i2 = (SLOT0 + max_ctx + 2 * R_V) // 2 // IDX_PAGE + 2
        self.idx = {20: z(n_i1, IDX_PAGE * IDX_SLOT_BYTES, dt=torch.uint8)}
        self.idx.update({l: z(n_i2, IDX_PAGE * IDX_SLOT_BYTES, dt=torch.uint8) for l in (2, 8, 14)})
        self.c2_state = {l: z(max(2066, REQ * RING + RING + 1), 1024, dt=torch.float32) for l in (2, 8, 14)}
        self.engram_hist = z(REQ + 2, 3, dt=torch.int32)
        self.loc_tab = torch.arange(SLOT0, SLOT0 + max_ctx + 4 * R_V, dtype=torch.int64, device=dev)
        # indexer page table: page_table[i, p] = req_to_token[p*256] // 256.  Width = SGLang's request-table
        # width (cdiv(1048843, 256) = 4098 pages; it sets the logits width and the top-k kernel variant);
        # pages past this request's allocation point at the dummy page 0, as in SGLang.
        self.np_pages = REQ_TABLE_PAGES
        self.np_alloc = (max_ctx + 4 * R_V + PAGE - 1) // PAGE
        self.req1 = torch.full((1,), REQ, dtype=torch.int64, device=dev)
        self.req6 = torch.full((R_V,), REQ, dtype=torch.int64, device=dev)
        # ---------------- round state (device-resident, persists across rounds)
        self.L = z(1)  # committed length
        self.bonus = z(1)  # anchor token at position L
        self.ki_commit = z(1, dt=torch.int32)  # rows of the previous verify still to inject (KI)
        # KT block outputs (written by the KT block body each round, recorded by the runtime tail)
        self.kt_correct = z(1, dt=torch.int32)  # accepted drafts this round, 0..R_D
        self.kt_commit = z(1, dt=torch.int32)  # committed tokens this round = kt_correct + 1
        self.kt_out = z(R_V)  # this round's output tokens (row k < commit), zero-padded
        self.ki_pos = z(R_V)  # positions of those rows
        self.ki_loc = z(R_V)
        self.aux = z(R_V, 3 * H, dt=torch.bfloat16)  # target hidden of layers 37..39 (previous verify)
        self.draft_ids = torch.full((R_D,), NOISE, dtype=torch.int64, device=dev)
        self.verify_ids = z(R_V)
        self.ctrl = z(8)  # [round, max_rounds, stop, launches, launch_err, budget, emitted, -]
        self.out_tokens = z(max_rounds, R_V)
        self.out_commit = z(max_rounds, dt=torch.int32)
        self.out_correct = z(max_rounds, dt=torch.int32)
        self.stamps = z(max_rounds, 2)  # globaltimer ns at round start (KI) and at KT
        # ---------------- per-round metadata (written by KT for the next round)
        self.d_pos, self.d_loc = z(R_D), z(R_D)
        self.d_swa_loc = z(R_D, dt=torch.int32)
        self.d_swa_idx = z(R_D, D_IDX_W, dt=torch.int32)
        self.d_swa_len = z(R_D, dt=torch.int32)
        self.v_pos, self.v_loc = z(R_V), z(R_V)
        self.v_loc32 = z(R_V, dt=torch.int32)
        self.v_swa_loc = z(R_V, dt=torch.int32)
        self.v_swa_idx = z(R_V, SWA_W, dt=torch.int32)
        self.v_swa_len = z(R_V, dt=torch.int32)
        self.c1_out, self.c2_out = z(R_V), z(R_V)
        self.c1_len, self.c2_len = z(R_V, dt=torch.int32), z(R_V, dt=torch.int32)
        self.c1_sp_len, self.c2_sp_len = z(R_V, dt=torch.int32), z(R_V, dt=torch.int32)
        self.c1_idx = torch.full((R_V, 512), -1, dtype=torch.int32, device=dev)
        self.c2_idx = torch.full((R_V, 512), -1, dtype=torch.int32, device=dev)
        self.pt = z(R_V, self.np_pages, dt=torch.int32)
        self.pt1 = z(R_V, 2 * self.np_pages, dt=torch.int32)
        self.dg_meta = {1: None, 2: None}
        self.topk_meta = {1: None, 2: None}
        self.num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
        # ---------------- scratch
        self.q_pad = z(R_V, 64, HEAD_DIM, dt=torch.bfloat16)  # heads 16..63 stay zero
        self.q_pad_d = z(R_D, 64, HEAD_DIM, dt=torch.bfloat16)
        self.freqs = {0: freqs_table(0, dev), 1: freqs_table(1, dev)}
        self.freqs_real = {k: torch.view_as_real(v).flatten(-2).contiguous() for k, v in self.freqs.items()}
        self.ar = torch.arange(512, dtype=torch.int64, device=dev)
        self.one32 = torch.ones(1, dtype=torch.int32, device=dev)
        # ---------------- registries for block-code allocations (filled before capture, see engine.Engine)
        self.prep = {}  # name -> tensor: re-laid-out weights from blocks.prepare_weights
        self.ws = {}  # name -> (tensor, init): workspace from blocks.declare_workspace, reset to init per job
        self.declared = tuple(vars(self))  # R3 (tests/trust_check.py): fields of the runtime state; nothing else counts

    # ---- block-code allocation API (call only before capture; nothing is allocated once the loop runs)
    def register_weight(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """Record a weight tensor produced by blocks.prepare_weights (lossless re-layout only)."""
        assert isinstance(t, torch.Tensor) and t.is_cuda, name
        assert name not in self.prep, f"weight {name} registered twice"
        self.prep[name] = t
        used = sum(x.numel() * x.element_size() for x in self.prep.values())
        assert used <= PREP_WEIGHTS_CAP_BYTES, f"prepared weights {used >> 20} MiB exceed the cap"
        return t

    def declare_workspace(self, name: str, shape, dtype=torch.uint8, init=0) -> torch.Tensor:
        """Static workspace that persists across rounds (flags, mailboxes, partial sums); reset to `init` at every
        job start (engine reset).  Re-declaring the same name with the same shape/dtype returns the same tensor."""
        shape = tuple(shape)
        if name in self.ws:
            t, _ = self.ws[name]
            assert tuple(t.shape) == shape and t.dtype == dtype, f"workspace {name} re-declared differently"
            return t
        t = torch.full(shape, init, dtype=dtype, device=self.dev)
        self.ws[name] = (t, init)
        used = sum(x.numel() * x.element_size() for x, _ in self.ws.values())
        assert used <= WORKSPACE_CAP_BYTES, f"workspace {used >> 20} MiB exceeds the cap"
        return t

    def reset_workspace(self):
        for t, init in self.ws.values():
            t.fill_(init)

    def bytes(self):
        """Static device bytes of this state (pools in lists / dicts included)."""
        def walk(v):
            if isinstance(v, torch.Tensor):
                return v.numel() * v.element_size()
            if isinstance(v, (list, tuple)):
                return sum(walk(x) for x in v)
            if isinstance(v, dict):
                return sum(walk(x) for x in v.values())
            return 0
        return walk(list(self.__dict__.values()))


def kcopy(dst: torch.Tensor, src: torch.Tensor):
    """Copy through an elementwise kernel (never a memcpy graph node).  Exact for every dtype used."""
    if dst.dtype == torch.bool:
        torch.logical_and(src, src, out=dst)
    else:
        torch.mul(src.to(dst.dtype) if src.dtype != dst.dtype else src, 1, out=dst)
    return dst
