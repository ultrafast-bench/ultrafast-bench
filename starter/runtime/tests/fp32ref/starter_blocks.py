# Frozen copy of the starter's engine/blocks.py: the reference implementation of the block precision gate T10
# (tests/block_gate.py).  Identical to the shipped engine/blocks.py except that it imports the frozen kern_rt.
# Regenerate with tools/sync_starter_blocks.py when the starter blocks change.
"""Block bodies (the part to optimize).  Each block is currently the SGLang v0.5.21 kernel sequence for that part of
the model, issued in order on one stream.  Block interfaces (inputs / outputs / weights / sync points) are fixed;
only the bodies change.  See BLOCKS.md.

Round order (one CUDA graph per rank, self-relaunched from KT), driven by engine/round.py (runtime):
  KI  -> KD -> KDH -> KE -> (KA_i, KM_i) x 40 -> KH -> KT
KT is a block too: block_kt (accept, commit, next-round state) and kt_prepare (next-round metadata) live here;
the runtime tail (engine/tail.py) only records the outputs, counts rounds, stops at the budget and relaunches.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import kern_rt as K  # frozen kernels: this copy is the starter as shipped, not the editable kern.py
from .round import Ctx  # runtime (engine/round.py)
from .state import D_IDX_W, IDX_PAGE, R_D, R_V, RING, SLOT0, SWA_W, VLOC, VOCAB, kcopy

KV_SRC = {2: 2, 8: 8, 14: 14, 20: 20}
ENGRAM = {1: 0, 14: 1}
AUX_LAYERS = (37, 38, 39)
EPS = K.EPS


# =========================================================================================
# One-time hooks (run by the engine after weight loading, before capture; optional)
# =========================================================================================
def prepare_weights(c: Ctx):
    """Re-lay out weights for the block kernels.  Lossless only: reorder, pad, concatenate, precompute derived
    constants; no precision change, pruning or approximation.  Register every new tensor with
    c.S.register_weight(name, t) and keep the original c.W unchanged (T1.1 checks it).  Starter: nothing."""


def declare_workspace(c: Ctx):
    """Declare static workspace that persists across rounds (cross-CTA flags, mailboxes, partial sums) with
    c.S.declare_workspace(name, shape, dtype, init); it is reset to `init` at every job start.  Starter: nothing."""


def kv_source_of(i: int) -> int:
    if 2 <= i <= 7:
        return 2
    if 8 <= i <= 13:
        return 8
    if 14 <= i <= 19:
        return 14
    return 20


def swa_view(buf):
    return buf.view(torch.float8_e4m3fn)[:, :256 * 584].view(buf.shape[0], 256, 1, 584)


# =========================================================================================
# KI -- draft input: main projection + norm of the previous verify's accepted rows, and the
# draft SWA-cache KV writes for all 3 draft layers.  Rows >= commit_len are skipped (loc -1).
# in:  S.aux [6,15360] (layers 37..39 hidden of last verify), S.ki_commit, S.ki_pos, S.ki_loc
# out: draft SWA caches; weights: mtp.0.main_proj/main_norm, mtp.{0,1,2}.attn.wkv/kv_norm
# =========================================================================================
def block_ki(c: Ctx):
    S, M = c.S, c.W.mtp
    if c.stamps_on:
        from . import rt
        rt.stamp(S.ctrl, S.stamps, 0)
    j = S.ar[:R_V]
    swa_loc = torch.where(j < S.ki_commit.to(torch.int64), S.ki_loc, -1).to(torch.int32)
    mp = K.mxfp8_linear(S.aux, M[0]["main_proj"])
    main_x = K.rmsnorm(mp, M[0]["main_norm"])
    kv_all = K.mxfp8_linear(main_x, c.W.commit_wkv)  # stacked wkv of the 3 draft layers, one GEMM
    for s in range(3):
        K.fused_k_norm_rope_flashmla(kv_all[:, s * 512:(s + 1) * 512], M[s]["attn"]["kv_norm"], EPS, S.freqs[0],
                                     S.ki_pos, swa_loc, S.dswa[s], 256, K.V4)


# =========================================================================================
# KD -- draft trunk: embedding of [bonus, noise x4] + 3 DSpark layers (block-non-causal SWA attention
# over the draft cache, MoE 128 experts top-3).  out: c.h_draft [5,4,5120], c.pre_draft
# =========================================================================================
def _draft_attention(c: Ctx, s: int, x):
    S, A = c.S, c.W.mtp[s]["attn"]
    kv = K.mxfp8_linear(x, A["wkv"])
    K.fused_k_norm_rope_flashmla(kv, A["kv_norm"], EPS, S.freqs[0], S.d_pos, S.d_swa_loc, S.dswa[s], 256, K.V4)
    q = K.mxfp8_linear(x, A["wq_a"])
    q = K.rmsnorm(q, A["q_norm"])
    q = K.mxfp8_linear(q, A["wq_b"]).view(R_D, 16, 512)
    K.fused_rope_inplace(q[..., -64:], None, S.freqs[0], positions=S.d_pos)
    qp = S.q_pad_d
    qp[:, :16].copy_(q)
    o = K.swapab_attention(qp.unsqueeze(1)[..., :16, :], swa_view(S.dswa[s]), S.d_swa_idx.unsqueeze(1),
                           S.d_swa_len, A["attn_sink"], None, None, None)
    o = o[:, :16, :]
    K.fused_rope_inplace(o[..., -64:], None, S.freqs[0], positions=S.d_pos, inverse=True)
    o = o.reshape(R_D, 2, 4096)
    o = K.wo_a_bf16_small_batch(o, A["wo_a"].view(2, 1024, 4096))
    o = K.mxfp8_linear(o.reshape(R_D, 2048), A["wo_b"])
    return c.C.all_reduce(o)


def _moe_routed_and_shared(c: Ctx, Wm, x, n_exp, topk, input_ids, vl_bias, tag):
    rows = x.shape[0]
    logits = K.tiny_gemm_bf16(x, Wm["gate_w"], out_dtype=torch.float32, max_m=16)
    packed = torch.empty((rows, topk), dtype=torch.int32, device=x.device)
    if vl_bias:
        w, ids = K.moe_fused_gate(logits, Wm["gate_bias"], topk=topk, scoring_func="sqrtsoftplus",
                                  num_fused_shared_experts=0, renormalize=True, routed_scaling_factor=1.5,
                                  apply_routed_scaling_factor_on_output=True, bias_alt=Wm["gate_bias_vl"],
                                  input_ids=input_ids, bias_alt_token_id=K.IMAGE_TOKEN,
                                  num_token_non_padded=c.n_real[rows], renormalize_epsilon=1e-20,
                                  packed_out=packed, sqrtsoftplus_log1p=True)
    else:
        w, ids = K.moe_fused_gate(logits, Wm["gate_bias"], topk=topk, scoring_func="sqrtsoftplus",
                                  num_fused_shared_experts=0, renormalize=True, routed_scaling_factor=1.5,
                                  apply_routed_scaling_factor_on_output=True,
                                  num_token_non_padded=c.n_real[rows],
                                  packed_out=packed, sqrtsoftplus_log1p=True)  # draft: TopK path, eps 0.0
    c.trace(f"router.{tag}", ids, w)
    xq, xs = K.routed_quant(x)
    res = K.trtllm_fp4_block_scale_routed_moe(
        topk_ids=(ids, w), routing_bias=None, hidden_states=xq, hidden_states_scale=xs,
        gemm1_weights=Wm["w13"], gemm1_weights_scale=Wm["w13_s"], gemm1_bias=None, gemm1_alpha=None,
        gemm1_beta=None, gemm1_clamp_limit=Wm["clamp"], gemm2_weights=Wm["w2"], gemm2_weights_scale=Wm["w2_s"],
        gemm2_bias=None, output1_scale_scalar=Wm["ones"], output1_scale_gate_scalar=Wm["ones"],
        output2_scale_scalar=Wm["ones"], num_experts=n_exp, top_k=topk, n_group=1, topk_group=1,
        intermediate_size=640, local_expert_offset=0, local_num_experts=n_exp, routed_scaling_factor=1.0,
        routing_method_type=c.topk_routing_method, do_finalize=False, tune_max_num_tokens=c.tune_tokens[rows],
        output=None, enable_pdl=True)
    gemm2_out, ew, idx = res[0], res[1], res[2]
    gu = K.mxfp8_linear(x, Wm["sh_gate_up"])
    s_ = torch.empty(rows, 576, dtype=torch.bfloat16, device=x.device)
    K.silu_and_mul_clamp(gu, s_, K.SWIGLU)
    shared = K.mxfp8_linear(s_, Wm["sh_down"])
    return gemm2_out, idx, ew, shared


def _draft_stage(c: Ctx, s: int, h, prev_pre):
    Ws = c.W.mtp[s]
    residual = h
    if prev_pre is None:
        x = K.rmsnorm(h[:, 0, :].contiguous(), Ws["attn_norm"])
    else:
        x = K.hc_combine_norm(h.flatten(1), prev_pre, Ws["attn_norm"], EPS)
    x = _draft_attention(c, s, x)
    a_pre, a_post, a_comb = K.hc_mix_stats_sinkhorn(h.flatten(1), Ws["hc_attn_fn"], Ws["hc_attn_scale"],
                                                    Ws["hc_attn_base"], 4, K.SINKHORN, EPS, K.HC_EPS)
    h = K.mhc_post_split_h(x, residual, a_post, a_comb)
    residual = h
    x = K.hc_combine_norm(h.flatten(1), a_pre, Ws["ffn_norm"], EPS)
    g2, idx, ew, shared = _moe_routed_and_shared(c, Ws["moe"], x, 128, 3, None, False, f"d{s}")
    y = K.moe_finalize_all_reduce(g2, idx, ew, 3, shared, world_size=c.world, hidden_dim=5120,
                                  prefetch_metadata=False)
    f_pre, f_post, f_comb = K.hc_mix_stats_sinkhorn(h.flatten(1), Ws["hc_ffn_fn"], Ws["hc_ffn_scale"],
                                                    Ws["hc_ffn_base"], 4, K.SINKHORN, EPS, K.HC_EPS)
    h = K.mhc_post_split_h(y, residual, f_post, f_comb)
    return h, f_pre


def block_kd(c: Ctx):
    S = c.S
    kcopy(S.draft_ids[:1], S.bonus)
    e = K.vocab_parallel_embedding(S.draft_ids, c.W.embed, c.v0, c.v0 + VLOC, 0, 0, 0)
    e = c.C.all_reduce(e)
    h = e.unsqueeze(1).repeat(1, 4, 1)
    pre = None
    for s in range(3):
        h, pre = _draft_stage(c, s, h, pre)
    c.h_draft, c.pre_draft = h, pre


# =========================================================================================
# KDH -- draft head: hc fold, norm, lm-head GEMV on the local vocab shard, 5 sequential Markov steps
# with a cross-rank argmax.  out: S.verify_ids = [bonus, d0..d4]
# weights: mtp.2.norm, head shard, mtp.2.markov_head.{embed (replicated), head shard}
# =========================================================================================
def block_kdh(c: Ctx):
    S = c.S
    W2 = c.W.mtp[2]
    x = K.hc_combine(c.h_draft.flatten(1).float(), c.pre_draft, 4, torch.bfloat16)
    hn = K.rmsnorm(x, W2["norm"])
    base = torch.matmul(hn.to(c.W.head.dtype), c.W.head.T).view(1, R_D, VLOC)
    prev = S.bonus
    toks = []
    for k in range(R_D):
        lat = F.embedding(prev, W2["markov_w1"])
        bias = F.linear(lat.to(torch.bfloat16), W2["markov_w2"])
        prev = _sharded_greedy(c, bias, base[:, k])
        toks.append(prev)
    kcopy(S.verify_ids[:1], S.bonus)
    kcopy(S.verify_ids[1:], torch.cat(toks))
    # teacher forcing (eager evaluation only) is applied by the frozen run_round right after this block


def _sharded_greedy(c: Ctx, bias, base_k):
    parts = (VLOC + 4095) // 4096
    partial = torch.empty((1, parts, 2), device=bias.device, dtype=torch.float32)
    K._sharded_greedy_partial_kernel[(1, parts)](bias, base_k, partial, bias.stride(0), base_k.stride(0),
                                                 bias.shape[1], c.v0, parts, 4096, num_warps=4)
    gathered = c.C.gather_stacked(partial.view(1, parts * 2))
    out = torch.empty(1, device=bias.device, dtype=torch.int64)
    import triton
    K._sharded_greedy_finish_kernel[(1,)](gathered, out, 1, parts, c.world,
                                          triton.next_power_of_2(parts * c.world), num_warps=4)
    return out


# =========================================================================================
# KE -- engram KV preparation for both engram layers (1, 14): n-gram hash of the verify rows, sharded
# fp8 table gather + all-reduce, wkv projection.  out: c.engram_kv[layer] [6,25600]
# =========================================================================================
def block_ke(c: Ctx):
    S, eh = c.S, c.eh
    hash_ids, _ = K.engram_hash_ids(S.verify_ids, S.v_pos, mode=K.MODE_VERIFY, history=S.engram_hist,
                                    token_map=eh["token_map"], multipliers=eh["multipliers"],
                                    primes=eh["primes"], offsets=eh["offsets"], pad_id=eh["pad_id"],
                                    num_real=R_V, req_slots=S.req1, block=R_V, row=None, starts=None,
                                    image_token_id=K.IMAGE_TOKEN, mm_pad_shift=eh["mm_pad_shift"])
    for layer, hidx in ENGRAM.items():
        E = c.W.layers[layer]["engram"]
        ids = hash_ids[:, hidx]
        out = torch.empty(R_V, 24, 256, dtype=torch.bfloat16, device=S.dev)
        K.engram_gather(E["table"].data_ptr(), E["table_scale"].data_ptr(), ids.reshape(-1), out.view(-1, 256),
                        256, 32, row_lo=E["row_lo"], row_hi=E["row_hi"])
        emb = c.C.all_reduce(out)
        c.engram_kv[layer] = K.mxfp8_linear(emb.flatten(-2), E["wkv"])
    c.img_mask = (S.verify_ids == K.IMAGE_TOKEN)[:, None, None]


# =========================================================================================
# KA -- attention sublayer of target layer i (receive previous all-reduce + hc fold + norm ... wo_b,
# pushed into the fused all-reduce of KM).  in: c.h (residual stream), c.prev_pre, c.pre_attn
# out: c.o_partial (wo_b partial sum), c.attn_stats
# =========================================================================================
def block_ka(c: Ctx, i: int):
    S, Wl = c.S, c.W.layers[i]
    A = Wl["attn"]
    ratio = Wl["ratio"]
    h = c.h
    if i in ENGRAM:
        E = Wl["engram"]
        h_new = K.fused_engram_gate(h, c.engram_kv[i], E["q_weight"], E["k_weight"], EPS, 1e-6)
        h = torch.where(c.img_mask, h, h_new)
        c.pre_attn = None
        c.h = h
    if i in AUX_LAYERS:
        c.aux.append(h.mean(dim=1))
    c.trace(f"layer{i}.h_in", h)
    if c.prev_pre is None:
        x, xq = K.rmsnorm(h[:, 0, :].contiguous(), Wl["attn_norm"]), None
    elif c.pre_attn is None:
        x, q_, sf_ = K.hc_combine_norm_mxfp8(h.flatten(1), c.prev_pre, Wl["attn_norm"], EPS)
        xq = (q_, sf_)
    else:
        x, xq = c.pre_attn
    fr = S.freqs[1 if ratio else 0]
    frr = S.freqs_real[1 if ratio else 0]
    qkv_a = K.mxfp8_linear(x, A["wqkv_a"], xq)
    if "c_norm" in A:  # kv source: compressor + index-K store
        if ratio == 2:
            kvs = K.linear_bf16_fp32(x, A["c_wkv_gate"])
            latent = K.c2_decode_norm_rope_store(kvs, S.c2_state[i], A["c_norm"], S.v_pos, S.req6, S.v_loc32, EPS,
                                                 S.freqs_real[1], S.c2[i], page_size=128, ring_size=RING, draft_len=R_V,
                                                 layout=K.V4)
            out_loc = S.c2_out
        else:
            kvp = F.linear(x, A["c_wkv"])
            latent = K.c1_decode_norm_rope_store(kvp, A["c_norm"], S.v_pos, S.v_loc32, EPS, S.freqs_real[1], S.c1,
                                                 page_size=256, layout=K.V4)
            out_loc = S.c1_out
        k = K.n128k512_gemm_bf16(latent, A["i_wk"])
        K.index_k_norm_rope_pack_store(k, A["i_k_norm"], EPS, S.freqs_real[1], S.v_pos, out_loc, S.idx[i],
                                       ratio=ratio)
    q_lora = qkv_a[:, :1280]
    y, qq, qs = K.rmsnorm_mxfp8(q_lora, A["q_norm"], EPS)
    q = K.mxfp8_linear(None, A["wq_b"], (qq, qs)).view(R_V, 16, 512)
    K.q_rope_store(q, S.q_pad[:, :16], fr, S.v_pos)
    if "i_wq_b" in A:  # index source: full top-k over the compressed positions
        src = kv_source_of(i)
        r = ratio
        iq = K.mxfp8_linear(y, A["i_wq_b"]).view(R_V, 32, 128)
        w_raw = K.n32k5120_gemm_bf16(x, A["i_weights_proj"])
        q_fp4, q_sf, w = K.index_q_rope_pack_weights(iq, S.freqs_real[1], S.v_pos, w_raw, 128 ** -0.5 * 32 ** -0.5)
        pt = S.pt1 if r == 1 else S.pt
        cl = S.c1_len if r == 1 else S.c2_len
        kc = S.idx[src]
        logits = K.deep_gemm_fp4_paged_mqa_logits((q_fp4.view(R_V, 1, 32, 64), q_sf.view(R_V, 1, 32)),
                                                  kc.view(kc.shape[0], IDX_PAGE, 1, 68), w, cl, pt,
                                                  S.dg_meta[r], pt.shape[1] * IDX_PAGE)
        K.topk_transform_paged_v2(logits, cl, pt, S.c1_idx if r == 1 else S.c2_idx, IDX_PAGE, S.topk_meta[r], None)
    K.fused_k_norm_rope_flashmla(qkv_a[:, 1280:], A["kv_norm"], EPS, fr, S.v_pos, S.v_swa_loc, S.swa[i], 256, K.V4)
    if ratio == 0:
        ext = eidx = elen = None
    elif ratio == 2:
        cb = S.c2[kv_source_of(i)]
        ext = cb.view(torch.float8_e4m3fn)[:, :128 * 584].view(cb.shape[0], 128, 1, 584)
        eidx, elen = S.c2_idx.unsqueeze(1), S.c2_sp_len
    else:
        ext = S.c1.view(torch.float8_e4m3fn)[:, :256 * 584].view(S.c1.shape[0], 256, 1, 584)
        eidx, elen = S.c1_idx.unsqueeze(1), S.c1_sp_len
    c.trace(f"attn_idx.{i}", S.v_swa_idx, eidx if eidx is not None else S.v_swa_len)
    o = K.swapab_attention(S.q_pad.unsqueeze(1)[..., :16, :], swa_view(S.swa[i]), S.v_swa_idx.unsqueeze(1),
                           S.v_swa_len, A["attn_sink"], ext, eidx, elen)
    o = o[:, :16, :]
    c.trace(f"attn_q.{i}", S.q_pad[:, :16])
    c.trace(f"attn_o.{i}", o)
    out = K.fused_rope_wo_a_bf16(o.reshape(R_V, 2, 4096) if not o.is_contiguous() else o.view(R_V, 2, 4096),
                                 A["wo_a"].view(2, 1024, 4096), frr, S.v_pos, out_mxfp8=True)
    c.o_partial = K.mxfp8_linear(None, A["wo_b"], (out[0], out[1]))


# =========================================================================================
# KM -- MoE sublayer of target layer i: receive the attention all-reduce (fused with hc post, ffn hc
# fold and ffn norm), router + top-k, TP gate-up, TP down, and push into the MoE all-reduce (fused
# with ffn hc post and the next layer's hc fold / norm / mxfp8 quant).
# out: c.h (residual stream), c.prev_pre, c.pre_attn (next layer's attention input)
# =========================================================================================
def block_km(c: Ctx, i: int):
    S, Wl = c.S, c.W.layers[i]
    h = c.h
    a_pre, a_post, a_comb = K.hc_mix_stats_sinkhorn(h.flatten(1), Wl["hc_attn_fn"], Wl["hc_attn_scale"],
                                                    Wl["hc_attn_base"], 4, K.SINKHORN, EPS, K.HC_EPS)
    _, h_mid, x_ffn = K.all_reduce_mhc_norm(c.o_partial, h, a_post, a_comb, a_pre, Wl["ffn_norm"], EPS,
                                            world_size=c.world)
    g2, idx, ew, shared = _moe_routed_and_shared(c, Wl["moe"], x_ffn, 384, 6, S.verify_ids, True, f"t{i}")
    f_pre, f_post, f_comb = K.hc_mix_stats_sinkhorn(h_mid.flatten(1), Wl["hc_ffn_fn"], Wl["hc_ffn_scale"],
                                                    Wl["hc_ffn_base"], 4, K.SINKHORN, EPS, K.HC_EPS)
    nxt = i + 1
    if nxt < len(c.W.layers) and nxt not in ENGRAM:
        _, h_out, normalized, q_, sf_ = K.moe_finalize_all_reduce_mhc_quant(
            g2, idx, ew, 6, shared, h_mid, f_post, f_comb, f_pre, c.W.layers[nxt]["attn_norm"], EPS,
            world_size=c.world)
        c.pre_attn = (normalized, (q_, sf_))
    else:
        _, h_out = K.moe_finalize_all_reduce_mhc(g2, idx, ew, 6, shared, h_mid, f_post, f_comb, world_size=c.world)
        c.pre_attn = None
    c.h, c.prev_pre = h_out, f_pre


def target_embed(c: Ctx):
    """Embedding of the verify rows (part of KE's inputs side; attributed to KE)."""
    S = c.S
    e = K.vocab_parallel_embedding(S.verify_ids, c.W.embed, c.v0, c.v0 + VLOC, 0, 0, 0)
    e = c.C.all_reduce(e)
    c.h = e.unsqueeze(1).repeat(1, 4, 1)
    c.prev_pre, c.pre_attn, c.aux = None, None, []


# =========================================================================================
# KH -- verify head: hc fold with layer 39's ffn pre-mix, norm, lm-head GEMV on the vocab shard, gather
# of the shards (rank-major) and the per-row argmax.  out: c.target_tok [6]
# =========================================================================================
def block_kh(c: Ctx):
    S = c.S
    y = K.hc_combine(c.h.flatten(1).float(), c.prev_pre, 4, torch.bfloat16)
    y = K.rmsnorm(y, c.W.norm)
    logits = torch.matmul(y.to(c.W.head.dtype), c.W.head.T)  # bf16 [6, 32320]
    g = c.C.gather_stacked(logits)  # [4*6, 32320], rank-major
    full = g.view(c.world, R_V, VLOC).permute(1, 0, 2).reshape(R_V, VOCAB).float()
    c.logits = full
    c.trace("logits", full)
    c.target_tok = K.row_argmax(full)
    kcopy(S.aux, torch.cat(c.aux, dim=-1))


# =========================================================================================
# KT -- greedy accept and commit (block body).  Interface: reads c.target_tok [R_V], S.verify_ids; honours
# c.force_bonus (teacher forcing: commit every verify row, next anchor given).  Writes S.kt_correct / S.kt_commit /
# S.kt_out for the runtime tail, and the next-round state: engram history, KI rows, anchor S.bonus, length S.L,
# and the next-round metadata (kt_prepare).  Round counter, stop flag, output record and relaunch are runtime.
# =========================================================================================
def block_kt(c: Ctx):
    S = c.S
    t = c.target_tok.view(R_V)
    d = S.verify_ids[1:]
    match = (d == t[:R_D]).to(torch.int32)
    correct = torch.cumprod(match, 0).sum().view(1).to(torch.int32)  # leading matches, 0..5
    bonus = t.gather(0, correct.to(torch.int64))
    if c.force_bonus is not None:  # teacher forcing: every verify row is committed, the next anchor is given
        correct = torch.full_like(correct, R_D)
        bonus = c.force_bonus
    commit = correct + 1
    k = S.ar[:R_V]
    out_tok = torch.where(k < correct.to(torch.int64), torch.cat([d, d.new_zeros(1)]), 0)
    out_tok = torch.where(k == correct.to(torch.int64), bonus, out_tok)
    kcopy(S.kt_correct, correct)
    kcopy(S.kt_commit, commit)
    kcopy(S.kt_out, out_tok)
    K.engram_commit_history(S.engram_hist, S.verify_ids.view(1, R_V), S.req1, commit)
    # next round's KI rows: the verify rows L..L+commit-1 (anchor + accepted drafts)
    kcopy(S.ki_commit, commit)
    kcopy(S.ki_pos, S.v_pos)
    kcopy(S.ki_loc, S.v_loc)
    kcopy(S.bonus, bonus)
    kcopy(S.L, S.L + commit.to(torch.int64))
    kt_prepare(c)


# KT (second half) -- per-round metadata from the device-resident committed length L.
# Also run eagerly once before the first launch (engine reset).
def kt_prepare(c):
    S = c.S
    L = S.L
    ar6 = S.ar[:R_V]
    # draft block (5 rows at L..L+4), window of the last min(L,128) committed positions + the block
    kcopy(S.d_pos, L + S.ar[:R_D])
    kcopy(S.d_loc, S.d_pos + SLOT0)
    kcopy(S.d_swa_loc, S.d_loc)
    cl = torch.clamp(L, max=SWA_W)
    kk = S.ar[:D_IDX_W]
    didx = torch.where(kk < cl + R_D, SLOT0 + L - cl + kk, -1)
    kcopy(S.d_swa_idx, didx.unsqueeze(0).expand(R_D, D_IDX_W))
    kcopy(S.d_swa_len, (cl + R_D).expand(R_D))
    # target verify (6 rows at L..L+5)
    kcopy(S.v_pos, L + ar6)
    kcopy(S.v_loc, S.v_pos + SLOT0)
    kcopy(S.v_loc32, S.v_loc)
    kcopy(S.v_swa_loc, S.v_loc)
    lens = S.v_pos + 1
    off = S.v_pos.unsqueeze(1) - S.ar[:SWA_W].unsqueeze(0)
    kcopy(S.v_swa_idx, torch.where(off >= 0, off + SLOT0, -1))
    kcopy(S.v_swa_len, torch.clamp(lens, max=SWA_W))
    kcopy(S.c1_out, S.v_loc)
    kcopy(S.c2_out, torch.where(lens % 2 == 0, S.v_loc >> 1, -1))
    kcopy(S.c1_len, torch.clamp(lens, min=1))
    kcopy(S.c2_len, torch.clamp(lens >> 1, min=1))
    kcopy(S.c1_sp_len, torch.clamp(S.c1_len, max=512))
    kcopy(S.c2_sp_len, torch.clamp(S.c2_len, max=512))
    S.c1_idx.fill_(-1)
    S.c2_idx.fill_(-1)
    # indexer page tables (page p of the request = page p+1 of the pool)
    np_ = S.np_pages
    pidx = torch.arange(np_, device=S.dev)
    pt = torch.where(pidx < S.np_alloc, S.loc_tab[torch.clamp(pidx, max=S.np_alloc - 1) * 256] // 256, 0).to(torch.int32)
    kcopy(S.pt, pt.unsqueeze(0).expand(R_V, np_))
    q2 = torch.arange(2, device=S.dev, dtype=torch.int32)
    kcopy(S.pt1, (S.pt.unsqueeze(-1) * 2 + q2).reshape(R_V, 2 * np_))
    for r, cl_ in ((1, S.c1_len), (2, S.c2_len)):
        dg = K.get_paged_mqa_logits_metadata(cl_.unsqueeze(-1), IDX_PAGE, S.num_sms)
        tm = K.plan_topk_v2(cl_)
        if S.dg_meta[r] is None:
            S.dg_meta[r], S.topk_meta[r] = dg.clone(), tm.clone()
        else:
            kcopy(S.dg_meta[r], dg)
            kcopy(S.topk_meta[r], tm)
