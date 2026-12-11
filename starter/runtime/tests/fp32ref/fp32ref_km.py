"""fp32 reference ("fp32ref") ops for block KM (engine/blocks.py: block_km + _moe_routed_and_shared).

Plain torch, float32 only, no fused kernels / triton / CUDA extensions.  Every function cites the SGLang kernel it
mirrors.  Paths are relative to reference_code/sglang_unfused_reference/python/sglang/ (abbrev. "SG/") and to
starter/runtime/engine/ ("RT/").

Default mode = "ideal math": every product/sum in fp32, no bf16 rounding, no activation quantization (as required by
docs/block_fp32_fp32ref.md sec. 2).  Where a kernel has explicit bf16 rounding points or MXFP8 activation quantization,
an opt-in helper/flag reproduces them (useful only to sanity-check the fp32 reference against the starter, never for scoring).

Shapes (TP=4, verify rows R<=8): H=5120, HC=4, residual h [R,4,H] bf16, I=2304 full / 576 per rank (runtime pads
576->640 with zero weights; padding contributes exactly 0 and is ignored here), 384 routed experts, top-6.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

H = 5120
HC = 4
MOE_I = 2304          # full intermediate size (routed and shared experts)
N_EXPERTS = 384
TOPK = 6
EPS = 1e-20           # RT/kern_rt.py:51  (config rms_norm_eps)
HC_EPS = 1e-6         # RT/kern_rt.py:52
SINKHORN = 20         # RT/kern_rt.py:53
SWIGLU = 10.0         # RT/kern_rt.py:54  (= Wm["clamp"], RT/weights.py:174)
IMAGE_TOKEN = 129264  # RT/kern_rt.py:55
ROUTED_SCALING = 1.5  # RT/blocks.py:104
RENORM_EPS = 1e-20    # RT/blocks.py:107 (target/VL path); the draft path passes 0.0

F32 = torch.float32


def _f(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(F32)


def _bf16(t: torch.Tensor) -> torch.Tensor:
    """Round an fp32 tensor to bf16 (RNE) and back.  Only used by the opt-in kernel-rounding emulation."""
    return t.to(torch.bfloat16).to(F32)


# =====================================================================================================================
# 1. mHC stats + Sinkhorn
# =====================================================================================================================
def hc_mix_stats_sinkhorn(h_flat, fn, scale, base, hc: int = HC, sinkhorn_iters: int = SINKHORN,
                          eps: float = EPS, hc_eps: float = HC_EPS):
    """(pre [R,hc], post [R,hc], comb [R,hc,hc]) from the flattened residual h_flat [R, hc*H].

    Mirrors SG/kernels/ops/layernorm/mhc.py:2441-2531 (hc_mix_stats_sinkhorn) = partial kernel :2183-2232
    (mix = x @ fn^T, sq = sum x^2, split-K in fixed slices, tf32x3 dot) + _hc_mix_reduce_sinkhorn_kernel :2376-2438.
    Same math as the torch reference _mhc_pre_torch :1895-1933 and _hc_split_sinkhorn_torch :308-349:
        rsqrt = 1/sqrt(mean(x^2 over all hc*H) + eps)               (eps = rms_norm_eps = 1e-20)
        mixes = (x @ fn^T) * rsqrt                                   fn fp32 [(2+hc)*hc, hc*H]
        pre   = sigmoid(mixes[:hc]*scale[0] + base[:hc]) + hc_eps
        post  = 2 * sigmoid(mixes[hc:2hc]*scale[1] + base[hc:2hc])
        comb0 = mixes[2hc:].view(hc,hc)*scale[2] + base[2hc:].view(hc,hc)     comb[j,k], j = row
        comb  = softmax(comb0, row) + hc_eps ;  comb /= colsum + hc_eps
        repeat iters-1 times: comb /= rowsum + hc_eps ; comb /= colsum + hc_eps
    Note the first row normalization has no +hc_eps on the denominator (kernel :2428), the later ones do.
    """
    x = _f(h_flat)
    fn, scale, base = _f(fn), _f(scale).view(-1), _f(base).view(-1)
    m, k = x.shape
    rsqrt = 1.0 / torch.sqrt(x.square().sum(-1, keepdim=True) * (1.0 / k) + eps)
    mixes = (x @ fn.t()) * rsqrt
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = 2.0 * torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = mixes[:, 2 * hc:].view(m, hc, hc) * scale[2] + base[2 * hc:].view(1, hc, hc)
    comb = torch.exp(comb - comb.amax(dim=2, keepdim=True))
    comb = comb / comb.sum(dim=2, keepdim=True) + hc_eps
    comb = comb / (comb.sum(dim=1, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=2, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=1, keepdim=True) + hc_eps)
    return pre, post, comb


# =====================================================================================================================
# shared pieces of the fused all-reduce + mHC epilogue (SG/kernels/jit/csrc/distributed/all_reduce_fusion.cuh)
# =====================================================================================================================
def mhc_post(x, residual, post, comb):
    """out[t,c,:] = post[t,c]*x[t,:] + sum_r comb[t,r,c]*residual[t,r,:]   -> [R,4,H].

    Mirrors all_reduce_fusion.cuh:134-185 (mhc_post_vec; comb read as comb[token*16 + r*4 + c]) and the torch
    reference SG/kernels/ops/layernorm/mhc.py:1936-1946 (_mhc_post_torch).  Kernel order: fma(post, x, comb[0,c]*r0)
    then fma over r=1..3, rounded to bf16 per stream.
    """
    x, res, post, comb = _f(x), _f(residual), _f(post), _f(comb)
    return post.unsqueeze(-1) * x.unsqueeze(1) + torch.einsum("trc,trh->tch", comb, res)


def hc_collapse(h4, pre):
    """y[t,:] = sum_c pre[t,c]*h4[t,c,:]  (SG mhc.py:2157-2181 hc_combine; all_reduce_fusion.cuh:167-171 kCollapse)."""
    return (_f(pre).unsqueeze(-1) * _f(h4)).sum(dim=1)


def rmsnorm(x, w, eps: float = EPS):
    """x * rsqrt(mean(x^2) + eps) * w   (all_reduce_fusion.cuh:402-431; kernel multiplies (x*factor)*w)."""
    x = _f(x)
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * _f(w)


# =====================================================================================================================
# 2. attention all-reduce + mHC post + FFN collapse + RMSNorm
# =====================================================================================================================
def all_reduce_mhc_norm(o_partials: Sequence[torch.Tensor], h, post, comb, pre, norm_w, eps: float = EPS,
                        world_size: int = 4, emulate_kernel_rounding: bool = False):
    """Returns (y [R,H], h_mid [R,4,H], x_ffn [R,H]); all fp32.

    Mirrors SG/kernels/ops/communication/all_reduce_mhc.py:199-225 (all_reduce_mhc_norm = finalize kernel with
    identity routing, top_k=1, weight 1.0 fp32, no shared) -> MoeFinalizeAllReduceKernel::run_mhc_norm
    (all_reduce_fusion.cuh:575-607), kernel body :391-433 with kNorm, kMhc, collapse:
        y      = sum_r o_partial[r]                     (fp32, rank order 0..3, -> bf16)   ["_" in blocks.py]
        h_mid  = mhc_post(y, h, post, comb)             (-> bf16)
        x_ffn  = RMSNorm(sum_c pre[c]*h_mid[c], norm_w, eps)   (collapse -> bf16, norm -> bf16)
    Arguments as called in blocks.py:325-326: post/comb = a_post/a_comb and pre = a_pre, i.e. ALL THREE come from
    hc_mix_stats_sinkhorn(h, hc_attn_*) (config hc_pre_from_prev_sublayer: the FFN collapse uses the pre computed
    by the previous sublayer's mix); norm_w = layer ffn_norm (bf16), eps = 1e-20.
    o_partials: the world_size ranks' bf16 [R,H] attention partials (wo_b outputs).
    emulate_kernel_rounding=True reproduces the kernel's bf16 rounding points (reduce, h_mid, collapse, x_ffn).
    """
    assert len(o_partials) == world_size
    rnd = _bf16 if emulate_kernel_rounding else (lambda t: t)
    y = rnd(torch.stack([_f(o) for o in o_partials]).sum(0))
    h_mid = rnd(mhc_post(y, h, post, comb))
    xc = rnd(hc_collapse(h_mid, pre))
    x_ffn = rnd(rmsnorm(xc, norm_w, eps))
    return y, h_mid, x_ffn


# =====================================================================================================================
# 3. router
# =====================================================================================================================
def router_logits(x, gate_w):
    """logits [R,384] = x @ gate_w^T in fp32.  Mirrors SG/kernels/ops/gemm/tiny_gemm.py (tiny_gemm_bf16,
    out_dtype=fp32): bf16 inputs, fp32 accumulate (order is the kernel's split; unknowable from Python)."""
    return _f(x) @ _f(gate_w).t()


def sqrtsoftplus(logits):
    """sqrt(softplus(x)) with SQRTSOFTPLUS_LOG1P=True: softplus = x if x > 20 else log1p(exp(x)).
    SG/kernels/ops/moe/moe_fused_gate.py:185-189."""
    x = _f(logits)
    sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    return torch.sqrt(sp)


def router_row_bias(bias, rows: int, bias_vl=None, input_ids=None, image_token: int = IMAGE_TOKEN):
    """Per-row correction bias [R,384]: bias_vl for rows whose input id == IMAGE_TOKEN, else bias.
    moe_fused_gate.py:160-175 (HAS_TOKEN_BIAS).  The bias only ranks experts; it never enters the weights."""
    b = _f(bias).view(1, -1).expand(rows, -1)
    if input_ids is not None:
        assert bias_vl is not None
        is_img = (input_ids.view(-1) == image_token).view(-1, 1)
        b = torch.where(is_img, _f(bias_vl).view(1, -1).expand(rows, -1), b)
    return b


def router_selection_scores(logits, bias, bias_vl=None, input_ids=None, image_token: int = IMAGE_TOKEN):
    """Scores the top-k ranks: sqrtsoftplus(logits) + row_bias; NaN ranked as +inf.  moe_fused_gate.py:181-218."""
    s = sqrtsoftplus(logits) + router_row_bias(bias, logits.shape[0], bias_vl, input_ids, image_token)
    return torch.where(s == s, s, torch.full_like(s, float("inf")))


def router_topk(scores, topk: int = TOPK):
    """Kernel selection order: descending score, lowest expert id wins ties (moe_fused_gate.py:251-266)."""
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    return order[:, :topk].to(torch.int32)


def router_weights_for_ids(logits, ids, renormalize_epsilon: float = RENORM_EPS,
                           routed_scaling_factor: float = ROUTED_SCALING, num_token_non_padded: Optional[int] = None):
    """fp32 routing weights [R,6] for GIVEN (forced) expert ids [R,6], slot order kept.

    moe_fused_gate.py:257-310 with scoring sqrtsoftplus, renormalize=True, apply_routed_scaling_factor_on_output=True:
        a_k = sqrtsoftplus(logit[e_k])                 (bias-free)
        w_k = a_k / (sum_k a_k + 1e-20) * 1.5          (eps 0.0 instead: divide by sum, or by 1 if sum <= 0)
        rows >= num_token_non_padded: w = 0 (and id = -1 in the kernel)
    The kernel's sum is a tl.sum tree over the 8-wide padded slot vector (order differs from torch by ulps only).
    """
    act = sqrtsoftplus(logits)
    idl = ids.long().clamp(min=0)
    sel = act.gather(1, idl)
    s = sel.sum(1, keepdim=True)
    if renormalize_epsilon > 0.0:
        norm = s + renormalize_epsilon
    else:
        norm = torch.where(s > 0.0, s, torch.ones_like(s))
    w = sel / norm * routed_scaling_factor
    if num_token_non_padded is not None:
        live = torch.arange(w.shape[0], device=w.device).view(-1, 1) < int(num_token_non_padded)
        w = torch.where(live, w, torch.zeros_like(w))
    return w


def router_tie_margin(scores, ids):
    """Per row: (min selection score among the chosen ids) - (max score among the others).  < 0 means some
    unchosen expert outranks a chosen one in fp32; |margin| <= delta is a near tie."""
    chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, ids.long().clamp(min=0), True)
    lo = torch.where(chosen, scores, torch.full_like(scores, float("inf"))).amin(1)
    hi = torch.where(chosen, torch.full_like(scores, float("-inf")), scores).amax(1)
    return lo - hi


# =====================================================================================================================
# 4. experts
# =====================================================================================================================
def mxfp8_quant_dequant(x, group: int = 32):
    """OPT-IN emulation of an MXFP8 activation quantization (e4m3 values, ue8m0 scale per 32 along the last dim),
    returned dequantized in fp32.  Formula of mhc_quant_vec (all_reduce_fusion.cuh:97-132):
        sf = ceil_pow2_exponent(amax/448) (biased e8m0, <= 254), q = e4m3(clamp(x * 2^(127-sf), +-448)), x' = q*2^(sf-127)
    The same MX recipe is what flashinfer.mxfp8_quantize (routed_quant, RT/kern_rt.py:111-114; mxfp8_linear's
    input quant RT/kern_rt.py:63-65) implements; bitwise equality with flashinfer's cute-dsl kernel is NOT verified.
    Not used by the ideal-math fp32 reference."""
    x = _f(x)
    shp = x.shape
    g = x.reshape(-1, shp[-1] // group, group)
    amax = g.abs().amax(-1, keepdim=True)
    norm = amax / 448.0
    bits = norm.view(torch.int32)
    expo = (bits >> 23) & 255
    mant = bits & 0x7FFFFF
    bump = ((mant != 0) & ~((expo == 0) & (mant <= 0x400000))).to(torch.int32)
    sf = torch.where(norm <= 0, torch.zeros_like(expo), torch.clamp(expo + bump, max=254))
    inv = torch.where(sf == 0, torch.zeros_like(norm), torch.exp2((127 - sf).to(F32)))
    q = torch.clamp(g * inv, -448.0, 448.0).to(torch.float8_e4m3fn).to(F32)
    return (q * torch.exp2((sf - 127).to(F32))).reshape(shp)


def swiglu_clamp(gate, up, limit: float = SWIGLU):
    """silu(min(gate, L)) * clamp(up, -L, L).

    Shared expert: SG/kernels/jit/csrc/deepseek_v4/silu_and_mul_masked_post_quant.cuh:42-63 (silu_and_mul<true>;
    clamp is done on the bf16 inputs, silu = g/(1+__expf(-g)), product fp32, stored bf16 by silu_mul_clamp_kernel
    :215-245; run :335-370).  Routed experts: trtllm-gen gated activation with gemm1_clamp_limit, alpha/beta = None: same formula
    (TRT-LLM / flashinfer SwiGLU-with-limit convention: x_glu=min(gate,L), x_lin=clamp(up,+-L),
    out = x_glu*sigmoid(alpha*x_glu)*(x_lin+beta), alpha=1, beta=0) -- applied on fp32 accumulators inside the cubin
    (source not available; see report)."""
    g = torch.clamp(_f(gate), max=limit)
    u = torch.clamp(_f(up), min=-limit, max=limit)
    return g * torch.sigmoid(g) * u


def expert_ffn(x, w1, w3, w2, limit: float = SWIGLU, swap: bool = False, act_quant: bool = False):
    """One expert (or the shared expert): down( swiglu_clamp(x@w1^T, x@w3^T) ).  w1/w3 [I,H] (gate/up), w2 [H,I].
    On one TP rank pass the rank's I-slice; the sum over ranks of the partial outputs equals the full-I result."""
    x = _f(x)
    g, u = x @ _f(w1).t(), x @ _f(w3).t()
    if swap:  # diagnostic: the other gate/up convention
        g, u = u, g
    a = swiglu_clamp(g, u, limit)
    if act_quant:  # diagnostic / emulation: MXFP8 of the activation before the down GEMM
        a = mxfp8_quant_dequant(_bf16(a))
    return a @ _f(w2).t()


def routed_experts(x, ids, w, experts: Dict[int, Dict[str, torch.Tensor]], limit: float = SWIGLU,
                   swap: bool = False, act_quant: bool = False):
    """sum_k w[t,k] * expert_{ids[t,k]}(x[t])  -> [R,H] fp32 (rank-local partial if the expert weights are a TP slice).

    Mirrors trtllm_fp4_block_scale_routed_moe(do_finalize=False) (gemm1 -> gated act -> gemm2, bf16 rows of
    gemm2_out in permuted order) + the finalize stage of all_reduce_fusion.cuh:205-272 (finalize_vec: fp32 fma over
    k = 0..5 in slot order, rows with idx < 0 skipped).  experts[e] = {"w1","w3","w2"} fp32 (see load_*).
    Kernel-only steps NOT applied here: MXFP8 quant of x (routed_quant), MXFP8 quant of the activation before gemm2
    (trtllm-gen MxE4m3 act path, believed but unverified), bf16 gemm2 output, bf16 rounding of the routed sum.
    """
    x = _f(x)
    out = torch.zeros(x.shape[0], x.shape[1] if x.dim() == 2 else H, dtype=F32, device=x.device)
    ids_l, w = ids.long(), _f(w)
    for t in range(x.shape[0]):
        for k in range(ids_l.shape[1]):
            e = int(ids_l[t, k])
            if e < 0:
                continue
            W = experts[e]
            out[t] += w[t, k] * expert_ffn(x[t:t + 1], W["w1"], W["w3"], W["w2"], limit, swap, act_quant)[0]
    return out


def shared_expert(x, sh: Dict[str, torch.Tensor], limit: float = SWIGLU, act_quant: bool = False):
    """mxfp8_linear(x, sh_gate_up) [gate|up] -> silu_and_mul_clamp(.., 10.0) -> mxfp8_linear(., sh_down).
    RT/blocks.py:127-130; sh = {"w1","w3","w2"} fp32 (rank slice or full).  Kernel-only: MXFP8 quant of both GEMM
    inputs (RT/kern_rt.py:63-84), bf16 gu / s_ / output."""
    return expert_ffn(x, sh["w1"], sh["w3"], sh["w2"], limit, act_quant=act_quant)


def moe_local(x, ids, w, experts, sh, limit: float = SWIGLU, emulate_kernel_rounding: bool = False,
              routed_swap: bool = False, routed_act_quant: bool = False):
    """Rank-local MoE output before the all-reduce: routed + shared (finalize_vec, all_reduce_fusion.cuh:258-270:
    kernel rounds routed to bf16, adds the bf16 shared in fp32, rounds to bf16)."""
    r = routed_experts(x, ids, w, experts, limit, routed_swap, routed_act_quant)
    s = shared_expert(x, sh, limit, act_quant=emulate_kernel_rounding)
    if emulate_kernel_rounding:
        return _bf16(_bf16(r) + _bf16(s))
    return r + s


def moe_finalize_all_reduce_mhc(local_partials: Sequence[torch.Tensor], h_mid, post, comb, pre=None, norm_w=None,
                                eps: float = EPS, world_size: int = 4, emulate_kernel_rounding: bool = False,
                                quant: bool = False):
    """Finalize all-reduce + FFN mHC post [+ next layer's collapse + RMSNorm [+ MXFP8]].

    Mirrors SG/kernels/ops/communication/all_reduce_mhc.py:66-112 (moe_finalize_all_reduce_mhc -> run_mhc, kNorm off,
    all_reduce_fusion.cuh:378-390) and :273-361 (moe_finalize_all_reduce_mhc_quant -> run_mhc_quant, :391-433 + :97-132):
        y        = sum_r local_partials[r]                          -> returned "_"  bf16 [R,H]
        h_out    = mhc_post(y, h_mid, post, comb)                    -> c.h          bf16 [R,4,H]
        (quant variant only, pre = f_pre, norm_w = NEXT layer's attn_norm)
        normalized = RMSNorm(sum_c pre[c]*h_out[c], norm_w, eps)     -> c.pre_attn[0] bf16 [R,H]
        q, sf    = MXFP8(normalized): e4m3 [R,H] + ue8m0 bytes [160*128] in the 128x4 swizzle
                   off(g,t) = (g//4)*512 + ((t%32)*4 + (t//32)%4)*4 + g%4, rows >= R zero  -> c.pre_attn[1]
    post/comb/pre here are f_post/f_comb/f_pre = hc_mix_stats_sinkhorn(h_mid, hc_ffn_*) (blocks.py:328-334).
    Returns dict(y, h_out[, normalized[, normalized_mxfp8_dequant]]) in fp32 (the last only if quant=True; it is the
    kernel's quantized output dequantized, i.e. an emulation, not ideal math).
    """
    assert len(local_partials) == world_size
    rnd = _bf16 if emulate_kernel_rounding else (lambda t: t)
    y = rnd(torch.stack([_f(p) for p in local_partials]).sum(0))
    h_out = rnd(mhc_post(y, h_mid, post, comb))
    out = dict(y=y, h_out=h_out)
    if pre is not None:
        xc = rnd(hc_collapse(h_out, pre))
        nrm = rnd(rmsnorm(xc, norm_w, eps))
        out["normalized"] = nrm
        if quant:
            out["normalized_mxfp8_dequant"] = mxfp8_quant_dequant(_bf16(nrm))
    return out


def unswizzle_sf_128x4(sf_u8, rows: int, k_groups: int):
    """Inverse of the 128x4 scale swizzle (flashinfer block_scale_interleave / SfLayout.layout_128x4, and the
    quant-epilogue layout above) -> uint8 [rows, k_groups].  Padded tile: rows -> ceil128, k_groups -> ceil4."""
    sf = sf_u8.reshape(-1).view(torch.uint8)
    kp = (k_groups + 3) // 4 * 4
    m = torch.arange(rows).view(-1, 1)
    g = torch.arange(k_groups).view(1, -1)
    off = torch.div(m, 128, rounding_mode="floor") * (128 * kp) + (g // 4) * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4 + g % 4
    return sf[off.to(sf.device)]


# =====================================================================================================================
# 5. weights: lossless fp32 dequantization
# =====================================================================================================================
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=F32)  # SG/srt/layers/quantization/fp8.py:182


def e8m0_to_f32(s):
    """ue8m0 byte b -> 2^(b-127) (b = 255 is NaN in the format; not expected in weights)."""
    if s.dtype == F32:
        return s
    u = s.view(torch.uint8) if s.element_size() == 1 else s
    return torch.exp2(u.to(F32) - 127.0)


def dequant_fp4(packed, scale):
    """Checkpoint MXFP4 -> fp32.  packed int8/uint8 [N, K/2]: element 2j = LOW nibble, 2j+1 = HIGH nibble
    (SG/srt/layers/quantization/fp8.py:221-224); e2m1 code = sign bit 3 + magnitude bits 0-2.  scale ue8m0 [N, K/32],
    one scale per 32 consecutive K elements of a row.  No global scale (output*_scale_scalar are all 1.0)."""
    b = packed.view(torch.uint8)
    lo, hi = (b & 0x0F).long(), (b >> 4).long()
    tab = E2M1.to(b.device)
    v = torch.stack([tab[lo], tab[hi]], dim=-1).flatten(-2)           # [N, K]
    return v * e8m0_to_f32(scale).repeat_interleave(32, dim=-1)[..., :v.shape[-1]]


def dequant_fp8_block32(w, scale):
    """Checkpoint FP8 linear -> fp32: e4m3 [N,K] * ue8m0 scale [ceil(N/32), ceil(K/32)] per 32x32 block
    (RT/weights.py:39-41 _e8m0_rows, :82-89 fp8_dequant_bf16)."""
    n, k = w.shape
    sf = e8m0_to_f32(scale).repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)[:, :k]
    return w.to(F32) * sf


def dequant_mxfp8_linear(lin):
    """Runtime Mxfp8Linear (RT/weights.py:28-48) -> fp32 [N,K]: lin.weight e4m3 [N,K]; lin.scale_swz = 128x4-swizzled
    per-row ue8m0 [N, K/32] (block_scale_interleave).  Cross-check helper; the checkpoint path is preferred."""
    n, k = lin.weight.shape
    sf = e8m0_to_f32(unswizzle_sf_128x4(lin.scale_swz, n, k // 32))
    return lin.weight.to(F32) * sf.repeat_interleave(32, 1)


def _shard(n, rank, world):
    if rank is None:
        return 0, n
    return n // world * rank, n // world * (rank + 1)


def load_routed_expert_fp32(ckpt, layer: int, e: int, rank: Optional[int] = None, world: int = 4,
                            prefix: str = "layers", device=None):
    """{"w1","w3": [I_r,5120], "w2": [5120,I_r]} fp32 from the checkpoint.  ckpt = engine.ckpt.Ckpt (read(name, dim,
    start, stop)).  Names <prefix>.<layer>.ffn.experts.<e>.{w1,w2,w3}.{weight,scale}: w1/w3 packed [2304, 2560] +
    scale [2304, 160]; w2 packed [5120, 1152] + scale [5120, 72].  TP split (RT/weights.py:138-151): rank r holds
    I rows [576r, 576r+576) of w1/w3 and the same I columns of w2.  rank=None -> full I=2304 (= sum over ranks)."""
    p = f"{prefix}.{layer}.ffn.experts.{e}"
    a, b = _shard(MOE_I, rank, world)
    if rank is None:
        rd0 = lambda n, d=None, s=0, t=None: ckpt.read(n)
    else:
        rd0 = ckpt.read
    # dequantize where the result is used (device=GPU): a CPU dequant per sample saturates the host's cores
    rd = (lambda *a: rd0(*a).to(device)) if device is not None else rd0
    w1 = dequant_fp4(rd(p + ".w1.weight", 0, a, b), rd(p + ".w1.scale", 0, a, b))
    w3 = dequant_fp4(rd(p + ".w3.weight", 0, a, b), rd(p + ".w3.scale", 0, a, b))
    w2 = dequant_fp4(rd(p + ".w2.weight", 1, a // 2, b // 2), rd(p + ".w2.scale", 1, a // 32, b // 32))
    return dict(w1=w1, w3=w3, w2=w2)


def load_shared_expert_fp32(ckpt, layer: int, rank: Optional[int] = None, world: int = 4, prefix: str = "layers",
                            device=None):
    """Shared expert fp32 from the checkpoint (FP8 e4m3 + 32x32 ue8m0 blocks).  w1/w3 [2304,5120] row-sharded,
    w2 [5120,2304] column-sharded (RT/weights.py:188-194; sh_gate_up = cat[w1_r, w3_r] = [gate|up])."""
    p = f"{prefix}.{layer}.ffn.shared_experts"
    a, b = _shard(MOE_I, rank, world)
    rd = (lambda n: ckpt.read(n).to(device)) if device is not None else ckpt.read
    w1 = dequant_fp8_block32(rd(p + ".w1.weight"), rd(p + ".w1.scale"))[a:b]
    w3 = dequant_fp8_block32(rd(p + ".w3.weight"), rd(p + ".w3.scale"))[a:b]
    w2 = dequant_fp8_block32(rd(p + ".w2.weight"), rd(p + ".w2.scale"))[:, a:b]
    return dict(w1=w1, w3=w3, w2=w2)


def load_km_small_fp32(ckpt, layer: int, prefix: str = "layers") -> Dict[str, torch.Tensor]:
    """Replicated small tensors of layer `layer` (same on every rank): router gate [384,5120] bf16, gate.bias /
    gate.bias_vl [384], hc_{attn,ffn}_{fn [24,20480], scale [3], base [24]}, ffn_norm / attn_norm [5120]."""
    p = f"{prefix}.{layer}"
    names = {"gate_w": ".ffn.gate.weight", "gate_bias": ".ffn.gate.bias", "gate_bias_vl": ".ffn.gate.bias_vl",
             "ffn_norm": ".ffn_norm.weight", "attn_norm": ".attn_norm.weight"}
    out = {k: _f(ckpt.read(p + v)) for k, v in names.items()}
    for k in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
        out[k] = _f(ckpt.read(f"{p}.{k}"))
    return out


# =====================================================================================================================
# composition: block_km in ideal fp32 math
# =====================================================================================================================
def block_km_fp32ref(h, o_partials, Wl, experts, sh, ids, input_ids, n_real: int, next_attn_norm=None,
                    world_size: int = 4, emulate: bool = False, routed_swap: bool = False,
                    routed_act_quant: bool = False, decide=None, loader=None):
    """fp32 block_km (RT/blocks.py:316-335) with the router ids FORCED to `ids` [R,6] (the reference's choice);
    decide(scores, ids) -> ids replaces them (decision-following: fp32's own or another legitimate expert set), and
    loader(ids) -> experts then supplies the expert weights.

    Wl: load_km_small_fp32(layer); experts: {e: load_routed_expert_fp32(.., rank=None)} for every e in ids;
    sh: load_shared_expert_fp32(.., rank=None).  With full-I weights the per-rank TP partials are summed exactly,
    so the MoE all-reduce is a single term.  Returns the floating outputs plus the router scores for the tie check.
    emulate=True (diagnostic only, never for scoring): MXFP8 quantization of the expert inputs (routed_quant /
    mxfp8_linear) and the kernels' bf16 rounding points, to check that the fp32 reference's semantics match the starter.
    """
    a_pre, a_post, a_comb = hc_mix_stats_sinkhorn(_f(h).flatten(1), Wl["hc_attn_fn"], Wl["hc_attn_scale"],
                                                  Wl["hc_attn_base"])
    y_attn, h_mid, x_ffn = all_reduce_mhc_norm(o_partials, h, a_post, a_comb, a_pre, Wl["ffn_norm"], EPS,
                                               world_size=world_size, emulate_kernel_rounding=emulate)
    logits = router_logits(x_ffn, Wl["gate_w"])
    scores = router_selection_scores(logits, Wl["gate_bias"], Wl["gate_bias_vl"], input_ids)
    if decide is not None:
        ids = decide(scores, ids)
        experts = loader(ids)
    w = router_weights_for_ids(logits, ids, RENORM_EPS, ROUTED_SCALING, n_real)
    x_in = mxfp8_quant_dequant(_bf16(x_ffn)) if emulate else x_ffn
    local = moe_local(x_in, ids, w, experts, sh, emulate_kernel_rounding=emulate, routed_swap=routed_swap,
                      routed_act_quant=routed_act_quant)
    f_pre, f_post, f_comb = hc_mix_stats_sinkhorn(h_mid.flatten(1), Wl["hc_ffn_fn"], Wl["hc_ffn_scale"],
                                                  Wl["hc_ffn_base"])
    fin = moe_finalize_all_reduce_mhc([local] + [torch.zeros_like(local)] * (world_size - 1), h_mid, f_post,
                                      f_comb, f_pre if next_attn_norm is not None else None, next_attn_norm, EPS,
                                      world_size=world_size, emulate_kernel_rounding=emulate)
    return dict(h_mid=h_mid, x_ffn=x_ffn, logits=logits, router_scores=scores, router_w=w,
                tie_margin=router_tie_margin(scores, ids), moe_y=fin["y"], h_out=fin["h_out"],
                normalized=fin.get("normalized"), prev_pre=f_pre, a_pre=a_pre, a_post=a_post, a_comb=a_comb,
                f_post=f_post, f_comb=f_comb, ids=ids)
