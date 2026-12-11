"""fp32 reference ("fp32ref") ops for block KA (RT/blocks.py:233-307, block_ka) of DeepSeek-V4.1-Flash.

Plain torch, float32 only, no fused kernels / triton / CUDA extensions.  Every function cites the kernel it mirrors.
Path abbreviations:
  RT/  = starter/runtime/engine/
  SG/  = reference_code/sglang_unfused_reference/python/sglang/
  CS/  = SG/kernels/jit/csrc/deepseek_v4/          (CUDA kernels)
  INC/ = SG/kernels/jit/include/sgl_kernel/deepseek_v4/
Sibling: fp32ref_km.py (dev/) == fp32ref_km.py (scratchpad); its helpers are imported, not copied.

Rules (docs/block_fp32_fp32ref.md sec. 2):
  * ideal fp32 math: no bf16 rounding points, no MXFP8 activation quantization (wqkv_a / wq_b / i_wq_b / wo_b
    inputs), no fp4 quantization of the indexer query, no fp8 round trip of the attention input K of THIS round;
  * outputs whose storage format is fixed by the runtime (SWA / compressed KV pages, index-K pages, compressor
    state) are computed in fp32 and then encoded with the runtime's format; compare after decoding;
  * cache rows of earlier positions (and rows written this round by OTHER layers, e.g. layer 2's c2 rows read by
    layer 5) are block inputs: decoded from the stored bytes;
  * discrete decisions are forced: the indexer top-k slots (S.c1_idx / S.c2_idx as read by swapab_attention, i.e.
    the c.trace("attn_idx.{i}") tensor) are an INPUT; indexer_scores_fp32 + topk_tie_check give the near-tie check.

Model facts used (RT/weights.py, RT/state.py, RT/blocks.py):
  H=5120, 64 heads x 512 (448 nope + 64 rope), q_lora 1280, o_lora 1024 x 8 groups (8 heads / group), index 32 heads
  x 128 (64 nope + 64 rope), top-k 512, SWA window 128, slot of position p = 256 + p (page 0 dummy), c2 slot =
  (256+p)>>1, c2 state row = 256*RING + p % RING, RING = 1 << (R+1).bit_length() (8 for R=6).
  KV source layers {2,8,14,20}; ratio 2 groups 2-7 / 8-13 / 14-19 read c2[2|8|14]; ratio 1 layers >= 20 read c1
  (layer 20's pool); index-source layers = those with indexer.* weights (config index_source_layer_ids).
  Engram layers {1: hash col 0, 14: col 1}; aux layers (37, 38, 39).

TP=4 (RT/weights.py:91-108): rank r owns heads [16r, 16r+16) = wq_b rows [8192r, 8192r+8192), wo_a groups 2r, 2r+1 =
wo_a rows [2048r, 2048r+2048), wo_b input columns [2048r, 2048r+2048), attn_sink[16r:16r+16] (padded to 64 with 0).
wq_a / wkv / norms / compressor / indexer / engram weights are replicated; so are the KV caches (MQA, 1 KV head:
every rank writes identical rows).  c.o_partial on rank r = wo_b[:, cols_r] @ wo_a_r(attention of heads_r); the full
attention output (what KM's all-reduce sums) is sum_r o_partial_r.  Here all 64 heads are computed at once and the
per-rank partials are column slices, so sum_r o_partial[r] == o_full exactly in the fp32 reference.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
from typing import Dict, Optional, Sequence

import torch

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)


def _import_km():
    for name in ("fp32ref_km", "dev.fp32ref_km", "fp32ref_km"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("fp32ref_km / fp32ref_km not found next to fp32ref_ka.py")


km = _import_km()
_f, rmsnorm, hc_collapse = km._f, km.rmsnorm, km.hc_collapse
e8m0_to_f32, dequant_fp4, dequant_fp8_block32 = km.e8m0_to_f32, km.dequant_fp4, km.dequant_fp8_block32

F32 = torch.float32
H = 5120
HC = 4
N_HEADS, HEAD_DIM, ROPE_DIM = 64, 512, 64
NOPE_DIM = HEAD_DIM - ROPE_DIM          # 448
Q_LORA, O_LORA, O_GROUPS = 1280, 1024, 8
HEADS_PER_GROUP = N_HEADS // O_GROUPS   # 8
IDX_HEADS, IDX_DIM = 32, 128
TOPK = 512
SWA_W = 128
SLOT0 = 256
REQ = 256
IDX_PAGE = 128
IDX_SLOT_BYTES = 68                     # 64 B e2m1 payload + 4 B ue8m0 (one per 32 values)
V4_DATA, V4_SCALE = 576, 8              # 448 fp8 + 64 bf16 ; 7 ue8m0 (+1 pad)
V4_PAGE_BYTES = {256: 149760, 128: 74880}
EPS = 1e-20                             # RT/kern_rt.py:51 (rms_norm_eps), used for every norm in KA
ENGRAM_CLAMP = 1e-6                     # RT/blocks.py:240
SOFTMAX_SCALE = HEAD_DIM ** -0.5        # SG/kernels/ops/attention/dsv4/decode_attention_sm100.py:16
IDX_W_SCALE = IDX_DIM ** -0.5 * IDX_HEADS ** -0.5   # RT/blocks.py:281 (= dsv41_sparse.py:253-255)
ENGRAM = {1: 0, 14: 1}
AUX_LAYERS = (37, 38, 39)
FP8_MAX, FP4_MAX = 448.0, 6.0


def ring_size(rows: int) -> int:
    """RT/state.py:28 RING = 1 << (R_V + 1).bit_length()."""
    return 1 << (rows + 1).bit_length()


# =====================================================================================================================
# 0. small numeric helpers (bit-exact emulation of the storage encoders)
# =====================================================================================================================
def ceil_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """INC/fp8_utils.cuh:31-36 cast_to_ue8m0: biased exponent of x rounded UP to a power of two (x > 0, fp32)."""
    bits = x.to(F32).contiguous().view(torch.int32)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)


def pow2(e: torch.Tensor) -> torch.Tensor:
    """2^(e-127) for a biased exponent e (e = 0 -> 2^-127, as decode_attention_sm100_gluon.py:57-59)."""
    return torch.exp2(e.to(F32) - 127.0)


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """RNE onto the e2m1 grid {0,.5,1,1.5,2,3,4,6}, saturating at 6 (cvt.rn.satfinite.e2m1x2.f32;
    SG/kernels/ops/attention/dsv4/torch_quant.py:37-41 round_fp4 after the clamp at :48/:62)."""
    x = x.clamp(-FP4_MAX, FP4_MAX)
    mag = x.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    return torch.round(mag / step) * step * torch.sign(x)


_E2M1_IDX = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}


def e2m1_code(v: torch.Tensor) -> torch.Tensor:
    """Grid value -> 4-bit code (bit 3 sign, cleared for zero: fp4_indexer_rope.cuh:78-81 clear_negative_zero)."""
    mag = v.abs()
    idx = torch.zeros_like(mag, dtype=torch.int32)
    for val, code in _E2M1_IDX.items():
        idx = torch.where(mag == val, torch.full_like(idx, code), idx)
    return idx | (((v < 0) & (idx != 0)).to(torch.int32) << 3)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """Model fp4 fake quant of compressed KV (per 16, e4m3 scale = RN_e4m3(clamp(amax/6, 2^-9, 448))).
    SG/kernels/ops/attention/dsv4/torch_quant.py:52-64; kernel INC/fp4_utils.cuh:68-87, used by CS/c1.cuh:172-187
    and CS/c2.cuh:216-229.  Covers the whole 512-wide row, RoPE tail included."""
    b = _f(x).unflatten(-1, (-1, 16))
    amax = b.abs().amax(-1, keepdim=True)
    scale = (amax * (1.0 / FP4_MAX)).clamp(min=2 ** -9, max=FP8_MAX).to(torch.float8_e4m3fn).to(F32)
    return (round_e2m1(b / scale) * scale).flatten(-2)


def fake_quant_fp4_ue8m0(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Model fp4 fake quant of indexer K / Q (per 32, ue8m0 scale = ceil_pow2(max(amax, 6*2^-126) / 6)).
    torch_quant.py:44-49 fake_quant_fp4; kernel INC/fp4_utils.cuh:90-108 (block_scale, fake_quant_x2), stage 1 of
    CS/fp4_indexer_rope.cuh:99-125."""
    b = _f(x).unflatten(-1, (-1, block))
    amax = b.abs().amax(-1, keepdim=True)
    e = ceil_ue8m0(torch.clamp_min(amax, 6 * 2.0 ** -126) * (1.0 / FP4_MAX))
    return (round_e2m1(b * torch.exp2(127.0 - e.to(F32))) * pow2(e)).flatten(-2)


# =====================================================================================================================
# 1. RoPE (non-neox: adjacent (real, imag) pairs of the last 64 dims)
# =====================================================================================================================
def freqs_cis_fp32(positions: torch.Tensor, ratio: int):
    """(cos, sin) [n, 32] fp32 of SG/kernels/ops/attention/deepseek_v4_rope.py:28-68 precompute_freqs_cis with the
    parameters of RT/state.py:39-49: ratio>0 -> base 160000, YaRN factor 16, original 65536, beta 32/1;
    ratio 0 -> base 10000, no YaRN.  The runtime builds its table on the GPU and it may differ from a CPU build in
    the last ulp (RT/state.py:40); pass the runtime table to rope_cos_sin to remove that difference."""
    dim = ROPE_DIM
    if ratio:
        base, orig, factor, beta_fast, beta_slow = 160000.0, 65536, 16, 32, 1
    else:
        base, orig, factor, beta_fast, beta_slow = 10000.0, 0, 16, 32, 1
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=F32) / dim))
    if orig > 0:
        def corr(n_rot):
            return dim * math.log(orig / (n_rot * 2 * math.pi)) / (2 * math.log(base))
        low, high = max(math.floor(corr(beta_fast)), 0), min(math.ceil(corr(beta_slow)), dim - 1)
        if low == high:
            high += 0.001
        ramp = torch.clamp((torch.arange(dim // 2, dtype=F32) - low) / (high - low), 0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    ang = positions.detach().cpu().to(torch.int64).to(F32)[:, None] * freqs[None, :]
    return torch.cos(ang).to(positions.device), torch.sin(ang).to(positions.device)


def rope_cos_sin(positions: torch.Tensor, ratio: int, freqs_real: Optional[Dict[int, torch.Tensor]] = None):
    """(cos, sin) [n, 32] for the table the kernels index: S.freqs_real[1 if ratio else 0] ([MAX_POS, 64] fp32,
    (cos0, sin0, cos1, ...)).  freqs_real=None -> recompute (freqs_cis_fp32)."""
    k = 1 if ratio else 0
    if freqs_real is not None and k in freqs_real and freqs_real[k] is not None:
        t = _f(freqs_real[k][positions.long().to(freqs_real[k].device)])
        return t[:, 0::2].to(positions.device), t[:, 1::2].to(positions.device)
    return freqs_cis_fp32(positions, ratio)


def rope_tail(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False, rope_dim: int = ROPE_DIM):
    """Rotate the last rope_dim dims of x [n, ..., D] (pairs (2j, 2j+1) = (real, imag)) by (cos + i sin)[n, rope/2];
    inverse multiplies by the conjugate.  Mirrors SG/srt/layers/attention/dsv4/dsv41_sparse.py:77-86 rope_tail;
    kernels: CS/main_norm_rope.cuh:395-401 (SWA K), SG/kernels/ops/attention/dsv4/q_rope_store.py:26-39 (Q),
    CS/c1.cuh:146-163 / CS/c2.cuh:188-202 (compressed KV), CS/fp4_indexer_rope.cuh:103-107 (index K/Q),
    CS/wo_a_fused.cuh:533-535 (inverse, attention output)."""
    x = _f(x).clone()
    tail = x[..., -rope_dim:].unflatten(-1, (-1, 2))
    shape = [cos.shape[0]] + [1] * (tail.dim() - 3) + [cos.shape[1]]
    c, s = _f(cos).view(shape), _f(sin).view(shape)
    if inverse:
        s = -s
    xr, xi = tail[..., 0], tail[..., 1]
    x[..., -rope_dim:] = torch.stack([xr * c - xi * s, xr * s + xi * c], dim=-1).flatten(-2)
    return x


# =====================================================================================================================
# 2. residual-stream part: engram gate, aux, attention input (hc collapse + RMSNorm)
# =====================================================================================================================
def engram_gate(h, engram_kv, q_weight, k_weight, eps: float = EPS, clamp: float = ENGRAM_CLAMP):
    """h' = h + sigmoid(sign(d) sqrt(max(|d|, clamp))) * value, per (token t, stream c):
        key = kv[t, c*H:(c+1)*H], value = kv[t, 4H:5H], w = q_weight[c]*k_weight[c]
        d = sum((h*w)*key) * rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps) * H^-0.5
    SG/kernels/ops/embeddings/engram_gate.py:22-38 (fp32, one final cast).  RT/blocks.py:240-241 then keeps h for
    rows whose verify id is the image token (c.img_mask).  engram_kv = c.engram_kv[i] (KE output, bf16 [R, 5H])."""
    x = _f(h)
    t = x.shape[0]
    kv = _f(engram_kv).view(t, HC + 1, H)
    key, value = kv[:, :HC], kv[:, HC:HC + 1]
    w = _f(q_weight) * _f(k_weight)
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * torch.rsqrt(key.square().mean(-1, keepdim=True) + eps)
    dot = ((x * w) * key).sum(-1, keepdim=True) * rstd * (H ** -0.5)
    gate = torch.sigmoid(torch.sign(dot) * torch.sqrt(torch.clamp_min(dot.abs(), clamp)))
    gate = torch.where(dot == 0, torch.sigmoid(torch.sqrt(torch.full_like(dot, clamp))), gate)  # copysign(+0)
    return x + gate * value


def aux_mean(h):
    """c.aux.append(h.mean(dim=1)) for layers 37-39 (RT/blocks.py:244-245): [R, H]; runtime value is bf16."""
    return _f(h).mean(dim=1)


def attn_input(h, prev_pre, attn_norm, eps: float = EPS):
    """x = RMSNorm(sum_c prev_pre[t,c] * h[t,c,:], attn_norm)  (RT/blocks.py:249-253;
    SG/kernels/ops/layernorm/hc_combine_norm.py:96-112 hc_combine_norm_mxfp8, its bf16 collapse rounding and the
    MXFP8 epilogue dropped).  The c.pre_attn shortcut (RT/blocks.py:252-253, computed by the previous KM's
    moe_finalize_all_reduce_mhc_quant) is the same quantity.  Layer 0 (prev_pre None): RMSNorm(h[:,0,:]) via
    sgl_kernel rmsnorm (RT/blocks.py:247-248, RT/kern_rt.py:58-59)."""
    if prev_pre is None:
        return rmsnorm(_f(h)[:, 0, :], attn_norm, eps)
    return rmsnorm(hc_collapse(h, prev_pre), attn_norm, eps)


# =====================================================================================================================
# 3. query path and SWA K
# =====================================================================================================================
def linear(x, w):
    """x @ w^T in fp32 (mxfp8_linear RT/kern_rt.py:62-84, linear_bf16_fp32 SG/kernels/ops/gemm/bf16_fp32.py:137,
    n128k512 / n32k5120 SG/kernels/ops/gemm/small_gemm_bf16.py:71-123, F.linear): activation quantization dropped."""
    return _f(x) @ _f(w).t()


def q_path(qkv_a, q_norm, wq_b, cos, sin, eps: float = EPS):
    """(y [R,1280], q [R, nh, 512]):  y = RMSNorm(qkv_a[:, :1280], q_norm)  (SG/kernels/ops/layernorm/
    mxfp8_epilogue.py:70-78 rmsnorm_mxfp8; RT/blocks.py:272-273); q = y @ wq_b^T (RT/blocks.py:274, MXFP8 input dropped),
    then forward RoPE of each head's last 64 dims at v_pos (q_rope_store.py:22-39, RT/blocks.py:275).
    V4.1 has no per-head q RMSNorm on this path (SG/srt/models/deepseek_v4.py:1303-1343: q_head_norm False ->
    q_rope_store).  wq_b may be the full [32768,1280] or a rank's [8192,1280] row slice."""
    y = rmsnorm(_f(qkv_a)[:, :Q_LORA], q_norm, eps)
    q = linear(y, wq_b).view(y.shape[0], -1, HEAD_DIM)
    return y, rope_tail(q, cos, sin)


def swa_k(qkv_a, kv_norm, cos, sin, eps: float = EPS):
    """K/V row of the current tokens: RMSNorm(qkv_a[:, 1280:], kv_norm) then forward RoPE of dims 448..511.
    CS/main_norm_rope.cuh:279-415 fused_k_norm_rope_flashmla (RT/blocks.py:289), fp32 before the cache encoder."""
    k = rmsnorm(_f(qkv_a)[:, Q_LORA:], kv_norm, eps)
    return rope_tail(k, cos, sin)


# =====================================================================================================================
# 4. V4 paged KV layout (SWA pages of 256, c1 pages of 256, c2 pages of 128)
# =====================================================================================================================
def v4_encode(k: torch.Tensor):
    """fp32 [n,512] -> (row bytes uint8 [n,576], scale bytes uint8 [n,8], decoded fp32 [n,512]).
    nope 448: per 64 values e = ceil_ue8m0(max(1e-4, amax)/448), byte = e4m3(clamp(x * 2^(127-e), +-448)) RNE;
    rope 64: bf16 RNE.  CS/main_norm_rope.cuh:395-415 (SWA), CS/c1.cuh:199-225, CS/c2.cuh:233-263 (identical)."""
    k = _f(k)
    n = k.shape[0]
    nope = k[:, :NOPE_DIM].reshape(n, 7, 64)
    amax = nope.abs().amax(-1, keepdim=True)
    e = ceil_ue8m0(torch.clamp_min(amax, 1e-4) / FP8_MAX)
    q8 = torch.clamp(nope * torch.exp2(127.0 - e.to(F32)), -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    rope = k[:, NOPE_DIM:].to(torch.bfloat16)
    data = torch.cat([q8.reshape(n, NOPE_DIM).view(torch.uint8), rope.view(torch.uint8).reshape(n, 2 * ROPE_DIM)], 1)
    scale = torch.zeros(n, V4_SCALE, dtype=torch.uint8, device=k.device)
    scale[:, :7] = e.view(n, 7).to(torch.uint8)
    dec = torch.cat([(q8.to(F32) * pow2(e)).reshape(n, NOPE_DIM), rope.to(F32)], 1)
    return data, scale, dec


def v4_decode(cache: torch.Tensor, slots: torch.Tensor, page_size: int) -> torch.Tensor:
    """Read rows `slots` (flat slot ids, page = slot // page_size) of a V4 pool buffer [pages, page_bytes] (uint8 or
    its fp8 view) -> fp32 [n,512].  Layout INC/kv_layout.cuh:78-114 (data rows then scale rows inside a page);
    decoding SG/kernels/ops/attention/dsv4/decode_attention_sm100_gluon.py:32-64 _load_v4."""
    flat = cache.view(torch.uint8).reshape(-1)
    pb = cache.view(torch.uint8).shape[1]
    s = slots.long().to(flat.device)
    page, slot = s // page_size, s % page_size
    base = page * pb
    d = flat[(base + slot * V4_DATA)[:, None] + torch.arange(V4_DATA, device=flat.device)[None, :]]
    e = flat[(base + page_size * V4_DATA + slot * V4_SCALE)[:, None] + torch.arange(7, device=flat.device)[None, :]]
    nope = d[:, :NOPE_DIM].contiguous().view(torch.float8_e4m3fn).to(F32).view(-1, 7, 64) * pow2(e.to(torch.int32))[..., None]
    rope = d[:, NOPE_DIM:].contiguous().view(torch.bfloat16).to(F32)
    return torch.cat([nope.reshape(-1, NOPE_DIM), rope], 1)


def compressed_store(k_roped: torch.Tensor, fp4_fake_quant: bool = True):
    """Runtime encoding of a compressed-KV row (c1 / c2 pools): [model fp4 fake quant per 16 (e4m3 scale)] then
    v4_encode.  CS/c1.cuh:172-225, CS/c2.cuh:212-263; model path SG/srt/layers/attention/deepseek_v4_backend.py:
    3066-3071 (_rope_fq4(..., compressed_kv=True)).  Returns (data, scale, decoded fp32, fp4 value fp32)."""
    v = fake_quant_compressed_kv(k_roped) if fp4_fake_quant else _f(k_roped)
    data, scale, dec = v4_encode(v)
    return data, scale, dec, v


# =====================================================================================================================
# 5. compressor (ratio 1 / ratio 2), kv-source layers only
# =====================================================================================================================
def c1_compress(x, c_wkv, c_norm, eps: float = EPS):
    """Ratio 1: latent = RMSNorm(x @ c_wkv^T, c_norm)  (pre-RoPE, feeds i_wk).  RT/blocks.py:264-268,
    CS/c1.cuh:96-135; model SG/srt/layers/attention/dsv4/dsv41_sparse.py:135-153.  Every row writes c1 slot
    v_loc = 256 + pos; RoPE at its own position (CS/c1.cuh:149)."""
    return rmsnorm(linear(x, c_wkv), c_norm, eps)


def c2_compress(x, c_wkv, c_wgate, c_norm, positions, state_rows_in: Optional[torch.Tensor], eps: float = EPS):
    """Ratio 2 pair pooling, RT/blocks.py:258-263, CS/c2.cuh:68-180 (verify mode, request-major, one request).

    proj = x @ [wkv; wgate]^T  -> kv, score [R,512] fp32 (linear_bf16_fp32: the runtime value is already fp32).
    Row t with ODD pos: partner = row t-1 (t > 0, in-batch) else state_rows_in (the ring row of pos-1, read from
    S.c2_state[i] before the block); pooled = softmax_pair(score_partner, score_t) . (kv_partner, kv_t) elementwise
    (dsv41_sparse.py:155-158 pool_pairs; kernel CS/c2.cuh:137-145 uses exp(-|d|)/(1+exp(-|d|)) = same softmax);
    latent = RMSNorm(pooled, c_norm) (pre-RoPE), group position = pos - 1.
    Row with EVEN pos: writes [kv | score] to ring row REQ*RING + pos % RING and produces nothing else
    (CS/c2.cuh:122-126; its kv_output row is left unwritten, its index-K slot c2_out is -1, RT/blocks.py:422).
    state_rows_in: fp32 [1024] (or [1,1024]) ring row of position pos_0 - 1, needed only when pos_0 is odd.
    Returns dict(odd mask [R], latent [R,512] (zeros on even rows), group_pos [R], kv, score, state_write_rows)."""
    proj_kv, proj_sc = linear(x, c_wkv), linear(x, c_wgate)
    pos = positions.long()
    R = proj_kv.shape[0]
    odd = (pos % 2) == 1
    pk, ps = torch.zeros_like(proj_kv), torch.zeros_like(proj_sc)
    if R > 1:
        pk[1:], ps[1:] = proj_kv[:-1], proj_sc[:-1]
    if bool(odd[0]):
        assert state_rows_in is not None, "row 0 has an odd position: pass the c2_state ring row of pos-1"
        st = _f(state_rows_in).reshape(-1)
        pk[0], ps[0] = st[:HEAD_DIM], st[HEAD_DIM:2 * HEAD_DIM]
    wgt = torch.softmax(torch.stack([ps, proj_sc], 1), dim=1)
    pooled = (torch.stack([pk, proj_kv], 1) * wgt).sum(1)
    latent = rmsnorm(pooled, c_norm, eps) * odd[:, None].to(F32)
    return dict(odd=odd, latent=latent, group_pos=pos - 1, kv=proj_kv, score=proj_sc,
                state_value=torch.cat([proj_kv, proj_sc], 1))


# =====================================================================================================================
# 6. indexer: K store (kv sources), Q / head weights, fp32 scores, tie check
# =====================================================================================================================
def index_k(latent, i_wk, i_k_norm, cos, sin, eps: float = EPS):
    """k = RoPE(RMSNorm(latent @ i_wk^T, i_k_norm)) [n,128], RoPE of dims 64..127 at the GROUP position
    (pos & ~(ratio-1)).  RT/blocks.py:269-271; CS/fp4_indexer_rope.cuh:172-240 index_k_kernel (norm :213-224, rope
    :103-107); model dsv41_sparse.py:234-237 index_keys (its fp4 fake quant is the first stage of the store)."""
    return rope_tail(rmsnorm(linear(latent, i_wk), i_k_norm, eps), cos, sin)


def index_k_store(k: torch.Tensor, model_fake_quant: bool = True):
    """Runtime 68-byte index-K encoding of fp32 k [n,128] -> (payload uint8 [n,64], exponents uint8 [n,4], decoded).
    Step 1 (model, optional): fake_quant_fp4_ue8m0.  Step 2 (pack): per 32, e = clamp(ceil_ue8m0(max(amax/6,
    1e-4)), 1, 254), code = e2m1_RNE(x * 2^(127-e)), byte i = code[2i] | code[2i+1] << 4.
    CS/fp4_indexer_rope.cuh:63-69 (exponent), :99-142 (two stages), :226-240 (store: payload at page*8704 + slot*64,
    scale word at page*8704 + 128*64 + slot*4, byte b = exponent of block b)."""
    v = fake_quant_fp4_ue8m0(k) if model_fake_quant else _f(k)
    b = v.unflatten(-1, (-1, 32))
    e = torch.clamp(ceil_ue8m0(torch.clamp_min(b.abs().amax(-1, keepdim=True) / FP4_MAX, 1e-4)), 1, 254)
    grid = round_e2m1(b * torch.exp2(127.0 - e.to(F32)))
    codes = e2m1_code(grid).flatten(-2)
    payload = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    dec = (grid * pow2(e)).flatten(-2)
    return payload, e.squeeze(-1).to(torch.uint8), dec


def index_k_decode(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Index-K rows `slots` of S.idx[layer] ([pages, 128*68] uint8) -> fp32 [n,128] (km.dequant_fp4: low nibble =
    even element, ue8m0 per 32).  Layout CS/fp4_indexer_rope.cuh:226-240."""
    flat = cache.view(torch.uint8).reshape(-1)
    pb = IDX_PAGE * IDX_SLOT_BYTES
    s = slots.long().to(flat.device)
    page, slot = s // IDX_PAGE, s % IDX_PAGE
    ar = lambda n: torch.arange(n, device=flat.device)[None, :]
    payload = flat[(page * pb + slot * 64)[:, None] + ar(64)]
    sc = flat[(page * pb + IDX_PAGE * 64 + slot * 4)[:, None] + ar(4)]
    return dequant_fp4(payload, sc)


def index_q(y, i_wq_b, cos, sin):
    """q_idx [R,32,128] = RoPE(y @ i_wq_b^T) at the token's own position (no norm).  RT/blocks.py:279/281;
    CS/fp4_indexer_rope.cuh:249-293 index_q_kernel (its two fp4 stages are an activation quantization: dropped;
    apply fake_quant_fp4_ue8m0 to emulate the model's dsv41_sparse.py:239-242 queries)."""
    q = linear(y, i_wq_b).view(y.shape[0], IDX_HEADS, IDX_DIM)
    return rope_tail(q, cos, sin)


def index_head_weights(x, i_weights_proj):
    """w [R,32] = (x @ weights_proj^T) * 128^-0.5 * 32^-0.5.  RT/blocks.py:280-281; CS/fp4_indexer_rope.cuh:286-292
    (kernel rounds w to bf16: dropped); dsv41_sparse.py:244-258."""
    return linear(x, i_weights_proj) * IDX_W_SCALE


def index_slot_of(n: torch.Tensor, page_table_row: torch.Tensor) -> torch.Tensor:
    """Physical index-K / compressed-KV slot of compressed position n: pt[n // 128] * 128 + n % 128 (the paged
    transform of topk_transform_paged_v2, SG/kernels/ops/attention/dsv4/topk.py:222-281, page_size IDX_PAGE).
    page_table_row = S.pt1[0] (ratio 1: slot = 256 + n) or S.pt[0] (ratio 2: slot = 128 + n); RT/blocks.py:428-435."""
    n = n.long()
    pt = page_table_row.long().to(n.device)
    return pt[n // IDX_PAGE] * IDX_PAGE + n % IDX_PAGE


def raw_of_slot(slots: torch.Tensor, page_table_row: torch.Tensor, n_pages_used: int) -> torch.Tensor:
    """Inverse of index_slot_of over the first n_pages_used logical pages (-1 if not mapped)."""
    pt = page_table_row.long()[:n_pages_used].to(slots.device)
    inv = torch.full((int(pt.max().item()) + 2,), -1, dtype=torch.long, device=slots.device)
    inv[pt] = torch.arange(n_pages_used, device=slots.device)
    s = slots.long()
    page = torch.clamp(s // IDX_PAGE, 0, inv.numel() - 1)
    raw = inv[page] * IDX_PAGE + s % IDX_PAGE
    return torch.where((s >= 0) & (inv[page] >= 0), raw, torch.full_like(raw, -1))


def indexer_scores_fp32(q_idx, w, k_cand):
    """score[t, n] = sum_h w[t,h] * relu(q_idx[t,h] . k_cand[n])  (fp32).  Model: dsv41_sparse.py:260-266 scores;
    kernel deep_gemm fp8_fp4_paged_mqa_logits via SG/kernels/ops/attention/dsv4/index_logits.py:77-101 (no hadamard,
    fp4 q and k).  k_cand: [N,128] candidate keys for n = 0..N-1."""
    s = torch.einsum("thd,nd->thn", _f(q_idx), _f(k_cand))
    return (s.relu() * _f(w)[:, :, None]).sum(1)


def topk_tie_check(scores, c_len, selected_raw, tol: float = 0.0):
    """Discrete-selection check (docs/block_fp32_fp32ref.md sec. 2): for each row t, valid candidates n < c_len[t];
    selected = selected_raw[t] >= 0 (raw compressed positions of the forced top-k).  A candidate excluded by the
    forced choice is WRONG only if its fp32 score exceeds the smallest selected fp32 score by more than tol.
    When c_len <= 512 every candidate must be selected (topk trivial path).  Returns per-row dicts."""
    out = []
    for t in range(scores.shape[0]):
        L = int(c_len[t])
        sel = selected_raw[t][selected_raw[t] >= 0].long()
        sc = scores[t, :L]
        mask = torch.zeros(L, dtype=torch.bool, device=sc.device)
        mask[sel[sel < L]] = True
        n_bad_idx = int((sel >= L).sum())
        if (~mask).any() and mask.any():
            min_sel = float(sc[mask].min())
            excl = sc[~mask]
            max_exc = float(excl.max())
            viol = int((excl > min_sel + tol).sum())
        else:
            min_sel = float(sc[mask].min()) if mask.any() else float("nan")
            max_exc, viol = float("-inf"), 0
        out.append(dict(row=t, c_len=L, n_selected=int(mask.sum()), expected=min(L, TOPK), min_selected=min_sel,
                        max_excluded=max_exc, margin=min_sel - max_exc, violations=viol,
                        out_of_range=n_bad_idx, duplicates=int(sel.numel() - torch.unique(sel).numel())))
    return out


# =====================================================================================================================
# 7. sparse attention (SWA + compressed extra keys, shared softmax, attention sink), inverse RoPE, wo_a, wo_b
# =====================================================================================================================
def gather_keys(cache, slots, page_size, override_slots=None, override_rows=None):
    """Decode rows `slots` of a V4 pool; rows whose slot is in override_slots (written by THIS block this round)
    take the fp32 reference's fp32 value instead of the (pre-block) stored bytes."""
    rows = v4_decode(cache, slots, page_size) if slots.numel() else torch.zeros(0, HEAD_DIM)
    if override_slots is not None and slots.numel() and override_slots.numel():
        m = slots.long().to(override_slots.device)[:, None] == override_slots.long()[None, :]
        hit = m.any(1)
        if hit.any():
            j = m.float().argmax(1)
            rows = torch.where(hit[:, None].to(rows.device), _f(override_rows).to(rows.device)[j.to(rows.device)], rows)
    return rows


def sparse_attention(q, keys: Sequence[torch.Tensor], sink, scale: float = SOFTMAX_SCALE):
    """o[t,h] = sum_j p_j K_j / (sum_j p_j + exp(sink_h - m)),  p_j = exp(scale q[t,h].K_j - m),
    m = max(max_j s_j, sink_h); V = K (all 512 dims, MQA).  keys[t]: [n_t, 512] = SWA keys then extra keys
    (one softmax over both, sink once).  SG/kernels/ops/attention/dsv4/decode_attention_sm100.py:57-94 (_combine)
    and decode_attention_sm100_gluon.py:103-206 (partial; bf16 P hi+lo compensation = fp32 P here).
    q [R, nh, 512] (already roped), sink [nh] fp32."""
    q, sink = _f(q), _f(sink)
    out = []
    for t, K in enumerate(keys):
        K = _f(K).to(q.device)
        s = (q[t] @ K.t()) * scale                                  # [nh, n]
        m = torch.maximum(s.max(-1).values, sink)
        p = torch.exp(s - m[:, None])
        out.append((p @ K) / (p.sum(-1) + torch.exp(sink - m))[:, None])
    return torch.stack(out)


def attn_key_slots(swa_idx_row, swa_len_t, ext_idx_row=None, ext_len_t=None):
    """Valid slots for one row: SWA indices[:len] >= 0, extra indices[:len] >= 0 (gluon :106-126 `valid`)."""
    sw = swa_idx_row[:int(swa_len_t)].long()
    sw = sw[sw >= 0]
    ex = None
    if ext_idx_row is not None:
        ex = ext_idx_row[:int(ext_len_t)].long()
        ex = ex[ex >= 0]
    return sw, ex


def wo_path(o, cos, sin, wo_a, wo_b, head_lo: int = 0, world: int = 4):
    """Inverse RoPE of each head's last 64 dims at v_pos, grouped wo_a, wo_b; per-rank partials.
    CS/wo_a_fused.cuh:525-540 ((a+bi) conj(c+di), bf16 rounding dropped) + grouped bf16 GEMM (RT/blocks.py:305-306:
    o.view(R, 2, 4096) x wo_a.view(2, 1024, 4096)); MXFP8 quant of its output and RT/blocks.py:307 mxfp8 wo_b dropped.
    o: [R, nh, 512] for global heads [head_lo, head_lo+nh) (multiple of 8); wo_a rows of those groups
    ([nh/8*1024, 4096]); wo_b columns of those groups ([5120, nh/8*1024]).
    Returns (a [R, nh/8*1024], partials {rank: [R,5120]} for every rank fully inside the head range)."""
    o = rope_tail(o, cos, sin, inverse=True)
    R, nh, _ = o.shape
    ng = nh // HEADS_PER_GROUP
    og = o.reshape(R, ng, HEADS_PER_GROUP * HEAD_DIM)
    wa = _f(wo_a).view(ng, O_LORA, HEADS_PER_GROUP * HEAD_DIM)
    a = torch.einsum("tgk,gnk->tgn", og, wa).reshape(R, ng * O_LORA)
    wb = _f(wo_b)
    hpr = N_HEADS // world
    parts = {}
    for r in range(world):
        lo, hi = r * hpr - head_lo, (r + 1) * hpr - head_lo
        if lo < 0 or hi > nh:
            continue
        c0, c1 = lo // HEADS_PER_GROUP * O_LORA, hi // HEADS_PER_GROUP * O_LORA
        parts[r] = a[:, c0:c1] @ wb[:, c0:c1].t()
    return a, parts


# =====================================================================================================================
# 8. weights: lossless fp32 from the checkpoint
# =====================================================================================================================
def _bf(ckpt, name):
    t = ckpt.read(name)
    assert t.dtype not in (torch.float8_e4m3fn, torch.uint8, torch.int8), (name, t.dtype)
    return _f(t)


def _fp8(ckpt, prefix):
    return dequant_fp8_block32(ckpt.read(prefix + ".weight"), ckpt.read(prefix + ".scale"))


def load_ka_weights_fp32(ckpt, layer: int, rank: Optional[int] = None, world: int = 4, prefix: str = "layers",
                         device=None) -> dict:
    """fp32 weights of block KA for layer `layer` from the raw checkpoint (engine.ckpt.Ckpt: .text config, .read,
    .has).  Names (checkpoint dtype -> handling; runtime counterpart in RT/weights.py:91-131, :202-210):
      {p}.attn_norm.weight                     bf16 [5120]
      {p}.attn.wq_a.{weight,scale}             fp8 e4m3 [1280,5120] + ue8m0 32x32 -> dequant   (wqkv_a rows 0..1279)
      {p}.attn.wkv.{weight,scale}              fp8 [512,5120]                                   (wqkv_a rows 1280..)
      {p}.attn.q_norm.weight / kv_norm.weight  bf16 [1280] / [512]
      {p}.attn.wq_b.{weight,scale}             fp8 [32768,1280]   TP rows [8192r, 8192r+8192) (heads 16r..16r+15)
      {p}.attn.wo_a.{weight,scale}             fp8 [8192,4096]    TP rows [2048r, ..) (groups 2r, 2r+1); runtime
                                                                  dequantizes to bf16 at load (lossless)
      {p}.attn.wo_b.{weight,scale}             fp8 [5120,8192]    TP cols [2048r, ..)
      {p}.attn.attn_sink                       fp32 [64]          runtime: sink[16r:16r+16] padded to 64 with 0
      kv source:  {p}.attn.compressor.wkv.weight bf16 [512,5120], (ratio 2) .wgate.weight bf16 [512,5120]
                  (runtime c_wkv_gate = cat[wkv, wgate]), .norm.weight bf16 [512]
                  {p}.attn.indexer.wk.weight bf16 [128,512], .k_norm.weight bf16 [128]   (owns index K)
      index source: {p}.attn.indexer.wq_b.{weight,scale} fp8 [4096,1280]; .weights_proj.weight bf16 [32,5120]
      engram:     {p}.engram.q_weight / k_weight [4,5120]
    rank=None loads all 64 heads (recommended; per-rank partials are then column slices); rank=r slices heads.
    Index / compressor / engram weights are replicated (every rank holds all of them)."""
    tc = getattr(ckpt, "text", None) or {}
    p = f"{prefix}.{layer}"
    a = p + ".attn"
    W: dict = dict(layer=layer)
    ratios = tc.get("compress_ratios")
    W["ratio"] = int(ratios[layer]) if ratios is not None else None
    W["kv_source"] = ckpt.has(a + ".compressor.norm.weight")
    W["index_source"] = ckpt.has(a + ".indexer.wq_b.weight")
    W["owns_index_k"] = ckpt.has(a + ".indexer.wk.weight")
    W["engram"] = ckpt.has(p + ".engram.q_weight")
    if "kv_source_layer_ids" in tc:
        assert W["kv_source"] == (layer in tc["kv_source_layer_ids"]), "kv source mismatch"
    if "index_source_layer_ids" in tc:
        assert W["index_source"] == (layer in tc["index_source_layer_ids"]), "index source mismatch"
    W["attn_norm"] = _bf(ckpt, p + ".attn_norm.weight")
    W["wq_a"], W["wkv"] = _fp8(ckpt, a + ".wq_a"), _fp8(ckpt, a + ".wkv")
    W["q_norm"], W["kv_norm"] = _bf(ckpt, a + ".q_norm.weight"), _bf(ckpt, a + ".kv_norm.weight")
    wq_b, wo_a, wo_b = _fp8(ckpt, a + ".wq_b"), _fp8(ckpt, a + ".wo_a"), _fp8(ckpt, a + ".wo_b")
    sink = _f(ckpt.read(a + ".attn_sink"))
    if rank is None:
        h0, h1 = 0, N_HEADS
    else:
        hpr = N_HEADS // world
        h0, h1 = rank * hpr, (rank + 1) * hpr
    g0, g1 = h0 // HEADS_PER_GROUP, h1 // HEADS_PER_GROUP
    W["heads"] = (h0, h1)
    W["wq_b"] = wq_b[h0 * HEAD_DIM:h1 * HEAD_DIM].contiguous()
    W["wo_a"] = wo_a[g0 * O_LORA:g1 * O_LORA].contiguous()
    W["wo_b"] = wo_b[:, g0 * O_LORA:g1 * O_LORA].contiguous()
    W["attn_sink"] = sink[h0:h1].contiguous()
    if W["kv_source"]:
        c = a + ".compressor"
        W["c_wkv"] = _bf(ckpt, c + ".wkv.weight")
        if ckpt.has(c + ".wgate.weight"):
            W["c_wgate"] = _bf(ckpt, c + ".wgate.weight")
        W["c_norm"] = _bf(ckpt, c + ".norm.weight")
    if W["owns_index_k"]:
        W["i_wk"] = _bf(ckpt, a + ".indexer.wk.weight")
        W["i_k_norm"] = _bf(ckpt, a + ".indexer.k_norm.weight")
    if W["index_source"]:
        W["i_wq_b"] = _fp8(ckpt, a + ".indexer.wq_b")
        W["i_weights_proj"] = _bf(ckpt, a + ".indexer.weights_proj.weight")
    if W["engram"]:
        W["e_q_weight"] = _bf(ckpt, p + ".engram.q_weight")
        W["e_k_weight"] = _bf(ckpt, p + ".engram.k_weight")
    if device is not None:
        W = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in W.items()}
    return W


def ka_weights_from_runtime(Wl: dict, rank: int, world: int = 4) -> dict:
    """CROSS-CHECK ONLY: fp32 view of the runtime's processed weights c.W.layers[i] on rank `rank` (shares any
    load-time error with the implementation under test; the checkpoint loader is the reference).  MXFP8 linears via
    km.dequant_mxfp8_linear (RT/weights.py:28-48 swizzled per-row ue8m0)."""
    A = Wl["attn"]
    deq = km.dequant_mxfp8_linear
    hpr = N_HEADS // world
    W = dict(layer=Wl["id"], ratio=Wl["ratio"], kv_source="c_norm" in A, index_source="i_wq_b" in A,
             owns_index_k="i_wk" in A, engram="engram" in Wl, heads=(rank * hpr, (rank + 1) * hpr))
    qkv = deq(A["wqkv_a"])
    W.update(attn_norm=_f(Wl["attn_norm"]), wq_a=qkv[:Q_LORA], wkv=qkv[Q_LORA:], q_norm=_f(A["q_norm"]),
             kv_norm=_f(A["kv_norm"]), wq_b=deq(A["wq_b"]), wo_a=_f(A["wo_a"]), wo_b=deq(A["wo_b"]),
             attn_sink=_f(A["attn_sink"])[:hpr])
    if "c_wkv_gate" in A:
        W["c_wkv"], W["c_wgate"] = _f(A["c_wkv_gate"])[:HEAD_DIM], _f(A["c_wkv_gate"])[HEAD_DIM:]
    elif "c_wkv" in A:
        W["c_wkv"] = _f(A["c_wkv"])
    if "c_norm" in A:
        W["c_norm"] = _f(A["c_norm"])
    if "i_wk" in A:
        W["i_wk"], W["i_k_norm"] = _f(A["i_wk"]), _f(A["i_k_norm"])
    if "i_wq_b" in A:
        W["i_wq_b"], W["i_weights_proj"] = deq(A["i_wq_b"]), _f(A["i_weights_proj"])
    if "engram" in Wl:
        W["e_q_weight"], W["e_k_weight"] = _f(Wl["engram"]["q_weight"]), _f(Wl["engram"]["k_weight"])
    return W


# =====================================================================================================================
# 9. composition: block_ka in ideal fp32 math
# =====================================================================================================================
def block_ka_fp32ref(i: int, W: dict, h, prev_pre, v_pos, swa_cache, swa_idx, swa_len, *,
                    engram_kv=None, img_mask=None,
                    ext_cache=None, ext_idx=None, ext_len=None,
                    idx_cache=None, c_len=None, page_table=None,
                    c2_state=None, freqs_real=None, x_in=None, world: int = 4,
                    current_kv: str = "fp32", c_fp4_in_store: bool = True, model_fp4: bool = False,
                    index_scores: bool = True, tie_tol: float = 0.0, emulate: bool = False,
                    own_topk: bool = False) -> dict:
    """fp32 block_ka (RT/blocks.py:233-307) for target layer i, verify rows R (=6).

    own_topk (index-source layers, needs idx_cache): the attention reads the top-k of the fp32 indexer scores (the
    fp32 reference's own selection, min(K, c_len) per row, K = ext_idx.shape[1]) instead of the forced ext_idx, so the
    reference is the golden selection, not the starter's (T1.2 judges both implementations against it).

    Inputs (all taken at block ENTRY, before any KA_i write; tensors may live on CPU or GPU):
      W                 load_ka_weights_fp32(ckpt, i) (or a rank slice).  W["ratio"] must be set (config).
      h                 c.h [R,4,5120] bf16 residual stream;  prev_pre  c.prev_pre [R,4] fp32 (None at layer 0)
      v_pos             S.v_pos [R] int64 (positions L..L+R-1)
      swa_cache         S.swa[i] [pages, 149760] uint8 (page 256)
      swa_idx, swa_len  S.v_swa_idx [R,128] int32, S.v_swa_len [R]
      engram_kv         c.engram_kv[i] [R,25600] bf16 (engram layers 1, 14); img_mask  c.img_mask [R] (or [R,1,1]) bool
      ext_cache         ratio 1: S.c1 [pages,149760] (page 256); ratio 2: S.c2[kv_source_of(i)] [pages,74880] (page 128)
      ext_idx           FORCED compressed slots read by the attention: S.c1_idx / S.c2_idx [R,512] int32 at the time
                        of swapab_attention (c.trace("attn_idx.{i}") 2nd tensor; for index-source layers = this
                        layer's topk_transform_paged_v2 output)
      ext_len           S.c1_sp_len / S.c2_sp_len [R]
      idx_cache         S.idx[kv_source_of(i)] [pages, 8704] uint8 (index-source layers, scores only)
      c_len             S.c1_len / S.c2_len [R] (candidate count n < c_len); page_table S.pt1[0] (r=1) / S.pt[0] (r=2)
      c2_state          S.c2_state[i] [rows,1024] fp32 (ratio-2 kv sources; ring row REQ*RING + (pos0-1)%RING read)
      freqs_real        {0: S.freqs_real[0], 1: S.freqs_real[1]} (optional; else recomputed in fp32)
      x_in              optional attention input (e.g. c.pre_attn[0]) instead of recomputing hc collapse + norm
    Options:
      current_kv        "fp32": keys of rows written by this block this round are the fp32 reference fp32 values;
                        "stored": they are the decoded cache encoding (what the runtime's attention reads).
      c_fp4_in_store    compressed-KV store applies the model fp4 fake quant before the V4 encoder (runtime format).
      model_fp4         also apply the model fp4 fake quants inside the fp32 path (compressed latent read back by
                        attention for current rows, index K / Q in the scores).  Default off = ideal math.

    Outputs (compare as stated; e = ||X_impl - X_fp32|| / ||X_fp32||):
      o_partial {r: [R,5120] fp32}  -> c.o_partial on rank r (bf16).  MAIN floating output; also o_sum = sum_r.
      h [R,4,5120] fp32 (engram layers)  -> c.h (bf16) after the gate (and c.pre_attn becomes None).
      aux [R,5120] fp32 (layers 37-39)    -> the appended c.aux[-1] (bf16).
      swa_rows: slots v_loc=256+pos [R]; k [R,512] fp32; stored = v4_encode(k) (data, scale, dec)
                -> compare v4_decode(S.swa[i] after, slots) with stored dec (or with k).
      c_rows (kv sources): slots (c1: 256+pos all rows; c2: (256+pos)>>1 for odd pos only), latent (pre-RoPE),
                k (post-RoPE fp32), stored dec (after fp4 fake quant + V4 encode) -> compare v4_decode(ext pool).
      idx_rows (index-K owners): slots (same numbers as c_rows), k fp32 [n,128], stored (payload, exponents, dec)
                -> compare index_k_decode(S.idx[i] after, slots) with dec.
      c2_state_rows (ratio-2 kv sources): rows REQ*RING + pos%RING for EVEN pos, value fp32 [n,1024] = [kv | score]
                -> compare S.c2_state[i][rows] (fp32 stored as is).
      index (index sources): q_idx, w, scores [R, max c_len] (-inf past c_len), tie (topk_tie_check vs forced).
      Intermediates: x, qkv_a, q, o_attn [R,nh,512] (pre inverse RoPE), wo_a_out [R, nh/8*1024].
    Discrete outputs S.c1_idx / S.c2_idx: forced (input); judge only with `tie`.
    """
    dev = _f(h).device
    R = h.shape[0]
    ratio = W["ratio"]
    # emulate=True: the STARTER-PRECISION model (the second reference of docs/block_fp32_fp32ref.md): MXFP8 of the GEMM
    # inputs where the starter quantizes them, bf16 at its storage points, the current rows' keys read through the
    # cache encoding, the model fp4 fake quant of compressed KV, MXFP8 of wo_a's output before wo_b.
    B = km._bf16 if emulate else (lambda t: t)
    Q = (lambda t: km.mxfp8_quant_dequant(km._bf16(t))) if emulate else (lambda t: t)
    if emulate:
        current_kv, model_fp4 = "stored", True
    assert ratio in (0, 1, 2), "W['ratio'] missing: load with a checkpoint whose config has compress_ratios"
    pos = v_pos.long().to(dev)
    v_loc = SLOT0 + pos
    out: Dict[str, object] = {}
    hh = _f(h).to(dev)
    # ---- engram gate (RT/blocks.py:238-243)
    if i in ENGRAM:
        hn = engram_gate(hh, engram_kv.to(dev), W["e_q_weight"].to(dev), W["e_k_weight"].to(dev))
        if img_mask is not None:
            hn = torch.where(img_mask.to(dev).view(R, 1, 1), hh, hn)
        hh = hn
        out["h"] = hh
    if i in AUX_LAYERS:
        out["aux"] = aux_mean(hh)
    # ---- attention input + fused wq_a | wkv (RT/blocks.py:246-256); engram layers recompute from the new h
    x = _f(x_in).to(dev) if (x_in is not None and i not in ENGRAM) else attn_input(hh, prev_pre, W["attn_norm"].to(dev))
    x = B(x)
    qkv_a = B(torch.cat([linear(Q(x), W["wq_a"].to(dev)), linear(Q(x), W["wkv"].to(dev))], 1))
    out.update(x=x, qkv_a=qkv_a)
    cos_q, sin_q = rope_cos_sin(pos, ratio, freqs_real)
    cos1, sin1 = rope_cos_sin(pos, 1, freqs_real)
    # ---- compressor + index-K store (kv sources, RT/blocks.py:257-271)
    c_override = None
    idx_override = None
    if W.get("kv_source"):
        if ratio == 2:
            st = None
            if bool(pos[0] % 2 == 1):
                assert c2_state is not None, "ratio-2 kv source with odd pos0 needs c2_state"
                st = _f(c2_state[REQ * ring_size(R) + int(pos[0] - 1) % ring_size(R)])
            cc = c2_compress(x, W["c_wkv"].to(dev), W["c_wgate"].to(dev), W["c_norm"].to(dev), pos,
                             st.to(dev) if st is not None else None)
            rows = cc["odd"]
            gpos = cc["group_pos"]
            slots = v_loc >> 1
            ev = ~cc["odd"]
            out["c2_state_rows"] = dict(rows=REQ * ring_size(R) + pos[ev] % ring_size(R), value=cc["state_value"][ev])
            latent = cc["latent"]
        else:
            latent = c1_compress(x, W["c_wkv"].to(dev), W["c_norm"].to(dev))
            rows = torch.ones(R, dtype=torch.bool, device=dev)
            gpos = pos
            slots = v_loc
        cg, sg = rope_cos_sin(gpos.clamp_min(0), 1, freqs_real)
        kc = rope_tail(latent, cg, sg)
        data, scale, dec, v4in = compressed_store(kc[rows], c_fp4_in_store)
        out["c_rows"] = dict(slots=slots[rows], rows=rows, latent=latent[rows], k=kc[rows], stored=(data, scale, dec),
                             fp4_value=v4in)
        cur = fake_quant_compressed_kv(kc[rows]) if model_fp4 else kc[rows]
        c_override = (slots[rows], dec if current_kv == "stored" else cur)
        if W.get("owns_index_k"):
            ki = index_k(latent[rows], W["i_wk"].to(dev), W["i_k_norm"].to(dev), cg[rows], sg[rows])
            payload, expo, kdec = index_k_store(ki)
            out["idx_rows"] = dict(slots=slots[rows], k=ki, stored=(payload, expo, kdec))
            kcur = fake_quant_fp4_ue8m0(ki) if model_fp4 else ki
            idx_override = (slots[rows], kdec if current_kv == "stored" else kcur)
    # ---- query (RT/blocks.py:272-275)
    if emulate:
        y = B(rmsnorm(_f(qkv_a)[:, :Q_LORA], W["q_norm"].to(dev), EPS))
        q = B(rope_tail(linear(Q(y), W["wq_b"].to(dev)).view(R, -1, HEAD_DIM), cos_q, sin_q))
    else:
        y, q = q_path(qkv_a, W["q_norm"].to(dev), W["wq_b"].to(dev), cos_q, sin_q)
    out["q"] = q
    # ---- indexer scores for the near-tie check (RT/blocks.py:276-288); selection itself is forced
    if W.get("index_source") and index_scores and idx_cache is not None:
        qi = index_q(y, W["i_wq_b"].to(dev), cos1, sin1)
        if model_fp4:
            qi = fake_quant_fp4_ue8m0(qi)
        w = index_head_weights(x, W["i_weights_proj"].to(dev))
        cl = c_len.long().to(dev)
        N = int(cl.max())
        n = torch.arange(N, device=dev)
        cand_slots = index_slot_of(n, page_table[0] if page_table.dim() == 2 else page_table)
        kc_all = index_k_decode(idx_cache, cand_slots).to(dev)
        if idx_override is not None:
            m = cand_slots[:, None] == idx_override[0][None, :]
            hit = m.any(1)
            kc_all = torch.where(hit[:, None], _f(idx_override[1])[m.float().argmax(1)], kc_all)
        sc = indexer_scores_fp32(qi, w, kc_all)
        sc = torch.where(n[None, :] < cl[:, None], sc, torch.full_like(sc, float("-inf")))
        idx_info = dict(q_idx=qi, w=w, scores=sc, c_len=cl, cand_slots=cand_slots)
        if ext_idx is not None:
            pt_row = page_table[0] if page_table.dim() == 2 else page_table
            raw = raw_of_slot(ext_idx.to(dev), pt_row, (N + IDX_PAGE - 1) // IDX_PAGE)
            idx_info["selected_raw"] = raw
            idx_info["tie"] = topk_tie_check(sc, cl, raw, tie_tol)
        if own_topk and ext_idx is not None:  # the fp32 reference's own selection (slots, -1 padded)
            K = ext_idx.shape[1]
            pt_row = page_table[0] if page_table.dim() == 2 else page_table
            own = torch.full((R, K), -1, dtype=torch.long, device=dev)
            own_len = torch.zeros(R, dtype=torch.long, device=dev)
            for t in range(R):
                k = min(K, int(cl[t]))
                if k:
                    sel = torch.topk(sc[t, :int(cl[t])], k).indices
                    own[t, :k] = index_slot_of(sel, pt_row)
                own_len[t] = k
            ext_idx, ext_len = own, own_len
            idx_info["own_topk"] = True
            idx_info["own_idx"], idx_info["own_len"] = own, own_len
        out["index"] = idx_info
    # ---- SWA K (RT/blocks.py:289) + stored encoding
    k_swa = swa_k(qkv_a, W["kv_norm"].to(dev), cos_q, sin_q)
    sdata, sscale, sdec = v4_encode(k_swa)
    out["swa_rows"] = dict(slots=v_loc, k=k_swa, stored=(sdata, sscale, sdec))
    swa_cur = sdec if current_kv == "stored" else k_swa
    # ---- sparse attention (RT/blocks.py:290-303)
    keys = []
    ext_page = 256 if ratio == 1 else 128
    for t in range(R):
        sw, ex = attn_key_slots(swa_idx[t].to(dev), swa_len[t],
                                ext_idx[t].to(dev) if (ratio and ext_idx is not None) else None,
                                ext_len[t] if (ratio and ext_len is not None) else None)
        K = gather_keys(swa_cache, sw, 256, v_loc, swa_cur).to(dev)
        if ex is not None and ex.numel():
            ov = c_override if c_override is not None else (None, None)
            K = torch.cat([K, gather_keys(ext_cache, ex, ext_page, ov[0], ov[1]).to(dev)], 0)
        keys.append(K)
    o = B(sparse_attention(q, keys, W["attn_sink"].to(dev)))
    out["o_attn"] = o
    # ---- inverse RoPE + wo_a + wo_b (RT/blocks.py:305-307)
    a, parts = wo_path(o, cos_q, sin_q, W["wo_a"].to(dev), W["wo_b"].to(dev), head_lo=W["heads"][0], world=world)
    if emulate:  # wo_a writes MXFP8 (out_mxfp8=True) for the mxfp8 wo_b; per-rank partial stored bf16
        aq = Q(a)
        wb = _f(W["wo_b"].to(dev))
        hpr = N_HEADS // world
        parts = {}
        for r in range(world):
            lo, hi = r * hpr - W["heads"][0], (r + 1) * hpr - W["heads"][0]
            if lo < 0 or hi > o.shape[1]:
                continue
            c0, c1_ = lo // HEADS_PER_GROUP * O_LORA, hi // HEADS_PER_GROUP * O_LORA
            parts[r] = B(aq[:, c0:c1_] @ wb[:, c0:c1_].t())
    out["wo_a_out"] = a
    out["o_partial"] = parts
    out["o_sum"] = sum(parts.values()) if parts else None
    return out
