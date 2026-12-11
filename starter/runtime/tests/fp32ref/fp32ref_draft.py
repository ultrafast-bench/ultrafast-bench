"""fp32 reference ("fp32ref") ops for the draft-side blocks KI, KD, KDH and KE (+ target_embed) of DeepSeek-V4.1-Flash.

Plain torch, float32 only, no fused kernels / triton / CUDA extensions.  Path abbreviations as in the siblings:
  RT/  = starter/runtime/engine/
  SG/  = reference_code/sglang_unfused_reference/python/sglang/
  DS/  = SG/srt/models/deepseek_v4_dspark.py      (DSpark V4 draft model)
Siblings (frozen test code, imported by plain module name, never copied): fp32ref_km (km), fp32ref_ka (ka).

Rules (docs/block_fp32_fp32ref.md sec. 2), applied exactly as in KA / KM:
  * ideal fp32 math: no bf16 rounding points, no MXFP8 activation quantization (main_proj / wkv / wq_a / wq_b /
    wo_b / routed_quant / shared expert / engram wkv inputs), weights losslessly dequantized from the checkpoint;
  * outputs with a runtime-fixed storage format (the draft SWA cache rows S.dswa[s]) are computed in fp32 and then
    encoded with the runtime V4 encoder (ka.v4_encode); compare after decoding (ka.v4_decode);
  * cache rows not written by the block (earlier positions) are block inputs, decoded from the stored bytes;
  * discrete decisions are FORCED from the reference implementation: draft router ids (c.trace(f"router.d{s}", ids, w),
    RT/blocks.py:115), the Markov tokens (the previous token of every step is the reference's), and the engram hash
    ids (integers: recomputed here and compared EXACTLY; they are not floating outputs);
  * cross-rank all-reduce / gather = single-process fp32 sum over the full (unsharded) weights.

Model facts (RT/weights.py, RT/state.py, RT/blocks.py): H=5120, HC=4, 64 heads x 512 (448 nope + 64 rope), q_lora
1280, o_lora 1024 x 8 groups; draft = 3 DSpark stages "mtp.{0,1,2}" (ratio 0: SWA only, RoPE table freqs[0] =
base 10000, no YaRN); draft MoE 128 experts top-3, intermediate 2304 (runtime: 576 per rank padded to 640);
R_D = 5 draft rows (positions L..L+4), R_V = 6 verify rows; vocab 129280 = 4 x VLOC 32320 (no padding).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Sequence

import torch

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

import fp32ref_km as km  # noqa: E402
import fp32ref_ka as ka  # noqa: E402

_f = km._f
F32 = torch.float32
H, HC = 5120, 4
N_HEADS, HEAD_DIM, ROPE_DIM = 64, 512, 64
Q_LORA = 1280
EPS = km.EPS                 # 1e-20, RT/kern_rt.py:51 (every norm in these blocks)
DRAFT_EXPERTS, DRAFT_TOPK = 128, 3
DRAFT_RENORM_EPS = 0.0       # RT/blocks.py:110-114 (draft TopK path: no renormalize_epsilon -> 0.0)
ROUTED_SCALING = km.ROUTED_SCALING   # 1.5
IMAGE_TOKEN = km.IMAGE_TOKEN          # 129264
NOISE = 128799               # RT/state.py:28 (draft rows 1..4 input id)
VOCAB, VLOC = 129280, 32320
N_STAGES = 3
SLOT0 = 256
ENGRAM = {1: 0, 14: 1}       # RT/blocks.py:20 (layer -> hash layer index)
ENGRAM_DIM, ENGRAM_BLK = 256, 32     # RT/blocks.py:221-222


# =====================================================================================================================
# 0. weight loaders (raw checkpoint, lossless fp32).  ckpt = engine.ckpt.Ckpt (read(name, dim, start, stop), has, text)
# =====================================================================================================================
def _bf(ckpt, name):
    t = ckpt.read(name)
    assert t.dtype not in (torch.float8_e4m3fn, torch.uint8, torch.int8), (name, t.dtype)
    return _f(t)


def _fp8(ckpt, prefix):
    """{prefix}.weight e4m3 [N,K] + {prefix}.scale ue8m0 [ceil(N/32), K/32] -> fp32 (km.dequant_fp8_block32)."""
    return km.dequant_fp8_block32(ckpt.read(prefix + ".weight"), ckpt.read(prefix + ".scale"))


def load_draft_attn_fp32(ckpt, s: int, device=None) -> dict:
    """Draft stage s attention weights, all 64 heads (RT/weights.py:93-117 with fused_qkv=False, :255):
      mtp.{s}.attn_norm.weight, ffn_norm.weight              bf16 [5120]
      mtp.{s}.attn.wq_a / wkv / wq_b / wo_b .{weight,scale}  fp8 32x32 blocks  [1280,5120] / [512,5120] / [32768,1280]
                                                              / [5120,8192]  (runtime: wq_b TP rows, wo_b TP cols)
      mtp.{s}.attn.wo_a.{weight,scale}                        fp8 [8192,4096] (runtime dequantizes to bf16 at load)
      mtp.{s}.attn.q_norm / kv_norm .weight                   bf16 [1280] / [512]
      mtp.{s}.attn.attn_sink                                   fp32 [64] (runtime: rank slice padded to 64)
    (ka.load_ka_weights_fp32 is NOT reused: it reads compress_ratios[s] and asserts kv_source_layer_ids for the
    TARGET layer index s, which is wrong for the draft (s = 2 is a target kv-source layer).)"""
    p, a = f"mtp.{s}", f"mtp.{s}.attn"
    W = dict(stage=s, ratio=0, heads=(0, N_HEADS))
    W["attn_norm"] = _bf(ckpt, p + ".attn_norm.weight")
    W["ffn_norm"] = _bf(ckpt, p + ".ffn_norm.weight")
    W["wq_a"], W["wkv"], W["wq_b"] = _fp8(ckpt, a + ".wq_a"), _fp8(ckpt, a + ".wkv"), _fp8(ckpt, a + ".wq_b")
    W["wo_a"], W["wo_b"] = _fp8(ckpt, a + ".wo_a"), _fp8(ckpt, a + ".wo_b")
    W["q_norm"], W["kv_norm"] = _bf(ckpt, a + ".q_norm.weight"), _bf(ckpt, a + ".kv_norm.weight")
    W["attn_sink"] = _f(ckpt.read(a + ".attn_sink"))
    for k in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
        W[k] = _f(ckpt.read(f"{p}.{k}"))
    if device is not None:
        W = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in W.items()}
    return W


def load_draft_moe_small_fp32(ckpt, s: int, device=None) -> dict:
    """Router of draft stage s: gate_w = mtp.{s}.ffn.gate.weight [128,5120] (bf16).  The correction bias is ZERO:
    RT/weights.py:181-184 and SGLang v0.5.21 never load mtp.*.ffn.gate.bias(_vl), so the selection scores have no
    bias (only the tie check uses scores; the weights never use the bias)."""
    g = _f(ckpt.read(f"mtp.{s}.ffn.gate.weight"))
    out = dict(gate_w=g, gate_bias=torch.zeros(g.shape[0], dtype=F32))
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


def load_draft_experts_fp32(ckpt, s: int, ids, cache: Optional[dict] = None, device=None) -> dict:
    """{e: {"w1","w3","w2"} fp32 full I} for every expert id in `ids` (km.load_routed_expert_fp32, prefix "mtp":
    names mtp.{s}.ffn.experts.{e}.{w1,w2,w3}.{weight,scale}, MXFP4 e2m1 + ue8m0 per 32)."""
    cache = {} if cache is None else cache
    for e in sorted({int(x) for x in torch.as_tensor(ids).reshape(-1).tolist() if int(x) >= 0}):
        if e not in cache:
            W = km.load_routed_expert_fp32(ckpt, s, e, rank=None, prefix="mtp")
            cache[e] = {k: (v.to(device) if device is not None else v) for k, v in W.items()}
    return cache


def load_draft_shared_fp32(ckpt, s: int, device=None) -> dict:
    """Shared expert of stage s (mtp.{s}.ffn.shared_experts.{w1,w2,w3}, fp8 32x32), full I (km.load_shared_expert_fp32)."""
    W = km.load_shared_expert_fp32(ckpt, s, rank=None, prefix="mtp")
    return {k: (v.to(device) if device is not None else v) for k, v in W.items()}


def load_ki_fp32(ckpt, device=None) -> dict:
    """KI weights: mtp.0.main_proj (fp8 [5120,15360] + 32x32 ue8m0), mtp.0.main_norm.weight bf16 [5120],
    mtp.{s}.attn.wkv (fp8 [512,5120]) and .kv_norm.weight for s = 0..2 (runtime c.W.commit_wkv stacks the three
    wkv, RT/weights.py:265-267; SGLang CommitKvProj, DS:947-956)."""
    W = dict(main_proj=_fp8(ckpt, "mtp.0.main_proj"), main_norm=_bf(ckpt, "mtp.0.main_norm.weight"),
             wkv=[_fp8(ckpt, f"mtp.{s}.attn.wkv") for s in range(N_STAGES)],
             kv_norm=[_bf(ckpt, f"mtp.{s}.attn.kv_norm.weight") for s in range(N_STAGES)])
    if device is not None:
        W = {k: ([x.to(device) for x in v] if isinstance(v, list) else v.to(device)) for k, v in W.items()}
    return W


def load_kdh_fp32(ckpt, vocab_lo: int = 0, vocab_hi: int = VOCAB, device=None) -> dict:
    """KDH weights for vocab rows [vocab_lo, vocab_hi) (rank r: [32320r, 32320(r+1))):
      norm      mtp.2.norm.weight                      bf16 [5120]
      head      head.weight[vocab_lo:vocab_hi]          bf16 [n,5120]   (kept in its checkpoint dtype; converted to fp32
                                                                         chunkwise by draft_head_logits: 2.6 GB fp32 full)
      markov_w1 mtp.2.markov_head.embed.weight          [129280, rank]  (replicated in the runtime)
      markov_w2 mtp.2.markov_head.head.weight[lo:hi]    [n, rank]       (runtime: rank rows)
    RT/weights.py:234-263."""
    W = dict(norm=_bf(ckpt, "mtp.2.norm.weight"),
             head=ckpt.read("head.weight", 0, vocab_lo, vocab_hi),
             markov_w1=_f(ckpt.read("mtp.2.markov_head.embed.weight")),
             markov_w2=_f(ckpt.read("mtp.2.markov_head.head.weight", 0, vocab_lo, vocab_hi)),
             vocab_lo=vocab_lo, vocab_hi=vocab_hi)
    if device is not None:
        W = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in W.items()}
    return W


def load_embed_rows_fp32(ckpt, ids) -> torch.Tensor:
    """embed.weight rows for token ids (bf16 -> fp32, lossless); reads only those rows."""
    ids = [int(x) for x in torch.as_tensor(ids).reshape(-1).tolist()]
    return torch.stack([_f(ckpt.read("embed.weight", 0, t, t + 1))[0] for t in ids])


def load_engram_fp32(ckpt, layer: int, device=None) -> dict:
    """Engram weights of target layer 1 or 14 that KE uses (RT/weights.py:202-211):
      layers.{l}.engram.wkv.{weight,scale}  fp8 [25600, 6144] + 32x32 ue8m0 -> fp32 (replicated in the runtime)
    The table (layers.{l}.engram.embed.weight e4m3 [rows,256] + .embed.scale ue8m0 [rows,8]) is huge and row-sharded
    in the runtime (rank r: rows [n r/4, n (r+1)/4)); read only the gathered rows with load_engram_rows_fp32."""
    W = dict(layer=layer, wkv=_fp8(ckpt, f"layers.{layer}.engram.wkv"))
    if device is not None:
        W["wkv"] = W["wkv"].to(device)
    return W


def load_engram_rows_fp32(ckpt, layer: int, ids) -> torch.Tensor:
    """Dequantized table rows [n, 256] fp32 = e4m3 * 2^(e-127), one ue8m0 exponent per 32 values (exact; the kernel
    SG/kernels/ops/embeddings/engram_gather.py:38-46 computes the same product then rounds once to bf16, dropped here;
    byte 0 decodes to 2^-127 there and in km.e8m0_to_f32 alike)."""
    p = f"layers.{layer}.engram.embed"
    rows = []
    for r in [int(x) for x in torch.as_tensor(ids).reshape(-1).tolist()]:
        w = ckpt.read(p + ".weight", 0, r, r + 1)
        sc = ckpt.read(p + ".scale", 0, r, r + 1)
        rows.append((w.to(F32) * km.e8m0_to_f32(sc).repeat_interleave(ENGRAM_BLK, dim=-1))[0])
    return torch.stack(rows)


# =====================================================================================================================
# 1. shared pieces
# =====================================================================================================================
def draft_k_row(kv, kv_norm, cos, sin, eps: float = EPS):
    """K/V row stored in the draft SWA cache: RoPE_tail(RMSNorm(kv, kv_norm)) (dims 448..511, non-neox pairs).
    Kernel fused_k_norm_rope_flashmla (SG/kernels/ops/attention/dsv4/elementwise.py, CS/main_norm_rope.cuh:279-415),
    called with freqs[0] (RT/blocks.py:70, :81); model DS:152-183 (set_swa_key_buffer_radix_fused_norm_rope).
    Same math as ka.swa_k without the qkv_a slicing."""
    return ka.rope_tail(km.rmsnorm(kv, kv_norm, eps), cos, sin)


def encode_rows(k_fp32):
    """Runtime V4 cache encoding of fp32 rows (ka.v4_encode): (data u8 [n,576], scale u8 [n,8], decoded fp32 [n,512])."""
    return ka.v4_encode(k_fp32)


# =====================================================================================================================
# 2. KI: draft input (RT/blocks.py:53-71; SGLang DS:932-976 project_target_hidden + write_target_hidden_kv)
# =====================================================================================================================
def block_ki_fp32ref(W: dict, aux, ki_commit, ki_pos, ki_loc, freqs_real=None, eps: float = EPS) -> dict:
    """fp32 block_ki.

    Inputs at block entry:  aux = S.aux [6, 15360] bf16 (hidden of target layers 37|38|39 of the previous verify,
    each h.mean(dim=1) of KA's input, RT/blocks.py:244-245 + :361);  ki_commit = S.ki_commit [1] int32;
    ki_pos = S.ki_pos [6] int64;  ki_loc = S.ki_loc [6] int64;  W = load_ki_fp32(ckpt);  freqs_real = S.freqs_real
    (optional; ka.rope_cos_sin recomputes the ratio-0 table otherwise).
        main_x = RMSNorm(aux @ main_proj^T, main_norm)                    (DS:932-935; RT/blocks.py:66-67)
        kv_s   = main_x @ wkv_s^T                                         (CommitKvProj DS:947-956; RT/blocks.py:68)
        k_s    = RoPE_{freqs[0]}(RMSNorm(kv_s, kv_norm_s), ki_pos)        (RT/blocks.py:69-71)
    Only rows j < ki_commit are written (swa_loc = -1 otherwise, RT/blocks.py:65).
    Outputs: rows[s] = dict(slots = ki_loc[:commit] (flat slot ids of S.dswa[s], page 256), k fp32 [n,512],
    stored = v4_encode(k)) -> compare ka.v4_decode(S.dswa[s] after KI, slots) with stored[2] (the encoded fp32 value);
    plus main_x (intermediate)."""
    dev = _f(aux).device
    n = int(torch.as_tensor(ki_commit).reshape(-1)[0])
    pos = ki_pos.long().to(dev)[:n]
    slots = ki_loc.long().to(dev)[:n]
    x = _f(aux).to(dev)[:n]
    main_x = km.rmsnorm(ka.linear(x, W["main_proj"].to(dev)), W["main_norm"].to(dev), eps)
    cos, sin = ka.rope_cos_sin(pos, 0, freqs_real)
    rows = []
    for s in range(N_STAGES):
        kv = ka.linear(main_x, W["wkv"][s].to(dev))
        k = draft_k_row(kv, W["kv_norm"][s].to(dev), cos.to(dev), sin.to(dev), eps)
        rows.append(dict(slots=slots, k=k, stored=encode_rows(k)))
    return dict(main_x=main_x, rows=rows, n_written=n)


# =====================================================================================================================
# 3. KD: draft trunk (RT/blocks.py:74-165; SGLang DS:978-1009 forward + DS:730-770 _forward_hc_pre_from_prev)
# =====================================================================================================================
def draft_attention(s: int, W: dict, x, d_pos, d_loc, dswa, d_swa_idx, d_swa_len, freqs_real=None,
                    current_kv: str = "fp32", eps: float = EPS, world: int = 4) -> dict:
    """Draft attention of stage s (RT/blocks.py:78-95; SGLang DSparkAttention.forward DS:252-367, _compute_q DS:185-213).
        kv  = x @ wkv^T ; k = RoPE(RMSNorm(kv, kv_norm), d_pos)  -> written to S.dswa[s] at d_swa_loc (= d_loc)
        q   = RoPE(RMSNorm(x @ wq_a^T, q_norm) @ wq_b^T, d_pos)  per head [5,64,512]  (q_head_norm False: rope only)
        o   = sink attention over the keys S.d_swa_idx[t, :d_swa_len[t]] (ka.sparse_attention, scale 512^-0.5, V = K)
              BLOCK-NON-CAUSAL: every draft row sees the window of min(L,128) committed positions AND all 5 block rows
              (RT/blocks.py:404-411 builds one identical index row for the 5 rows)
        out = sum_r wo_b_r( wo_a_r( inverse-RoPE(o) ) )   (DS:325-366; RT/blocks.py:91-95, all-reduce = sum)
    Keys of the 5 block rows: this stage's fp32 values (current_kv "fp32", ideal) or their cache encoding ("stored");
    all other window keys are decoded from S.dswa[s] at block entry (written by KI / earlier rounds)."""
    dev = _f(x).device
    pos = d_pos.long().to(dev)
    loc = d_loc.long().to(dev)
    cos, sin = ka.rope_cos_sin(pos, 0, freqs_real)
    cos, sin = cos.to(dev), sin.to(dev)
    k = draft_k_row(ka.linear(x, W["wkv"].to(dev)), W["kv_norm"].to(dev), cos, sin, eps)
    stored = encode_rows(k)
    q = km.rmsnorm(ka.linear(x, W["wq_a"].to(dev)), W["q_norm"].to(dev), eps)
    q = ka.rope_tail(ka.linear(q, W["wq_b"].to(dev)).view(x.shape[0], -1, HEAD_DIM), cos, sin)
    cur = stored[2] if current_kv == "stored" else k
    keys = []
    for t in range(x.shape[0]):
        sw, _ = ka.attn_key_slots(d_swa_idx[t].to(dev), d_swa_len[t])
        keys.append(ka.gather_keys(dswa, sw, 256, loc, cur).to(dev))
    o = ka.sparse_attention(q, keys, W["attn_sink"].to(dev))
    a, parts = ka.wo_path(o, cos, sin, W["wo_a"].to(dev), W["wo_b"].to(dev), head_lo=0, world=world)
    out = sum(parts.values())
    return dict(k=k, stored=stored, slots=loc, q=q, o_attn=o, wo_a_out=a, out=out)


def draft_moe(x, Wm: dict, experts: dict, sh: dict, ids, n_real: Optional[int] = None, decide=None,
              loader=None) -> dict:
    """Draft MoE (RT/blocks.py:98-131 with n_exp 128, topk 3, no VL bias; finalize + all-reduce RT/blocks.py:148-149):
        logits = x @ gate_w^T ;  w_k = sqrtsoftplus(logit[id_k]) / sum_k (...) * 1.5   (renormalize eps 0.0)
        y      = sum_k w_k expert_{id_k}(x) + shared(x)   (SwiGLU clamp 10, full I; km.moe_local, ideal math)
    ids [5,3] FORCED (c.trace(f"router.d{s}") 1st tensor).  tie_margin < 0 means fp32 ranks an unchosen expert higher
    (scores = sqrtsoftplus(logits) + zero bias)."""
    logits = km.router_logits(x, Wm["gate_w"].to(x.device))
    scores = km.router_selection_scores(logits, Wm["gate_bias"].to(x.device))
    if decide is not None:  # decision-following diagnostic: another legitimate expert set (fp32ref.draft_alternatives)
        ids = decide(scores, ids)
        experts = loader(ids)
    w = km.router_weights_for_ids(logits, ids.to(x.device), DRAFT_RENORM_EPS, ROUTED_SCALING, n_real)
    y = km.moe_local(x, ids.to(x.device), w, experts, sh)
    return dict(logits=logits, scores=scores, router_w=w, tie_margin=km.router_tie_margin(scores, ids.to(x.device)),
                y=y, ids=ids)


def draft_stage(s: int, W: dict, Wm: dict, experts: dict, sh: dict, ids, h, prev_pre, d_pos, d_loc, dswa,
                d_swa_idx, d_swa_len, freqs_real=None, current_kv: str = "fp32", eps: float = EPS, decide=None,
                loader=None) -> dict:
    """One DSpark stage, hc_pre_from_prev_sublayer form (RT/blocks.py:134-153; DS:730-770):
        x      = RMSNorm(h[:,0]) if prev_pre is None (SG/srt/models/deepseek_v4.py:3234-3235) else
                 RMSNorm(sum_c prev_pre[c] h[c], attn_norm)       (hc_combine_norm)
        x      = draft_attention(x)
        a_*    = hc_mix_stats_sinkhorn(h, hc_attn_*)              (stats of the stage INPUT h)
        h_mid  = a_post x + comb^T h                              (mhc_post_split_h, SG/kernels/ops/layernorm/
                                                                   mhc_post_split_h.py:9-25 == km.mhc_post)
        x_ffn  = RMSNorm(sum_c a_pre[c] h_mid[c], ffn_norm)
        y      = draft_moe(x_ffn)                                 (finalize + all-reduce)
        f_*    = hc_mix_stats_sinkhorn(h_mid, hc_ffn_*)
        h_out  = f_post y + comb^T h_mid ;  returns (h_out, f_pre)."""
    hh = _f(h)
    dev = hh.device
    x = ka.attn_input(hh, prev_pre, W["attn_norm"].to(dev), eps)
    att = draft_attention(s, W, x, d_pos, d_loc, dswa, d_swa_idx, d_swa_len, freqs_real, current_kv, eps)
    a_pre, a_post, a_comb = km.hc_mix_stats_sinkhorn(hh.flatten(1), W["hc_attn_fn"].to(dev),
                                                     W["hc_attn_scale"].to(dev), W["hc_attn_base"].to(dev))
    h_mid = km.mhc_post(att["out"], hh, a_post, a_comb)
    x_ffn = km.rmsnorm(km.hc_collapse(h_mid, a_pre), W["ffn_norm"].to(dev), eps)
    moe = draft_moe(x_ffn, Wm, experts, sh, ids, n_real=x_ffn.shape[0],
                    decide=(lambda sc, i: decide(s, sc, i)) if decide is not None else None,
                    loader=(lambda i: loader(s, i)) if loader is not None else None)
    f_pre, f_post, f_comb = km.hc_mix_stats_sinkhorn(h_mid.flatten(1), W["hc_ffn_fn"].to(dev),
                                                     W["hc_ffn_scale"].to(dev), W["hc_ffn_base"].to(dev))
    h_out = km.mhc_post(moe["y"], h_mid, f_post, f_comb)
    return dict(x_attn_in=x, attn=att, h_mid=h_mid, x_ffn=x_ffn, moe=moe, h=h_out, pre=f_pre,
                a_pre=a_pre, a_post=a_post, a_comb=a_comb, f_post=f_post, f_comb=f_comb)


def draft_embed(embed_rows) -> torch.Tensor:
    """h0 = embed(draft_ids) repeated over the 4 hc streams [5,4,5120] (RT/blocks.py:158-161; DS:978-986).
    vocab_parallel_embedding + all-reduce is exact (one owning rank, others 0): embed_rows = load_embed_rows_fp32(
    ckpt, [bonus, NOISE x4])."""
    e = _f(embed_rows)
    return e.unsqueeze(1).repeat(1, HC, 1)


def block_kd_fp32ref(stage_w: Sequence[dict], stage_moe: Sequence[dict], stage_experts: Sequence[dict],
                    stage_shared: Sequence[dict], router_ids: Sequence[torch.Tensor], embed_rows, d_pos, d_loc,
                    dswa: Sequence[torch.Tensor], d_swa_idx, d_swa_len, freqs_real=None,
                    current_kv: str = "fp32", eps: float = EPS, decide=None, loader=None) -> dict:
    """fp32 block_kd (RT/blocks.py:156-165; DS:988-1009 without the final hc_combine, which KDH does).

    Inputs at block entry:
      embed_rows   embed.weight rows of S.draft_ids = [S.bonus, NOISE x4] (load_embed_rows_fp32)
      d_pos, d_loc S.d_pos [5] (= L..L+4), S.d_loc [5] (= 256 + d_pos = S.d_swa_loc)
      dswa[s]      S.dswa[s] [pages, 149760] uint8 AFTER KI (window rows of positions < L)
      d_swa_idx    S.d_swa_idx [5, 192] int32;  d_swa_len S.d_swa_len [5] int32
      router_ids   [ids_d0, ids_d1, ids_d2], each [5,3] int32 from c.trace("router.d{s}")
      stage_w[s] = load_draft_attn_fp32(ckpt, s); stage_moe[s] = load_draft_moe_small_fp32(ckpt, s);
      stage_experts[s] = load_draft_experts_fp32(ckpt, s, router_ids[s]); stage_shared[s] = load_draft_shared_fp32.
    Outputs (fp32; compare e = ||X_impl - X_fp32|| / ||X_fp32||):
      h_draft  [5,4,5120]  -> c.h_draft (bf16)          MAIN output
      pre_draft [5,4]      -> c.pre_draft (fp32)
      cache_rows[s] = dict(slots = d_loc, k fp32 [5,512], stored = v4_encode(k)) -> ka.v4_decode(S.dswa[s] after KD,
                      slots) vs stored[2]
      stages[s]: intermediates incl. moe.tie_margin [5] (router near-tie check vs the forced ids).
    Integer side effect (exact): S.draft_ids[0] = S.bonus."""
    h = draft_embed(embed_rows)
    pre = None
    stages, cache_rows = [], []
    for s in range(N_STAGES):
        st = draft_stage(s, stage_w[s], stage_moe[s], stage_experts[s], stage_shared[s], router_ids[s], h, pre,
                         d_pos, d_loc, dswa[s], d_swa_idx, d_swa_len, freqs_real, current_kv, eps, decide, loader)
        stages.append(st)
        cache_rows.append(dict(slots=st["attn"]["slots"], k=st["attn"]["k"], stored=st["attn"]["stored"]))
        h, pre = st["h"], st["pre"]
    return dict(h_draft=h, pre_draft=pre, cache_rows=cache_rows, stages=stages)


# =====================================================================================================================
# 4. KDH: draft head + 5 Markov steps (RT/blocks.py:168-203; DS:1004-1044, DS:517-540, sharded_greedy.py:8-61)
# =====================================================================================================================
def draft_head_hidden(h_draft, pre_draft, norm_w, eps: float = EPS):
    """hn = RMSNorm(sum_c pre_draft[c] h_draft[c], mtp.2.norm)  [5,5120]  (hc_combine DS:1004-1007 / mhc.py:2716;
    last.norm DS:1036; RT/blocks.py:176-177)."""
    return km.rmsnorm(km.hc_collapse(h_draft, pre_draft), norm_w, eps)


def draft_head_logits(hn, head, chunk: int = 16384):
    """base [5, n] = hn @ head^T in fp32 (RT/blocks.py:178 bf16 matmul -> bf16 logits; rounding dropped).
    head: rows [n,5120] in any float dtype, converted chunkwise."""
    hn = _f(hn)
    outs = [hn @ _f(head[i:i + chunk]).to(hn.device).t() for i in range(0, head.shape[0], chunk)]
    return torch.cat(outs, 1)


def block_kdh_fp32ref(W: dict, h_draft, pre_draft, bonus, ref_tokens, eps: float = EPS) -> dict:
    """fp32 block_kdh with the Markov chain FORCED to the reference tokens.

    Inputs: h_draft c.h_draft [5,4,5120] (bf16), pre_draft c.pre_draft [5,4]; bonus S.bonus [1]; ref_tokens = the
    reference's 5 draft tokens (S.verify_ids[1:] after KDH, or c.tf_draft under teacher forcing, RT/blocks.py:188-190);
    W = load_kdh_fp32(ckpt, lo, hi) (full vocab recommended; a rank shard gives that shard's logits only).
    Step k (k = 0..4), prev_0 = bonus, prev_k = ref_tokens[k-1] (forced):
        logits_k[v] = base[k, v] + markov_w2[v] . markov_w1[prev_k]     (DS:465-509, DS:530-535; RT/blocks.py:181-184)
        tok_k = argmax_v logits_k (ties -> lowest global id, NaN wins: sharded_greedy.py:25-30, :56-60)
    Outputs: logits [5, n] fp32 (vocab rows [lo,hi)); argmax [5] (global ids); margin [5] = logits[ref] - max_{v!=ref}
    (only meaningful with the full vocab; < -delta => the reference token is not the fp32 argmax beyond a near tie);
    hn [5,5120].  The tokens themselves are compared exactly against the reference (S.verify_ids[1:])."""
    hh = _f(h_draft)
    dev = hh.device
    hn = draft_head_hidden(hh, _f(pre_draft).to(dev), W["norm"].to(dev), eps)
    base = draft_head_logits(hn, W["head"])
    lo = int(W.get("vocab_lo", 0))
    ref = torch.as_tensor(ref_tokens).reshape(-1).long().to(dev)
    prev = torch.cat([torch.as_tensor(bonus).reshape(-1).long().to(dev), ref[:-1]])
    w1, w2 = _f(W["markov_w1"]).to(dev), _f(W["markov_w2"]).to(dev)
    logits = base + w1[prev] @ w2.t()
    am = logits.argmax(1) + lo   # torch.argmax returns the first maximal index (lowest id)
    margin = torch.full((logits.shape[0],), float("nan"), device=dev)
    for k in range(logits.shape[0]):
        r = int(ref[k]) - lo
        if 0 <= r < logits.shape[1]:
            other = logits[k].clone()
            other[r] = float("-inf")
            margin[k] = logits[k, r] - other.max()
    return dict(hn=hn, base=base, logits=logits, argmax=am, margin=margin, prev=prev, vocab_lo=lo)


# =====================================================================================================================
# 5. KE: engram hash ids, table gather, wkv (RT/blocks.py:206-225) + target_embed (RT/blocks.py:338-344)
# =====================================================================================================================
def engram_hash_ids_ref(verify_ids, v_pos, history_row, eh: dict, block: int = None,
                        image_token_id: int = IMAGE_TOKEN) -> dict:
    """Integer reference of K.engram_hash_ids(mode=MODE_VERIFY, req_slots=S.req1, block=R_V, num_real=R_V)
    (SG/kernels/ops/embeddings/engram_hash.py:84-186 kernel; torch twin SG/srt/layers/engram.py:380-445 + :187-207).
    verify_ids S.verify_ids [T] (T = 6, one request), v_pos S.v_pos [T], history_row = S.engram_hist[REQ] [n-1]
    (oldest first, at KE entry), eh = c.eh (RT/engram_tables.py:78-99: token_map, multipliers [L,n], primes
    [L,n-1,H], offsets [L,(n-1)H], pad_id, mm_pad_shift).
      tok[t,s]   = verify_ids[t-s] if s <= t else history[n-2-(s-t-1)]            (shift s = 0..n-1)
      tok        = image_token if tok >= mm_pad_shift ;  blocked = cummax_s(pos[t] < s  or  tok == image_token)
      comp       = pad_id if blocked else token_map[tok]
      prod[l,s]  = comp[s] * mult[l,s]  (int64, no overflow: mult < 2^63/vocab)
      hash[l, (i-1)H + h] = (XOR_{s<=i} prod[l,s]) mod primes[l,i-1,h] + offsets[l,(i-1)H+h],  i = 1..n-1
    Returns dict(hash_ids [T, L, (n-1)H] int64 (compare EXACTLY with the runtime's), tokens [T,n])."""
    ids = torch.as_tensor(verify_ids).reshape(-1).long()
    dev = ids.device
    T = ids.numel()
    block = T if block is None else block
    mult = eh["multipliers"].long().to(dev)
    L, n = mult.shape
    primes = eh["primes"].long().to(dev)
    Hh = primes.shape[-1]
    offsets = eh["offsets"].long().to(dev).view(L, n - 1, Hh)
    hist = torch.as_tensor(history_row).reshape(-1).long().to(dev)
    t = torch.arange(T, device=dev)
    off = t - torch.div(t, block, rounding_mode="floor") * block
    sh = torch.arange(n, device=dev)
    from_batch = sh[None, :] <= off[:, None]
    in_batch = ids[(t[:, None] - sh[None, :]).clamp_min(0)]
    hcol = (n - 2 - (sh[None, :] - off[:, None] - 1)).clamp(0, n - 2)
    tok = torch.where(from_batch, in_batch, hist[hcol])
    blocked = v_pos.long().to(dev)[:, None] < sh[None, :]
    if image_token_id is not None:
        tok = torch.where(tok >= int(eh["mm_pad_shift"]), torch.full_like(tok, image_token_id), tok)
        blocked = (blocked | (tok == image_token_id)).to(torch.int32).cummax(-1).values.bool()
    tm = eh["token_map"].long().to(dev)
    mapped = tm[tok.clamp(0, tm.numel() - 1)]
    comp = torch.where(blocked, torch.full_like(mapped, int(eh["pad_id"])), mapped)
    prod = comp[:, None, :] * mult[None, :, :]                     # [T, L, n]
    rolling = prod[..., 0]
    cols = []
    for i in range(1, n):
        rolling = torch.bitwise_xor(rolling, prod[..., i])
        cols.append(torch.remainder(rolling[..., None], primes[None, :, i - 1, :]) + offsets[None, :, i - 1, :])
    return dict(hash_ids=torch.cat(cols, -1), tokens=tok)


def engram_kv_fp32ref(table_rows, wkv) -> torch.Tensor:
    """c.engram_kv[layer] = flatten(rows [T, 24, 256]) @ wkv^T  -> [T, 25600] fp32 (RT/blocks.py:219-224;
    SG/srt/layers/engram.py Engram.forward :906-930: emb = embed(hash_ids); kv = wkv(emb.flatten(-2))).
    The sharded gather + all-reduce is exact (each id owned by exactly one rank): table_rows are the full-table rows."""
    r = _f(table_rows)
    return ka.linear(r.reshape(r.shape[0], -1), wkv.to(r.device))


def block_ke_fp32ref(ckpt, verify_ids, v_pos, history_row, eh: dict, engram_w: Optional[Dict[int, dict]] = None,
                    hash_ids_ref=None, embed_rows=None) -> dict:
    """fp32 block_ke (+ target_embed).

    Inputs at block entry: S.verify_ids [6] (after KDH, possibly teacher-forced), S.v_pos [6], S.engram_hist[REQ]
    (REQ = 256) [3] int32, c.eh; weights load_engram_fp32(ckpt, 1|14) and the gathered table rows read from the
    checkpoint.  hash_ids_ref: the runtime's hash ids [6, 2, 24] (if given, the table rows are gathered with the
    REFERENCE ids, i.e. forced, and `hash_equal` reports the exact integer comparison).
    Outputs:
      hash_ids [6,2,24] int64 (exact);  engram_kv {1: [6,25600], 14: [6,25600]} fp32 -> c.engram_kv[l] (bf16);
      img_mask [6] bool = (verify_ids == 129264) -> c.img_mask (exact);
      h [6,4,5120] fp32 = embed(verify_ids) repeated (target_embed, RT/blocks.py:338-344; only if embed_rows given,
      = load_embed_rows_fp32(ckpt, verify_ids)) -> c.h (bf16; exact in bf16)."""
    hs = engram_hash_ids_ref(verify_ids, v_pos, history_row, eh)
    ids_used = hs["hash_ids"] if hash_ids_ref is None else torch.as_tensor(hash_ids_ref).long().to(hs["hash_ids"].device)
    out = dict(hash_ids=hs["hash_ids"], tokens=hs["tokens"])
    if hash_ids_ref is not None:
        out["hash_equal"] = bool(torch.equal(hs["hash_ids"].cpu(), torch.as_tensor(hash_ids_ref).long().cpu()))
    out["engram_kv"] = {}
    for layer, hidx in ENGRAM.items():
        Wl = engram_w[layer] if engram_w is not None and layer in engram_w else load_engram_fp32(ckpt, layer)
        ids = ids_used[:, hidx]                                       # [6, 24]
        rows = load_engram_rows_fp32(ckpt, layer, ids.reshape(-1)).view(ids.shape[0], ids.shape[1], ENGRAM_DIM)
        out["engram_kv"][layer] = engram_kv_fp32ref(rows.to(Wl["wkv"].device), Wl["wkv"])
    out["img_mask"] = torch.as_tensor(verify_ids).reshape(-1) == IMAGE_TOKEN
    if embed_rows is not None:
        out["h"] = _f(embed_rows).unsqueeze(1).repeat(1, HC, 1)
    return out
