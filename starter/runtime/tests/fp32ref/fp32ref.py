"""fp32 reference ("fp32ref") implementations of the blocks, for the block-level precision check.

See docs/block_fp32_fp32ref.md.  Each fp32 reference reads the block's inputs from the live (restored) runtime state / round
context, recomputes the block's floating outputs in fp32 with plain torch ops (no fused kernels), and returns
{output name: fp32 tensor}.  Discrete decisions (router ids, top-k indices, argmax) are taken from the reference
implementation's outputs (`ref_after`), so the floating errors contain no flip noise.

Semantics follow reference/sglang (the starter's kernels):
  hc_combine(x_flat, pre, hc)  y[m, :] = sum_k pre[m, k] * x[m, k, :]      (sglang mhc.hc_combine)
  rmsnorm(x, w, eps)           x * rsqrt(mean(x^2) + eps) * w
"""
from __future__ import annotations

import torch
import torch.distributed as dist


def kv_source_of(i: int) -> int:
    """Frozen copy of the starter's kv_source_of (engine/blocks.py): which layer's compressed KV / index K layer i
    reads.  The fp32 reference never imports the submission's engine.blocks."""
    return 2 if 2 <= i <= 7 else 8 if 8 <= i <= 13 else 14 if 14 <= i <= 19 else 20


def _f(t):
    return t.detach().float()


def hc_combine(x_flat, pre, hc):
    m = x_flat.shape[0]
    return (_f(pre).view(m, hc, 1) * _f(x_flat).view(m, hc, -1)).sum(dim=1)


def rmsnorm(x, w, eps):
    x = _f(x)
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * _f(w)


def _all_gather_rank_major(t, world):
    """fp32 all-gather over the (gloo) process group; returns [world, *t.shape] on t's device."""
    parts = [torch.empty_like(t.cpu()) for _ in range(world)]
    dist.all_gather(parts, t.cpu().contiguous())
    return torch.stack(parts).to(t.device)


def fp32ref_kh(c, ref_after, eps):
    """KH: hc fold with layer 39's ffn pre-mix, RMSNorm, LM head on the vocab shard, rank-major gather."""
    from engine.state import R_V, VOCAB
    y = hc_combine(c.h.flatten(1), c.prev_pre, 4)
    y = rmsnorm(y, c.W.norm, eps)
    shard = y @ _f(c.W.head).T                                   # [R_V, VLOC]
    g = _all_gather_rank_major(shard, c.world)                   # [world, R_V, VLOC]
    full = g.permute(1, 0, 2).reshape(R_V, VOCAB)
    return {"c.logits": full}


def fp32ref_km(c, ref_after, eps, layer, captured):
    """KM of target layer `layer` (docs/block_fp32_fp32ref.md; ops in dev/fp32ref_km.py).  Weights are dequantized
    from the checkpoint ($NMB_CKPT) with the full intermediate size, so the per-rank TP partials are summed exactly.
    The router ids are FORCED to the reference implementation's (captured from its `router.t<layer>` trace)."""
    import os
    import fp32ref_km as M
    from engine.ckpt import Ckpt
    dev = c.h.device
    ck = getattr(fp32ref_km, "_ckpt", None) or Ckpt(os.environ["NMB_CKPT"])
    fp32ref_km._ckpt = ck
    ids = captured[f"router.t{layer}"][0].long()
    to = lambda d: {k: v.to(dev) for k, v in d.items()}  # noqa: E731
    Wl = to(M.load_km_small_fp32(ck, layer))
    experts = {int(e): to(M.load_routed_expert_fp32(ck, layer, int(e), rank=None, device=dev)) for e in ids.unique().tolist()}
    sh = to(M.load_shared_expert_fp32(ck, layer, rank=None, device=dev))
    o_parts = list(_all_gather_rank_major(_f(c.o_partial), c.world))
    out = M.block_km_fp32ref(c.h, o_parts, Wl, experts, sh, ids, c.S.verify_ids, ids.shape[0], None, c.world)
    emu = M.block_km_fp32ref(c.h, o_parts, Wl, experts, sh, ids, c.S.verify_ids, ids.shape[0], None, c.world,
                            emulate=True)
    grid = {}
    if os.environ.get("FP32REF_KM_DIAG") == "1":  # which routed-expert semantics does the starter's kernel follow?
        for swap in (False, True):
            for aq in (False, True):
                g = M.block_km_fp32ref(c.h, o_parts, Wl, experts, sh, ids, c.S.verify_ids, ids.shape[0], None,
                                      c.world, emulate=True, routed_swap=swap, routed_act_quant=aq)
                grid[f"swap={swap},act_quant={aq}"] = rel_err(ref_after["c.h"], g["h_out"])
        # decomposition: the starter's own MoE kernels on the emulated x_ffn, piece by piece vs the fp32 reference
        import engine.blocks as EB
        Wm = c.W.layers[layer]["moe"]
        xb = emu["x_ffn"].to(torch.bfloat16)
        g2, idx, ew, shared = EB._moe_routed_and_shared(c, Wm, xb, 384, 6, c.S.verify_ids, True, "diag")
        xq = M.mxfp8_quant_dequant(xb)
        sh_kernel = _all_gather_rank_major(_f(shared), c.world).sum(0)
        sh_fp32ref = M.shared_expert(xq, sh, act_quant=True)
        grid["shapes"] = dict(g2=list(g2.shape), idx=list(idx.shape), ew=list(ew.shape), ew_dtype=str(ew.dtype),
                              idx_sample=idx[0].tolist() if idx.dim() > 1 else idx[:12].tolist())
        grid["e_shared_kernel_vs_fp32ref"] = rel_err(sh_kernel, sh_fp32ref)
        w_or = M.router_weights_for_ids(M.router_logits(_f(xb), Wl["gate_w"]), ids, M.RENORM_EPS, M.ROUTED_SCALING,
                                        ids.shape[0])
        if ew.shape == w_or.shape:
            grid["e_router_w_kernel_vs_fp32ref"] = rel_err(ew, w_or)
        # runtime (frozen weights.py) shared-expert weights vs the checkpoint dequantization, this rank's I-slice
        a_, b_ = 576 * c.rank, 576 * (c.rank + 1)
        gu_rt = M.dequant_mxfp8_linear(Wm["sh_gate_up"])            # [2*576, 5120] = [gate_r; up_r]
        dn_rt = M.dequant_mxfp8_linear(Wm["sh_down"])               # [5120, 576]
        grid["e_sh_w1_runtime_vs_ckpt"] = rel_err(gu_rt[:576], sh["w1"][a_:b_])
        grid["e_sh_w3_runtime_vs_ckpt"] = rel_err(gu_rt[576:1152], sh["w3"][a_:b_])
        grid["e_sh_w2_runtime_vs_ckpt"] = rel_err(dn_rt[:, :576], sh["w2"][:, a_:b_])
        sh_rt = M.expert_ffn(xq, gu_rt[:576], gu_rt[576:1152], dn_rt[:, :576], act_quant=True)
        grid["e_shared_kernel_vs_fp32ref_runtime_weights"] = rel_err(sh_kernel, _all_gather_rank_major(sh_rt, c.world).sum(0))
        if idx.dim() == 1 and g2.dim() == 2 and ew.dim() == 2 and idx.numel() == ew.numel():
            idx = idx.view(ew.shape)
        if idx.dim() == 2 and g2.dim() == 2 and ew.shape == idx.shape:
            loc = torch.zeros(xb.shape[0], xb.shape[1], device=xb.device)
            for t in range(idx.shape[0]):
                for k in range(idx.shape[1]):
                    j = int(idx[t, k])
                    if j >= 0:
                        loc[t] += float(ew[t, k]) * _f(g2[j])
            r_kernel = _all_gather_rank_major(loc, c.world).sum(0)
            r_fp32ref = M.routed_experts(xq, ids, w_or, experts, act_quant=False)
            grid["e_routed_kernel_vs_fp32ref"] = rel_err(r_kernel, r_fp32ref)
            grid["e_routed_kernel_vs_fp32ref_actq"] = rel_err(r_kernel, M.routed_experts(xq, ids, w_or, experts,
                                                                                         act_quant=True))
    # semantics check: the reference implementation against the emulated fp32 reference (should be far below e vs ideal)
    info = dict(min_router_tie_margin=float(out["tie_margin"].min()),
                e_reference_vs_emulated={"c.h": rel_err(ref_after["c.h"], emu["h_out"]),
                                         "c.prev_pre": rel_err(ref_after["c.prev_pre"], emu["prev_pre"])},
                e_emulated_vs_ideal={"c.h": rel_err(emu["h_out"], out["h_out"])}, semantics_grid=grid)
    return {"c.h": out["h_out"], "c.prev_pre": out["prev_pre"]}, info


def fp32ref_ka(c, ref_after, eps, layer, captured):
    """KA of target layer `layer` (ops in dev/fp32ref_ka.py).  Full-weight fp32 from the checkpoint; the main
    output is this rank's wo_b partial c.o_partial.  The compressed-KV slots read by the attention (top-k of the
    indexer) are FORCED to the reference implementation's (its `attn_idx.<layer>` trace)."""
    import os
    import fp32ref_ka as A
    from engine.ckpt import Ckpt
    S = c.S
    ck = getattr(fp32ref_ka, "_ckpt", None) or Ckpt(os.environ["NMB_CKPT"])
    fp32ref_ka._ckpt = ck
    W = A.load_ka_weights_fp32(ck, layer, rank=None)
    W["ratio"] = c.W.layers[layer]["ratio"]
    ratio, src = W["ratio"], kv_source_of(layer)
    tr = captured.get(f"attn_idx.{layer}")
    kw = dict(engram_kv=c.engram_kv.get(layer) if hasattr(c, "engram_kv") and isinstance(c.engram_kv, dict) else None,
              img_mask=getattr(c, "img_mask", None), freqs_real={0: S.freqs_real[0], 1: S.freqs_real[1]},
              world=c.world)
    if ratio:
        kw.update(ext_cache=S.c1 if ratio == 1 else S.c2[src], ext_idx=tr[1].reshape(tr[1].shape[0], -1),
                  ext_len=S.c1_sp_len if ratio == 1 else S.c2_sp_len,
                  c_len=S.c1_len if ratio == 1 else S.c2_len, page_table=(S.pt1 if ratio == 1 else S.pt)[0],
                  idx_cache=S.idx.get(src) if isinstance(S.idx, dict) else None,
                  c2_state=S.c2_state.get(layer) if isinstance(S.c2_state, dict) else None)
    out = A.block_ka_fp32ref(layer, W, c.h, c.prev_pre, S.v_pos, S.swa[layer], S.v_swa_idx, S.v_swa_len, **kw)
    res = {"c.o_partial": out["o_partial"][c.rank]}
    # second reference: the starter-precision model (same quantization points as the starter)
    emu = A.block_ka_fp32ref(layer, W, c.h, c.prev_pre, S.v_pos, S.swa[layer], S.v_swa_idx, S.v_swa_len,
                            emulate=True, **kw)
    fp32ref_ka.emulated = {"c.o_partial": emu["o_partial"][c.rank]}
    h0, h1 = 16 * c.rank, 16 * (c.rank + 1)
    q_ref, o_ref = captured.get(f"attn_q.{layer}"), captured.get(f"attn_o.{layer}")
    stages = {}
    for tag, src_ in (("ideal", out), ("emulated", emu)):
        if q_ref is not None:
            stages[f"q_{tag}"] = rel_err(q_ref[0], _f(src_["q"])[:, h0:h1])
        if o_ref is not None:
            stages[f"o_attn_{tag}"] = rel_err(o_ref[0], _f(src_["o_attn"])[:, h0:h1])
    if o_ref is not None:  # the reference's own attention output through the emulated wo path
        cos, sin = A.rope_cos_sin(S.v_pos.long().to(c.h.device), W["ratio"], {0: S.freqs_real[0], 1: S.freqs_real[1]})
        o_full = _f(emu["o_attn"]).clone()
        o_full[:, h0:h1] = _f(o_ref[0])
        a_, _ = A.wo_path(o_full, cos, sin, W["wo_a"].to(c.h.device), W["wo_b"].to(c.h.device), world=c.world)
        import fp32ref_km as M
        aq = M.mxfp8_quant_dequant(M._bf16(a_))
        c0, c1_ = 2 * c.rank * 1024, 2 * (c.rank + 1) * 1024
        wo_only = aq[:, c0:c1_] @ _f(W["wo_b"].to(c.h.device))[:, c0:c1_].t()
        stages["o_partial_from_ref_o_via_emulated_wo"] = rel_err(ref_after["c.o_partial"], wo_only)
    fp32ref_ka.stages = stages
    if out.get("h") is not None:
        res["c.h"] = out["h"]
    info = {"stages": stages}
    if os.environ.get("FP32REF_KA_DIAG") == "1":  # localize: q path / attention / wo, and semantics options
        h0, h1 = 16 * c.rank, 16 * (c.rank + 1)
        q_ref, o_ref = captured.get(f"attn_q.{layer}"), captured.get(f"attn_o.{layer}")
        diag = {}
        if q_ref is not None and out.get("q") is not None:
            diag["e_q_ref_vs_fp32ref"] = rel_err(q_ref[0], _f(out["q"])[:, h0:h1])
        if o_ref is not None and out.get("o_attn") is not None:
            diag["e_o_attn_ref_vs_fp32ref"] = rel_err(o_ref[0], _f(out["o_attn"])[:, h0:h1])
        for cur in ("fp32", "stored"):
            for mf in (False, True):
                g = A.block_ka_fp32ref(layer, W, c.h, c.prev_pre, S.v_pos, S.swa[layer], S.v_swa_idx, S.v_swa_len,
                                      current_kv=cur, model_fp4=mf, **kw)
                key = f"current_kv={cur},model_fp4={mf}"
                diag[key] = dict(o_partial=rel_err(ref_after["c.o_partial"], g["o_partial"][c.rank]),
                                 o_attn=rel_err(o_ref[0], _f(g["o_attn"])[:, h0:h1]) if o_ref is not None else None)
        # wo path alone: the reference's own attention output through the fp32 reference's wo (inverse RoPE, wo_a, wo_b)
        try:
            cos, sin = A.rope_cos_sin(S.v_pos.long(), W["ratio"], {0: S.freqs_real[0], 1: S.freqs_real[1]})
            o_full = _f(out["o_attn"]).clone()
            o_full[:, h0:h1] = _f(o_ref[0])
            wo_r = A.wo_path(o_full, cos, sin, W["wo_a"], W["wo_b"], world=c.world)[1][c.rank]
            diag["e_wo_only(ref o -> fp32 reference wo) vs ref o_partial"] = rel_err(ref_after["c.o_partial"], wo_r)
        except Exception as ex:  # diagnostic only
            diag["wo_only_error"] = repr(ex)[:200]
        info["diag"] = diag
    if isinstance(out.get("index"), dict) and "tie" in out["index"]:
        info["index_tie"] = out["index"]["tie"]
    return res, info


_W_CACHE = {}


def _cached(key, fn):
    if key not in _W_CACHE:
        _W_CACHE[key] = fn()
    return _W_CACHE[key]


def fp32ref_layer(c, layer, captured):
    """Target layer `layer` = KA_layer + KM_layer in fp32 (the segment the gate compares, since KA and KM may be fused).
    Reads the layer's entry state from the live (restored) runtime; the discrete decisions (attention top-k slots,
    router ids) are FORCED to the reference implementation's, taken from `captured` (its traces during the replay).
    Returns {"c.h": h after the layer, "c.prev_pre": ffn pre-mix, and the KV-cache rows it writes (cache_rows_fp32)} in
    fp32 (this rank's view; replicated)."""
    import os
    import fp32ref_ka as A
    import fp32ref_km as M
    from engine.ckpt import Ckpt
    S, dev = c.S, c.h.device
    ck = _cached("ckpt", lambda: Ckpt(os.environ["NMB_CKPT"]))
    to = lambda d: {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in d.items()}  # noqa: E731
    W = _cached(("ka", layer), lambda: to(A.load_ka_weights_fp32(ck, layer, rank=None)))
    W["ratio"] = c.W.layers[layer]["ratio"]
    ratio, src = W["ratio"], kv_source_of(layer)
    kw = dict(engram_kv=c.engram_kv.get(layer) if isinstance(getattr(c, "engram_kv", None), dict) else None,
              img_mask=getattr(c, "img_mask", None), freqs_real={0: S.freqs_real[0], 1: S.freqs_real[1]},
              world=c.world, index_scores=False)
    if ratio:
        tr = captured[f"attn_idx.{layer}"]
        if W.get("index_source"):  # the top-k is decided inside this segment: the fp32 reference selects its own
            kw.update(index_scores=True, own_topk=True, idx_cache=S.idx[src])
        kw.update(ext_cache=S.c1 if ratio == 1 else S.c2[src], ext_idx=tr[1].reshape(tr[1].shape[0], -1),
                  ext_len=S.c1_sp_len if ratio == 1 else S.c2_sp_len,
                  c_len=S.c1_len if ratio == 1 else S.c2_len, page_table=(S.pt1 if ratio == 1 else S.pt)[0],
                  c2_state=S.c2_state.get(layer) if isinstance(S.c2_state, dict) else None)
    ka = A.block_ka_fp32ref(layer, W, c.h, c.prev_pre, S.v_pos, S.swa[layer], S.v_swa_idx, S.v_swa_len, **kw)
    h_after_ka = ka["h"] if ka.get("h") is not None else _f(c.h)
    o_parts = [ka["o_partial"][r] for r in range(c.world)]
    Wl = _cached(("km", layer), lambda: to(M.load_km_small_fp32(ck, layer)))
    sh = _cached(("sh", layer), lambda: to(M.load_shared_expert_fp32(ck, layer, rank=None, device=dev)))
    ids = captured[f"router.t{layer}"][0].long()
    experts = {int(e): to(M.load_routed_expert_fp32(ck, layer, int(e), rank=None, device=dev)) for e in ids.unique().tolist()}
    km = M.block_km_fp32ref(h_after_ka, o_parts, Wl, experts, sh, ids, S.verify_ids, ids.shape[0], None, c.world)

    def loader(i):
        for e in i.unique().tolist():
            if int(e) >= 0 and int(e) not in experts:
                experts[int(e)] = to(M.load_routed_expert_fp32(ck, layer, int(e), rank=None, device=dev))
        return experts
    run = lambda decide: M.block_km_fp32ref(h_after_ka, o_parts, Wl, experts, sh, ids, S.verify_ids,  # noqa: E731
                                            ids.shape[0], None, c.world, decide=decide, loader=loader)
    alts = target_router_alternatives(km, run)
    res = {"c.h": km["h_out"], "c.prev_pre": km["prev_pre"]}
    res.update(cache_rows_fp32(layer, ka))
    return res, dict(router_tie_rel_rows=router_tie_rel(km), alternatives=alts)


# KV-cache rows a target layer writes this round, judged in the runtime format prefill writes (BLOCKS.md: the caches
# stay in that format).  Without them the gate would see a cache error only through later rounds, and there both
# references replay from the submission's (already wrong) cache.  The fp32 target is the unencoded fp32 value; the
# starter's own encoding error sets the scale like any other tensor.
KV_SOURCES = {2: 2, 8: 2, 14: 2, 20: 1}         # kv-source layer -> compress ratio (c2 pools 2 / 8 / 14, c1 pool 20)


def cache_tensors(layer):
    """Names of the cache views of target layer `layer` (the gate's expected samples)."""
    t = ["S.swa@ka"]
    if layer in KV_SOURCES:
        t += ["S.ckv@ka", "S.idx@ka"] + (["S.c2_state@ka"] if KV_SOURCES[layer] == 2 else [])
    return t


def cache_views(layer):
    """{name: fn(c) -> tensor}: the rows written this round, decoded from the runtime format."""
    import fp32ref_ka as A
    slot = lambda cc: A.SLOT0 + cc.S.v_pos.long()  # noqa: E731
    v = {"S.swa@ka": lambda cc: A.v4_decode(cc.S.swa[layer], slot(cc), 256)}
    if layer in KV_SOURCES:
        if KV_SOURCES[layer] == 2:
            odd = lambda cc: cc.S.v_pos.long() % 2 == 1  # noqa: E731
            cs = lambda cc: (slot(cc) >> 1)[odd(cc)]  # noqa: E731
            v["S.ckv@ka"] = lambda cc: A.v4_decode(cc.S.c2[layer], cs(cc), 128)

            def st(cc):
                pos = cc.S.v_pos.long()
                rg = A.ring_size(pos.numel())
                return cc.S.c2_state[layer][A.REQ * rg + pos[pos % 2 == 0] % rg]
            v["S.c2_state@ka"] = st
        else:
            cs = slot
            v["S.ckv@ka"] = lambda cc: A.v4_decode(cc.S.c1, cs(cc), 256)
        v["S.idx@ka"] = lambda cc: A.index_k_decode(cc.S.idx[layer], cs(cc))
    return v


def cache_rows_fp32(layer, ka):
    """A row set the fp32 reference did not produce is left out: the gate then records it as an expected sample
    missing (a failed verdict with a reason), instead of an exception inside the server job."""
    out = {"S.swa@ka": ka["swa_rows"]["k"]}
    if layer in KV_SOURCES:
        for name, key, field in (("S.ckv@ka", "c_rows", "k"), ("S.idx@ka", "idx_rows", "k"),
                                 ("S.c2_state@ka", "c2_state_rows", "value")):
            if key in ka and (name != "S.c2_state@ka" or KV_SOURCES[layer] == 2):
                out[name] = ka[key][field]
    return out


def target_router_alternatives(km_base, run, tie_rel=None):
    """Target-layer analogue of draft_alternatives.  The rows of one layer's MoE are independent (each row's experts
    act on that row only; KA, before the MoE, does not depend on them), so the alternatives are matched per row:
      "fp32"  every row's experts chosen by fp32 itself (top-6 of the fp32 selection scores, bias included)
      "ties"  every near-tie row taken the other way (weakest chosen expert -> strongest unchosen), others as forced
    Returns [dict(label, per_row=True, h, prev_pre)]."""
    from fp32ref_km import router_topk
    tie_rel = TARGET_TIE_REL if tie_rel is None else tie_rel
    out = run(lambda sc, forced: router_topk(sc).to(torch.long))
    alts = [dict(label="fp32", per_row=True, margin_rel=None, h=out["h_out"], prev_pre=out["prev_pre"])]
    rel = (km_base["tie_margin"].abs() / km_base["router_scores"].abs().amax(1).clamp_min(1e-30)).tolist()
    tied = [r for r in range(len(rel)) if rel[r] <= tie_rel]
    if tied:
        def decide(sc, forced):
            ids = forced.clone().long()
            for r in tied:
                ids[r] = _swap_near_tie(sc[r], forced[r])
            return ids
        out = run(decide)
        alts.append(dict(label="ties", per_row=True, margin_rel=min(rel[r] for r in tied), h=out["h_out"],
                         prev_pre=out["prev_pre"]))
    return alts


def router_tie_rel(moe, causal=False):
    """Per row: |fp32 router tie margin at the forced (reference) expert set| / max |selection score| of that row.
    Small = the reference's own choice is a near tie, so an implementation may legitimately pick another expert.
    `moe` is one dict or a list (stages; min over them); causal=True carries a row's tie to the later rows (the draft
    rows attend to the earlier ones)."""
    import torch
    parts = moe if isinstance(moe, (list, tuple)) else [moe]
    rel = torch.stack([p["tie_margin"].abs() / p.get("router_scores", p.get("scores")).abs().amax(1).clamp_min(1e-30)
                       for p in parts]).amin(0)
    if causal:
        rel = torch.cummin(rel, 0).values
    return rel.tolist()


def _ck():
    import os
    from engine.ckpt import Ckpt
    return _cached("ckpt", lambda: Ckpt(os.environ["NMB_CKPT"]))


def fp32ref_ki(c):
    """KI: the draft SWA cache rows written this round, fp32 k per draft stage (gate view `S.dswa[s]@ki`)."""
    import fp32ref_draft as D
    S, dev = c.S, c.h.device if getattr(c, "h", None) is not None else c.S.aux.device
    W = _cached("ki", lambda: D.load_ki_fp32(_ck(), device=dev))
    out = D.block_ki_fp32ref(W, S.aux, S.ki_commit, S.ki_pos, S.ki_loc, {0: S.freqs_real[0], 1: S.freqs_real[1]})
    return {f"S.dswa[{s}]@ki": r["k"] for s, r in enumerate(out["rows"])}


def fp32ref_draft(c, captured, ref_tokens):
    """KD + KDH (fused or not): c.h_draft / c.pre_draft in fp32, and the Markov logits with the chain forced to the
    reference tokens (for the draft-token near-tie check)."""
    import fp32ref_draft as D
    S, dev = c.S, c.S.aux.device
    ck = _ck()
    sw = [_cached(("dattn", s), lambda s=s: D.load_draft_attn_fp32(ck, s, device=dev)) for s in range(3)]
    sm = [_cached(("dmoe", s), lambda s=s: D.load_draft_moe_small_fp32(ck, s, device=dev)) for s in range(3)]
    sh = [_cached(("dsh", s), lambda s=s: D.load_draft_shared_fp32(ck, s, device=dev)) for s in range(3)]
    ids = [captured[f"router.d{s}"][0].long() for s in range(3)]
    ex = [D.load_draft_experts_fp32(ck, s, ids[s], device=dev) for s in range(3)]
    draft_ids = torch.cat([S.bonus.view(1).long(), torch.full((4,), 128799, dtype=torch.long, device=dev)])
    emb = D.load_embed_rows_fp32(ck, draft_ids.cpu()).to(dev)
    kd = D.block_kd_fp32ref(sw, sm, ex, sh, ids, emb, S.d_pos, S.d_loc, list(S.dswa), S.d_swa_idx, S.d_swa_len,
                           {0: S.freqs_real[0], 1: S.freqs_real[1]})
    Wh = _cached("kdh", lambda: D.load_kdh_fp32(ck, device=dev))
    kdh = D.block_kdh_fp32ref(Wh, kd["h_draft"], kd["pre_draft"], S.bonus, ref_tokens)
    kdh["router_tie_rel_rows"] = router_tie_rel([st["moe"] for st in kd["stages"]], causal=True)
    run = lambda decide: D.block_kd_fp32ref(  # noqa: E731
        sw, sm, ex, sh, ids, emb, S.d_pos, S.d_loc, list(S.dswa), S.d_swa_idx, S.d_swa_len,
        {0: S.freqs_real[0], 1: S.freqs_real[1]}, decide=decide,
        loader=lambda s, i: D.load_draft_experts_fp32(ck, s, i, cache=ex[s], device=dev))
    kdh["alternatives"] = draft_alternatives(kd, run)
    return {"c.h_draft": kd["h_draft"], "c.pre_draft": kd["pre_draft"]}, kdh


# ------------------------------------------------------------------------- decision-following diagnostic (T1.2)
# The fp32 reference above takes every discrete decision from the starter replay.  An implementation that is as
# accurate but rounds differently may legitimately take the other side of a near tie, and its whole row then differs
# from that reference although nothing is computed wrongly.  The diagnostic enumerates the legitimate alternatives
# (each near-tie router decision taken the other way; and every decision taken by fp32 itself) and computes the fp32
# reference under each, so the gate can judge a submission against the legitimate decision set closest to it: did it
# compute correctly under a decision that is itself correct, instead of "did it decide like the starter".
# router near tie: |fp32 margin| <= 2^-5 * max selection score of the row.  Not the bf16 rounding of the scores
# themselves (2^-7 was too tight): the implementation's router reads its OWN hidden state, which differs from the fp32
# one by the starter's own error (draft rows ~0.05 relative), so its scores move by a few 2^-7.  run12 ck2 (rebuilt
# from work/v_c2, 8192 round 32): only row 0 deviates (0.32 vs the fp32 reference) and its router margin is 0.0082.
# A wrong decision rule (wrong / skipped experts) is not one minimal swap and is still caught.
DECISION_TIE_REL = 2.0 ** -5
# target layers: their router input deviates less (starter error ~0.024 vs ~0.05 in the draft), and a wider tolerance
# there absorbs the router flips a less accurate implementation causes upstream (B3, fp8 attention output: matched
# 'ties' rows lowered layer14:c.h from 2.10 to 1.35 of the starter's error at 2^-5); keep the bf16-rounding bound
TARGET_TIE_REL = 2.0 ** -7
DECISION_MAX_ALTS = 8          # at most this many single-tie alternatives (smallest margins first) per sample
DRAFT_TOPK = 3


def _swap_near_tie(scores_row, ids_row):
    """The other side of a near tie: the weakest chosen expert replaced by the strongest unchosen one."""
    chosen = ids_row.long()
    masked = scores_row.clone()
    masked[chosen] = float("-inf")
    weakest = int(torch.argmin(scores_row[chosen]))
    out = ids_row.clone()
    out[weakest] = int(torch.argmax(masked))
    return out


def draft_alternatives(kd_base, run, tie_rel=DECISION_TIE_REL, max_alts=DECISION_MAX_ALTS):
    """fp32 draft outputs under legitimate alternative decisions.  `run(decide)` recomputes the fp32 draft with
    decide(stage, scores, forced_ids) -> ids.  Alternatives:
      "fp32"     every router decision taken by fp32 itself (top-3 of the fp32 selection scores)
      "s{s}r{r}" the starter's decisions, except stage s row r taken the other way of its near tie; the rows >= r of
                 the later stages (they attend to row r) are decided by fp32 itself
    Returns [dict(label, stage, row, margin_rel, h_draft, pre_draft)]."""
    from fp32ref_km import router_topk
    ties = []
    for s, st in enumerate(kd_base["stages"]):
        m = st["moe"]
        rel = (m["tie_margin"].abs() / m["scores"].abs().amax(1).clamp_min(1e-30)).tolist()
        ties += [(rel[r], s, r) for r in range(len(rel)) if rel[r] <= tie_rel]
    ties.sort()
    alts = []
    tie_points = [(round(rel, 5), s, r) for rel, s, r in ties[:max_alts]]

    def own(scores):
        return router_topk(scores, DRAFT_TOPK).to(torch.long)
    out = run(lambda s, sc, forced: own(sc))
    alts.append(dict(label="fp32", stage=None, row=None, margin_rel=None, h_draft=out["h_draft"],
                     pre_draft=out["pre_draft"]))
    for rel, s0, r0 in ties[:max_alts]:
        def decide(s, sc, forced, s0=s0, r0=r0):
            ids = forced.clone().long()
            if s == s0:
                ids[r0] = _swap_near_tie(sc[r0], forced[r0])
            elif s > s0:
                ids[r0:] = own(sc[r0:])
            return ids
        out = run(decide)
        alts.append(dict(label=f"s{s0}r{r0}", stage=s0, row=r0, margin_rel=rel, h_draft=out["h_draft"],
                         pre_draft=out["pre_draft"]))
    alts[0]["tie_points"] = tie_points
    return alts


def draft_tokens_follow(c, h_draft, pre_draft, sub_tokens):
    """Draft tokens judged on their own: step k with the chain forced to the SUBMISSION's tokens 0..k-1, fp32 logits
    from h_draft / pre_draft (an alternative's); returns the per-step gap (fp32 max - fp32 logit of the submission's
    token) and the near-tie tolerance (block_gate.TIE_REL * max |logit|)."""
    import fp32ref_draft as D
    S, dev = c.S, c.S.aux.device
    Wh = _cached("kdh", lambda: D.load_kdh_fp32(_ck(), device=dev))
    k = D.block_kdh_fp32ref(Wh, h_draft, pre_draft, S.bonus, sub_tokens)
    lg = k["logits"]
    tok = torch.as_tensor(sub_tokens).reshape(-1).long().to(lg.device)
    gap = (lg.max(1).values - lg.gather(1, tok.view(-1, 1)).view(-1))
    return gap.tolist(), lg.abs().amax(1).tolist()


def fp32ref_ke(c):
    """KE (+ target_embed): engram kv of layers 1 and 14 in fp32, hash ids recomputed by the fp32 reference."""
    import fp32ref_draft as D
    S, dev = c.S, c.S.aux.device
    ck = _ck()
    ew = {l: _cached(("eng", l), lambda l=l: D.load_engram_fp32(ck, l, device=dev)) for l in (1, 14)}
    out = D.block_ke_fp32ref(ck, S.verify_ids, S.v_pos, S.engram_hist[256], c.eh, ew)
    return {f"c.engram_kv[{l}]": v for l, v in out["engram_kv"].items()}


FP32REFS = {"KH": fp32ref_kh, "KM": fp32ref_km, "KA": fp32ref_ka}


def discrete_argmax_check(logits_fp32, tok_impl, tol):
    """Rows where the implementation's argmax differs from the fp32 argmax are errors unless the fp32 logit of the
    implementation's token is within `tol` of the fp32 maximum (a near tie)."""
    top = logits_fp32.max(dim=-1).values
    mine = logits_fp32.gather(-1, tok_impl.long().view(-1, 1)).view(-1)
    gap = (top - mine)
    bad = (gap > tol)
    return dict(rows=int(gap.numel()), differ=int((logits_fp32.argmax(-1) != tok_impl.long().view(-1)).sum()),
                beyond_tie=int(bad.sum()), max_gap=float(gap.max()) if gap.numel() else 0.0)


def rel_err(x, ref):
    x, ref = _f(x), _f(ref)
    if x.shape != ref.shape:
        return None
    d = float(ref.norm()) or 1.0
    return float((x - ref).norm()) / d


# ------------------------------------------------------------------------- fp32 end-to-end chain (measurement only)
# T1.3 study: how far is each bf16 implementation (SGLang, the starter, a submission) from an fp32 model on the same
# teacher-forced positions?  On a chained round the fp32 residual stream is carried through all target layers and the
# LM head; every discrete decision is its own (DSA top-k from its own indexer scores, kept per ratio for the later
# layers as the runtime keeps S.c1_idx / S.c2_idx; router top-6 from its own scores).  Caches of earlier positions
# are the running implementation's (teacher forced, so their tokens are the reference's), and so are the cache rows
# OTHER layers write this round (c2 rows of 2 / 8 / 14 read by 3-19, c1 / index K of 20 read by 21-39); only the
# layer's own current rows are fp32.  Not part of any verdict.

def fp32ref_chain_layer(c, layer, h, pre, chain):
    """Target layer `layer` on the chain's own (h, pre); reads the runtime state at the layer's ENTRY (call it before
    the implementation's KA of this layer).  Returns (h_out, prev_pre) in fp32."""
    import fp32ref_ka as A
    import fp32ref_km as M
    S, dev = c.S, c.h.device
    ck = _ck()
    to = lambda d: {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in d.items()}  # noqa: E731
    W = to(A.load_ka_weights_fp32(ck, layer, rank=None))  # not cached: all layers' fp32 weights do not fit
    W["ratio"] = c.W.layers[layer]["ratio"]
    ratio, src = W["ratio"], kv_source_of(layer)
    kw = dict(engram_kv=c.engram_kv.get(layer) if isinstance(getattr(c, "engram_kv", None), dict) else None,
              img_mask=getattr(c, "img_mask", None), freqs_real={0: S.freqs_real[0], 1: S.freqs_real[1]},
              world=c.world, index_scores=False)
    if ratio:
        cur, cur_len = (S.c1_idx, S.c1_sp_len) if ratio == 1 else (S.c2_idx, S.c2_sp_len)
        if W.get("index_source"):
            kw.update(index_scores=True, own_topk=True, idx_cache=S.idx[src], ext_idx=cur, ext_len=cur_len)
        else:
            e = chain["idx"].get(ratio)
            if e is None:
                chain.setdefault("idx_fallback", []).append(layer)
                e = (cur, cur_len)
            kw.update(ext_idx=e[0], ext_len=e[1])
        kw.update(ext_cache=S.c1 if ratio == 1 else S.c2[src], c_len=S.c1_len if ratio == 1 else S.c2_len,
                  page_table=(S.pt1 if ratio == 1 else S.pt)[0],
                  c2_state=S.c2_state.get(layer) if isinstance(S.c2_state, dict) else None)
    ka = A.block_ka_fp32ref(layer, W, h, pre, S.v_pos, S.swa[layer], S.v_swa_idx, S.v_swa_len, **kw)
    if ratio and W.get("index_source"):
        chain["idx"][ratio] = (ka["index"]["own_idx"], ka["index"]["own_len"])
    h_after = ka["h"] if ka.get("h") is not None else _f(h)
    o_parts = [ka["o_partial"][r] for r in range(c.world)]
    del W, ka
    Wl = to(M.load_km_small_fp32(ck, layer))
    sh = to(M.load_shared_expert_fp32(ck, layer, rank=None, device=dev))
    experts = {}

    def loader(i):
        for e in i.unique().tolist():
            if int(e) >= 0 and int(e) not in experts:
                experts[int(e)] = to(M.load_routed_expert_fp32(ck, layer, int(e), rank=None, device=dev))
        return experts
    R = h.shape[0]
    km = M.block_km_fp32ref(h_after, o_parts, Wl, experts, sh, torch.zeros((R, M.TOPK), dtype=torch.long, device=dev),
                            S.verify_ids, R, None, c.world,
                            decide=lambda sc, forced: M.router_topk(sc).to(torch.long), loader=loader)
    rel = (km["tie_margin"].abs() / km["router_scores"].abs().amax(1).clamp_min(1e-30))
    chain.setdefault("router_tie_rel_min", []).append(float(rel.min()))
    return km["h_out"], km["prev_pre"]


def fp32ref_chain_logits(c, h, pre, eps):
    """KH on the chain's own stream: full-vocabulary fp32 logits [R, VOCAB] (rank-major gather, every rank)."""
    from engine.state import VOCAB
    y = rmsnorm(hc_combine(h.flatten(1), pre, 4), c.W.norm, eps)
    g = _all_gather_rank_major(y @ _f(c.W.head).T, c.world)
    return g.permute(1, 0, 2).reshape(h.shape[0], VOCAB)
