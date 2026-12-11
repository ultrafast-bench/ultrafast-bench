"""Own prefill (eager, not timed): SGLang v0.5.21's EXTEND path for DeepSeek-V4.1-Flash re-issued kernel by
kernel (notes/prefill.md), writing the post-prefill state straight into the static pools that the
decode round graph reads:

  target SWA KV (all 40 layers), c1 / c2 compressed KV, index-K (layers 2, 8, 14, 20), the c2 compressor-state
  ring, the draft SWA KV of every prompt position (DSpark KV injection), the engram 3-token history, the committed
  length L and the first output token.

Prompts longer than SGLang's chunked_prefill_size (16384 on >= 160 GiB GPUs) are processed in 16384-row chunks,
like the scheduler does.  Every branch that depends on the row count E follows SGLang's own thresholds."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import kern_rt as K
from .state import IDX_PAGE, PAGE, REQ, RING, SLOT0, VLOC, VOCAB, kcopy

CHUNK = 16384
SWA_WINDOW = 128
TOPK = 512
CAND_BLOCKS = 2048
KV_SOURCE = (2, 8, 14, 20)
CAND_SOURCE = 20
ENGRAM = {1: 0, 14: 1}
AUX_LAYERS = (37, 38, 39)
EPS = K.EPS


def _kv_source_of(i):
    return 2 if i < 8 else 8 if i < 14 else 14 if i < 20 else 20


def _imports():
    """Prefill-only kernel entry points (sglang.kernels / sgl_kernel / deep_gemm); loaded on first use."""
    g = {}
    from sgl_kernel.flash_mla import flash_mla_sparse_fwd
    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax8_varlen, candidate_row_lens
    from sglang.kernels.ops.attention.dsv4.candidate_table import (build_sparse_indexer_schedule,
                                                                    sort_candidate_blocks)
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import quantize_fp4_indexer_tensor, store_fp4_index_k_cache
    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import rope_tail_fake_quant_fp4
    from sglang.kernels.ops.attention.dsv4.index_logits import flat_index_logits_tiles, sparse_logits
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2, topk_transform_sparse
    from sglang.kernels.ops.embeddings.engram_hash import MODE_EXTEND
    from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32
    from sglang.kernels.ops.layernorm import mhc
    from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (_build_swa_token_ids_kernel,
                                                                          _combine_topk_swa_indices_kernel)
    g.update(locals())
    return g


class Prefill:
    def __init__(self, c):
        self.c, self.S, self.W, self.C = c, c.S, c.W, c.C
        self.k = _imports()
        S = self.S
        dev = S.dev
        width = S.max_ctx + 4 * 8 + PAGE
        # request table row of this stream (slot = SLOT0 + position), full -> SWA slot map (identity, as in the
        # reference run: SWA and full pools share slot ids)
        self.req_to_token = torch.zeros((REQ + 1, width), dtype=torch.int32, device=dev)
        self.req_to_token[REQ] = SLOT0 + torch.arange(width, dtype=torch.int32, device=dev)
        n_slots = S.swa[0].shape[0] * PAGE
        self.full_to_swa = torch.arange(n_slots, dtype=torch.int64, device=dev)
        # sparse-prefill bf16 workspace (SGLang SparsePrefillWorkspace grows on demand; preallocated here for the
        # largest case: every compressed position of max_ctx + the SWA gather of one chunk)
        self.ws = torch.empty((S.max_ctx + CHUNK + SWA_WINDOW, 1, 512), dtype=torch.bfloat16, device=dev)
        self.hc_parts = self._hc_parts()


    # ------------------------------------------------------------------ setup helpers
    def _hc_parts(self):
        """SGLang refresh_mhc_norm_weight_cache: tf32 / bf16x3 splits of hc_{attn,ffn}_fn when DeepGEMM's
        tf32_hc_prenorm_gemm exists (used for >= 128 rows)."""
        try:
            import deep_gemm
            ok = callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None))
        except ImportError:
            ok = False
        if not ok:
            return None
        mhc = self.k["mhc"]
        out = {}
        for i, Wl in enumerate(self.W.layers):
            for kind in ("attn", "ffn"):
                w = Wl[f"hc_{kind}_fn"].contiguous()
                out[(i, kind)] = (mhc.split_tf32_hc_weight(w), mhc.split_bf16_hc_weight(w))
        return out

    def _ws(self, n):
        if self.ws is None or self.ws.shape[0] < n:
            self.ws = torch.empty((n, 1, 512), dtype=torch.bfloat16, device=self.S.dev)
        return self.ws[:n]

    # ------------------------------------------------------------------ all-reduce (by size, as SGLang)
    def ar(self, x):
        return self.C.all_reduce_any(x)

    # ------------------------------------------------------------------ hc helpers (E-dependent kernels)
    def hc_stats(self, i, kind, h):
        Wl = self.W.layers[i]
        x = h.flatten(1)
        fn, sc, base = Wl[f"hc_{kind}_fn"], Wl[f"hc_{kind}_scale"], Wl[f"hc_{kind}_base"]
        E = x.shape[0]
        mhc = self.k["mhc"]
        if self.hc_parts is not None and E >= 128 and x.is_contiguous():
            tf32, bf16 = self.hc_parts[(i, kind)]
            if 4096 <= E <= 65536:
                return mhc.hc_mix_stats_sinkhorn_bf16x3(x, bf16, sc, base, K.SINKHORN, EPS, K.HC_EPS)
            return self._hc_stats_deepgemm(x, tf32, sc, base)
        return K.hc_mix_stats_sinkhorn(x, fn, sc, base, 4, K.SINKHORN, EPS, K.HC_EPS)

    def _hc_stats_deepgemm(self, x, parts, sc, base):
        """mhc.hc_mix_stats_sinkhorn_deepgemm, with deep_gemm.tf32_hc_prenorm_gemm called directly (SGLang reaches
        it through sglang.srt.layers.deep_gemm_wrapper.entrypoint, a one-line pass-through)."""
        import deep_gemm
        mhc = self.k["mhc"]
        m, kdim = x.shape
        mix, slices = 24, mhc._HC_MIX_COMPENSATED_SLICES
        high, low = parts
        dev = x.device
        pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
        post = torch.empty_like(pre)
        comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        mix_hi = torch.empty((slices, m, mix), dtype=torch.float32, device=dev)
        mix_lo = torch.empty_like(mix_hi)
        sq = torch.empty((slices, m), dtype=torch.float32, device=dev)
        deep_gemm.tf32_hc_prenorm_gemm(x, high, mix_hi, sq, num_splits=slices)
        deep_gemm.tf32_hc_prenorm_gemm(x, low, mix_lo, sq, num_splits=slices)
        mhc._hc_mix_reduce_sinkhorn_kernel[(m,)](mix_hi, sq, sc, base, pre, post, comb, m, 1.0 / kdim, EPS, MIX=mix,
                                                 HC=4, NUM_SLICES=slices, ITERS=K.SINKHORN, EPS=K.HC_EPS,
                                                 part_mix_residual_ptr=mix_lo, num_warps=1)
        return pre, post, comb

    def hc_combine_norm(self, h, pre, w):
        """_hc_combine without a handed-over input."""
        E = h.shape[0]
        if pre is None:
            return K.rmsnorm(h[:, 0, :].contiguous(), w)
        if E <= 96 or 4096 <= E <= 65536:
            return K.hc_combine_norm(h.flatten(1), pre, w, EPS)
        return K.rmsnorm(K.hc_combine(h.flatten(1), pre, 4, torch.bfloat16), w)

    def hc_post(self, x, residual, post, comb, pre=None, norm_w=None):
        """_hc_post_with_combine for extend.  Returns (h, normalized-or-None)."""
        E = x.shape[0]
        if 4096 <= E <= 65536:
            if norm_w is not None:
                from sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill import mhc_post_combine_norm_prefill
                return mhc_post_combine_norm_prefill(x, residual, post, comb, pre, norm_w, EPS)
            return self.k["mhc"].mhc_post(x, residual, post, comb), None
        if E <= 384:
            return K.mhc_post_split_h(x, residual, post, comb), None
        return self.k["mhc"].mhc_post(x, residual, post, comb), None

    # ------------------------------------------------------------------ dense linears
    def mxfp8(self, x, lin):
        # target-model MXFP8 linears: SGLang pins the tactic below 4096 rows and uses its autotuned one from 4096
        # (autotune_prefill_kernels: mxfp8_prefill_autotune_min_tokens = 4096)
        return K.mxfp8_linear(x, lin, pin=x.shape[0] < 4096)

    # ------------------------------------------------------------------ main entry
    def run(self, ids):
        """Prefill the prompt `ids` (list of ints); returns the first output token (greedy)."""
        S = self.S
        N = len(ids)
        from .state import R_V
        assert N + R_V <= S.max_ctx, f"prompt of {N} tokens + one verify block exceeds max_ctx {S.max_ctx}"
        self._reset_pools()
        ids_t = torch.tensor(ids, dtype=torch.int64, device=S.dev)
        first = None
        for P in range(0, N, CHUNK):
            E = min(CHUNK, N - P)
            first = self._chunk(ids_t, P, E)
        kcopy(S.L, torch.full((1,), N, dtype=torch.int64, device=S.dev))
        torch.cuda.synchronize()
        return int(first)

    def _reset_pools(self):
        S = self.S
        for t in S.swa + S.dswa + [S.c1] + list(S.c2.values()) + list(S.idx.values()):
            t.zero_()
        for t in S.c2_state.values():  # KVAndScore.clear(): kv = 0, score = -inf
            t[:, :512].zero_()
            t[:, 512:].fill_(float("-inf"))
        S.engram_hist.zero_()

    # ------------------------------------------------------------------ one extend forward (chunk)
    def _chunk(self, ids_t, P, E):
        S, W, k = self.S, self.W, self.k
        dev = S.dev
        # E <= 8: SGLang would take its fused decode-style path (all_reduce_mhc_norm / moe_finalize_*); the own
        # prefill runs the generic unfused path for these few rows (same math, tolerance-level difference).
        pos = torch.arange(P, P + E, dtype=torch.int64, device=dev)
        loc = pos + SLOT0  # out_cache_loc (full slot == SWA slot)
        x_ids = ids_t[P:P + E]
        L_end = P + E
        m = self._metadata(P, E, pos, loc)
        # embedding + engram hash (+ history commit)
        e = K.vocab_parallel_embedding(x_ids, W.embed, self.c.v0, self.c.v0 + VLOC, 0, 0, 0)
        e = self.ar(e)
        h = e.unsqueeze(1).repeat(1, 4, 1)
        hash_ids = self._engram_hash(ids_t, x_ids, pos, P, E)
        img_mask = (x_ids == K.IMAGE_TOKEN)[:, None, None]
        prev_pre, handed = None, None
        aux = []
        self.published = None
        for i in range(len(W.layers)):
            Wl = W.layers[i]
            if i in ENGRAM:
                h_new = self._engram(i, h, hash_ids[:, ENGRAM[i]])
                h = torch.where(img_mask, h, h_new)
                handed = None
            if i in AUX_LAYERS:
                aux.append(h.mean(dim=1))
            h, prev_pre, handed = self._layer(i, h, prev_pre, handed, pos, loc, m, x_ids)
        # final norm on all rows, logits of the last row, greedy first token
        y = K.hc_combine(h.flatten(1).float(), prev_pre, 4, torch.bfloat16)
        y = K.rmsnorm(y, W.norm)
        last = y[E - 1:E]
        logits = torch.matmul(last.to(W.head.dtype), W.head.T)
        g = self.C.gather_stacked(logits.contiguous())
        full = g.view(self.c.world, 1, VLOC).permute(1, 0, 2).reshape(1, VOCAB).float()
        first = torch.argmax(full, -1)
        self.last_logits = full
        # DSpark draft KV injection for every prompt row (write_target_hidden_kv)
        self._draft_inject(torch.cat(aux, dim=-1), pos, loc)
        if P + E == ids_t.shape[0]:
            kcopy(S.bonus, first)
        return first.item()

    # ------------------------------------------------------------------ metadata (init_forward_metadata_prefill)
    def _metadata(self, P, E, pos, loc):
        S, k = self.S, self.k
        dev = S.dev
        seq_len = P + E
        lens = (pos + 1).to(torch.int32)  # seq_lens_casual
        n_pages = (seq_len + PAGE - 1) // PAGE
        req = torch.full((1,), REQ, dtype=torch.int32, device=dev)
        page_row = (self.req_to_token[REQ, torch.arange(n_pages, device=dev) * PAGE] // PAGE).to(torch.int32)
        page_table = page_row.unsqueeze(0).expand(E, n_pages).contiguous()
        m = dict(lens=lens, page_table=page_table, page_row=page_row, seq_len=seq_len, E=E, P=P)
        m["c1_out"] = loc.to(torch.int64)
        m["c2_out"] = torch.where(lens % 2 == 0, loc.to(torch.int64) // 2, -1)
        m["sel"] = {r: dict(page=torch.full((E, TOPK), -1, dtype=torch.int32, device=dev),
                            raw=torch.full((E, TOPK), -1, dtype=torch.int32, device=dev)) for r in (1, 2)}
        m["cache"] = _ChunkCache(k, seq_len, E, lens - 1, self.req_to_token, self.full_to_swa)
        return m

    # ------------------------------------------------------------------ engram
    def _engram_hash(self, ids_t, x_ids, pos, P, E):
        S, eh = self.S, self.c.eh
        prev = ids_t[max(0, P - 3):P].to(torch.int32)
        hist = torch.zeros((1, 3), dtype=torch.int32, device=S.dev)
        if prev.numel():
            hist[0, 3 - prev.numel():] = prev
        row = torch.zeros(E, dtype=torch.int64, device=S.dev)
        starts = torch.zeros(1, dtype=torch.int64, device=S.dev)
        hash_ids, tokens = K.engram_hash_ids(x_ids, pos, mode=self.k["MODE_EXTEND"], history=hist,
                                             token_map=eh["token_map"], multipliers=eh["multipliers"],
                                             primes=eh["primes"], offsets=eh["offsets"], pad_id=eh["pad_id"],
                                             num_real=E, req_slots=None, block=1, row=row, starts=starts,
                                             image_token_id=K.IMAGE_TOKEN, mm_pad_shift=eh["mm_pad_shift"])
        S.engram_hist[REQ] = tokens[E - 1, :3].flip(-1).to(S.engram_hist.dtype)
        return hash_ids

    def _engram(self, i, h, ids):
        E_ = h.shape[0]
        Eg = self.W.layers[i]["engram"]
        out = torch.empty(E_, 24, 256, dtype=torch.bfloat16, device=h.device)
        K.engram_gather(Eg["table"].data_ptr(), Eg["table_scale"].data_ptr(), ids.reshape(-1), out.view(-1, 256),
                        256, 32, row_lo=Eg["row_lo"], row_hi=Eg["row_hi"])
        emb = self.ar(out)
        kv = self.mxfp8(emb.flatten(-2), Eg["wkv"])
        return K.fused_engram_gate(h, kv, Eg["q_weight"], Eg["k_weight"], EPS, 1e-6)

    # ------------------------------------------------------------------ one decoder layer (forward_hc_pre_from_prev)
    def _layer(self, i, h, prev_pre, handed, pos, loc, m, x_ids):
        W = self.W
        Wl = W.layers[i]
        E = h.shape[0]
        nxt = i + 1
        big = 4096 <= E <= 65536
        hand_next = big and nxt < len(W.layers) and nxt not in ENGRAM
        residual = h
        # attention input
        x = handed if handed is not None else self.hc_combine_norm(h, prev_pre, Wl["attn_norm"])
        o = self._attention(i, x, pos, loc, m)
        a_pre, a_post, a_comb = self.hc_stats(i, "attn", h)  # SGLang: after the sublayer, before the all-reduce
        o = self.ar(o)
        h_mid, x_ffn = self.hc_post(o, residual, a_post, a_comb, a_pre, Wl["ffn_norm"])
        # ffn
        residual = h_mid
        if x_ffn is None:
            x_ffn = self.hc_combine_norm(h_mid, a_pre, Wl["ffn_norm"])
        y = self._moe(i, x_ffn, x_ids)
        f_pre, f_post, f_comb = self.hc_stats(i, "ffn", h_mid)
        y = self.ar(y)
        if hand_next:
            h_out, normalized = self.hc_post(y, residual, f_post, f_comb, f_pre, W.layers[nxt]["attn_norm"])
        else:
            h_out, normalized = self.hc_post(y, residual, f_post, f_comb)
        return h_out, f_pre, normalized

    # ------------------------------------------------------------------ attention (MQALayer.forward, extend)
    def _attention(self, i, x, pos, loc, m):
        S, W, k = self.S, self.W, self.k
        Wl = W.layers[i]
        A = Wl["attn"]
        ratio = Wl["ratio"]
        E = x.shape[0]
        fr = S.freqs[1 if ratio else 0]
        frr = S.freqs_real[1 if ratio else 0]
        q_pad = torch.zeros((E, 64, 512), dtype=torch.bfloat16, device=S.dev)
        q_out = q_pad[:, :16]
        qkv_a = self.mxfp8(x, A["wqkv_a"])
        q_lora = K.rmsnorm(qkv_a[:, :1280], A["q_norm"])  # sgl RMSNorm on the strided slice
        q = self.mxfp8(q_lora, A["wq_b"]).view(E, 16, 512)
        if 4096 <= E <= 65536:
            K.q_rope_store(q, q_out, fr, pos)
        else:
            K.fused_rope_inplace(q[..., -64:], None, fr, positions=pos)
            q_out.copy_(q)
        K.fused_k_norm_rope_flashmla(qkv_a[:, 1280:], A["kv_norm"], EPS, fr, pos, loc.to(torch.int32), S.swa[i],
                                     256, K.V4)
        if ratio in (1, 2) and ("c_norm" in A or "i_wq_b" in A):
            if "c_norm" in A:
                self._compress(i, x, pos, m)
            if "i_wq_b" in A:
                self._index_topk(i, x, q_lora, pos, m)
        o = self._sparse_attn(i, q_pad, m)[:, :16]
        # wo_a / wo_b
        if E <= 32:
            out = K.fused_rope_wo_a_bf16(o.reshape(E, 2, 4096) if not o.is_contiguous() else o.view(E, 2, 4096),
                                         A["wo_a"].view(2, 1024, 4096), frr, pos, out_mxfp8=True)
            return K.mxfp8_linear(None, A["wo_b"], (out[0], out[1]))
        K.fused_rope_inplace(o[..., -64:], None, fr, positions=pos, inverse=True)
        o = o.view(E, 2, -1)
        wo_a = A["wo_a"].view(2, 1024, 4096)
        if 4096 <= E <= 65536:
            res = torch.empty((E, 2, 1024), dtype=o.dtype, device=o.device)
            torch.bmm(o.transpose(0, 1), wo_a.transpose(1, 2), out=res.transpose(0, 1))
            o = res
        else:
            o = torch.einsum("tgd,grd->tgr", o, wo_a)
        return self.mxfp8(o.flatten(1), A["wo_b"])

    # ------------------------------------------------------------------ compressor (_low_ratio_compress_torch)
    def _compress(self, i, x, pos, m):
        S, Wl, k = self.S, self.W.layers[i], self.k
        A = Wl["attn"]
        ratio = Wl["ratio"]
        E = x.shape[0]
        if ratio == 1:
            kv = F.linear(x, A["c_wkv"])
            self._write_group(i, kv, m["c1_out"], pos)
            return
        fused = K.linear_bf16_fp32(x, A["c_wkv_gate"])
        kv, score = fused[..., :512], fused[..., 512:]
        st = S.c2_state[i]
        req = torch.full((E,), REQ, dtype=torch.int64, device=S.dev)
        pad = loc0 = (m["c1_out"] == 0)
        read_pos = (pos - 1).masked_fill(pad, -1)
        rloc = (req * RING + read_pos % RING).masked_fill_(read_pos < 0, -1)
        carried = st[rloc]
        in_batch = torch.zeros_like(pad)
        in_batch[1:] = (req[1:] == req[:-1]) & (pos[1:] == pos[:-1] + 1) & ~pad[1:] & ~pad[:-1]
        p_kv = torch.where(in_batch[:, None], torch.roll(kv, 1, 0), carried[:, :512])
        p_sc = torch.where(in_batch[:, None], torch.roll(score, 1, 0), carried[:, 512:])
        keep = ~pad
        if E > RING:
            keep[:-RING] &= (req[:-RING] != req[RING:]) | pad[RING:]
        write_pos = pos.masked_fill(~keep, -1)
        wloc = (req * RING + write_pos % RING).masked_fill_(write_pos < 0, -1)
        st[wloc] = torch.cat([kv, score], dim=-1)
        st[-1, :512].zero_()
        st[-1, 512:].fill_(float("-inf"))
        kv2, sc2 = torch.stack([p_kv, kv], dim=1), torch.stack([p_sc, score], dim=1)
        pooled = (kv2 * sc2.softmax(dim=1)).sum(dim=1)
        group_pos = torch.where(pos % 2 == 1, pos - 1, pos)
        out_loc = m["c2_out"]
        slots = torch.where(out_loc >= 0, out_loc, torch.zeros_like(out_loc))
        self._write_group(i, pooled, slots, group_pos)

    def _write_group(self, i, pooled, slots, group_pos):
        S, Wl, k = self.S, self.W.layers[i], self.k
        A = Wl["attn"]
        ratio = Wl["ratio"]
        latent = k["rmsnorm_fp32"](pooled.to(torch.bfloat16), A["c_norm"], EPS)
        freqs = S.freqs[1][group_pos]
        if "i_wk" in A:  # index-K owner
            from sglang.kernels.ops.gemm.small_gemm_bf16 import can_use_n128k512_gemm
            if can_use_n128k512_gemm(128, latent.shape[-1], latent.shape[0]):
                kk = K.n128k512_gemm_bf16(latent, A["i_wk"])
            else:
                kk = F.linear(latent, A["i_wk"])
            kk = k["rmsnorm_fp32"](kk, A["i_k_norm"], EPS)
            kk = k["rope_tail_fake_quant_fp4"](kk, freqs, 64)
            k["store_fp4_index_k_cache"](kk, S.idx[i], slots, page_size=IDX_PAGE, rne=True)
        lat = k["rope_tail_fake_quant_fp4"](latent, freqs, 64, compressed_kv=True)
        cache = S.c1 if ratio == 1 else S.c2[i]
        k["fused_store_cache"](lat, cache, slots, page_size=256 if ratio == 1 else 128, type="flashmla",
                               layout=K.V4)

    # ------------------------------------------------------------------ indexer (_low_ratio_index_topk, prefill)
    def _index_data(self, i, x, q_lora, pos, m):
        S, A, k = self.S, self.W.layers[i]["attn"], self.k
        ratio = self.W.layers[i]["ratio"]
        lc = m["seq_len"] // ratio
        if lc == 0:
            return None
        j = torch.arange(lc, device=S.dev)
        k_slots = self.req_to_token[REQ, j * ratio].to(torch.int64) // ratio
        q = self.mxfp8(q_lora, A["i_wq_b"]).view(-1, 32, 128)
        q = k["rope_tail_fake_quant_fp4"](q, S.freqs[1][pos], 64)
        rows = q.shape[0]
        q_fp4, q_sf = k["quantize_fp4_indexer_tensor"](q.flatten(0, 1), rne=True)
        q_fp4, q_sf = q_fp4.view(rows, 32, 64), q_sf.view(rows, 32)
        from sglang.kernels.ops.gemm.small_gemm_bf16 import MAX_M, can_use_n32k5120_gemm
        if can_use_n32k5120_gemm(32, 5120, 1) and 0 < rows <= MAX_M:
            w_raw = K.n32k5120_gemm_bf16(x, A["i_weights_proj"])
        else:
            w_raw = F.linear(x, A["i_weights_proj"])
        weights = (w_raw * (128 ** -0.5 * 32 ** -0.5)).float()
        compress_lens = ((pos + 1) // ratio).to(torch.int32)
        starts = torch.zeros(rows, dtype=torch.int32, device=S.dev)
        return dict(k_slots=k_slots, lc=lc, q_fp4=q_fp4, q_sf=q_sf, weights=weights, compress_lens=compress_lens,
                    starts=starts, rows=rows)

    def _index_kv(self, src, k_slots):
        """pool.get_index_k_fp4: packed fp4 rows (payload int8 [n, 64], scales int32 [n])."""
        buf = self.S.idx[src]
        p = IDX_PAGE
        page, off = (k_slots // p).unsqueeze(-1), k_slots % p
        payload_cols = (off * 64).unsqueeze(-1) + torch.arange(64, device=buf.device)
        scale_cols = (p * 64 + off * 4).unsqueeze(-1) + torch.arange(4, device=buf.device)
        payload = buf[page, payload_cols].view(torch.int8)
        scales = buf[page, scale_cols].contiguous().view(torch.int32).squeeze(-1)
        return payload, scales

    def _tiles(self, d, kv, width_align):
        yield from self.k["flat_index_logits_tiles"](q=(d["q_fp4"], d["q_sf"]), kv=kv, weights=d["weights"],
                                                     starts=d["starts"], lengths=d["compress_lens"],
                                                     context_lengths=[d["lc"]], budget_bytes=2 << 30,
                                                     width_align=width_align)

    def _write_selection(self, d, selected, sel):
        E, topk = selected.shape
        unselected = torch.iinfo(torch.int32).max
        selected = selected.masked_fill(selected < 0, unselected).sort(dim=-1).values
        chosen = selected != unselected
        sel["page"][:E, :topk] = torch.where(chosen, d["k_slots"][selected.clamp_max(d["k_slots"].shape[0] - 1)],
                                             -1).to(torch.int32)
        sel["raw"][:E, :topk] = torch.where(chosen, selected - d["starts"][:, None], -1)

    def _index_topk(self, i, x, q_lora, pos, m):
        S, k = self.S, self.k
        ratio = self.W.layers[i]["ratio"]
        sel = m["sel"][ratio]
        sel["page"].fill_(-1)
        sel["raw"].fill_(-1)
        d = self._index_data(i, x, q_lora, pos, m)
        if d is None:
            return
        src = _kv_source_of(i)
        selected = torch.full((d["rows"], TOPK), -1, dtype=torch.int32, device=S.dev)
        if i == CAND_SOURCE:
            self.published = self._publish(d, self._index_kv(src, d["k_slots"]), m, selected)
        elif ratio == 1 and i > CAND_SOURCE:
            self._consume(d, src, selected)
        else:
            for tile, logits in self._tiles(d, self._index_kv(src, d["k_slots"]), 4):
                k["topk_transform_ragged_v2"](logits, d["compress_lens"][tile], out_offsets=d["starts"][tile],
                                              out_indices=selected[tile])
                del logits
        self._write_selection(d, selected, sel)

    def _publish(self, d, kv, m, selected):
        k, S = self.k, self.S
        rows = d["rows"]
        nblocks, valid_lens = k["candidate_row_lens"](d["compress_lens"], CAND_BLOCKS)
        blocks = torch.empty(rows, CAND_BLOCKS, dtype=torch.int32, device=S.dev)
        zero = torch.zeros(rows, dtype=torch.int32, device=S.dev)
        for tile, logits in self._tiles(d, kv, 8):
            lens = d["compress_lens"][tile]
            k["topk_transform_ragged_v2"](logits, lens, out_offsets=d["starts"][tile], out_indices=selected[tile])
            wb = (logits.shape[1] + 7) // 8
            keys = logits.new_empty(logits.shape[0], (wb + 3) // 4 * 4)
            k["amax8_varlen"](logits, lens, out=keys)
            k["topk_transform_ragged_v2"](keys, nblocks[tile], out_offsets=zero[:logits.shape[0]],
                                          out_indices=blocks[tile])
        # index page table at 128-slot pages (expand_index_page_table, c1: 2 blocks per 256-slot page)
        pt = m["page_table"][:rows].to(torch.int64) * 2
        pt = (pt.unsqueeze(-1) + torch.arange(2, device=S.dev)).reshape(rows, -1).to(torch.int32).contiguous()
        request_ids = torch.zeros(rows, dtype=torch.int32, device=S.dev)
        k["sort_candidate_blocks"](blocks, d["compress_lens"], pt, IDX_PAGE)
        schedule = k["build_sparse_indexer_schedule"](blocks, d["compress_lens"], pt, IDX_PAGE, d["q_fp4"].dtype,
                                                      request_ids)
        return dict(blocks=blocks, schedule=schedule, valid_lens=valid_lens)

    def _consume(self, d, src, selected):
        k = self.k
        t = self.published
        rows = d["rows"]
        kc = self.S.idx[src]
        logits = k["sparse_logits"](d["q_fp4"].view(rows, 1, 32, 64), d["q_sf"].view(rows, 1, 32),
                                    kc.view(kc.shape[0], IDX_PAGE, 1, 68), d["weights"].to(torch.bfloat16),
                                    t["schedule"], t["blocks"].shape[1])
        k["topk_transform_sparse"](logits, t["valid_lens"], t["blocks"], selected)
        selected.add_(torch.where(selected >= 0, d["starts"][:, None], 0))

    # ------------------------------------------------------------------ sparse attention (flash_mla_sparse_fwd)
    def _sparse_attn(self, i, q_pad, m):
        S, Wl, k = self.S, self.W.layers[i], self.k
        ratio = Wl["ratio"]
        cache = m["cache"]
        if ratio == 0:
            ws = self._ws(cache.swa_token_ids.shape[0])
            idx, lens = cache.c0_combined_indices, cache.c0_combined_lens
            swa_slice = ws
        else:
            cps = 256 if ratio == 1 else 128
            src = _kv_source_of(i)
            cbuf = S.c1 if ratio == 1 else S.c2[src]
            flat_ids, idx, lens = cache.layer_inputs(ratio, m["sel"][ratio]["raw"], m["page_table"], cps)
            n_c = flat_ids.shape[0]
            ws = self._ws(n_c + cache.swa_token_ids.shape[0])
            k["dequantize_k_cache_paged"](cbuf, flat_ids, page_size=cps, out=ws[:n_c], layout=K.V4)
            swa_slice = ws[n_c:]
        k["dequantize_k_cache_paged"](S.swa[i], cache.swa_token_ids, page_size=PAGE, out=swa_slice, layout=K.V4)
        o, _, _ = k["flash_mla_sparse_fwd"](q=q_pad, kv=ws, indices=idx.unsqueeze(1), sm_scale=512 ** -0.5,
                                            d_v=512, attn_sink=Wl["attn"]["attn_sink"], topk_length=lens)
        return o

    # ------------------------------------------------------------------ MoE (DeepseekV2MoE.forward_normal)
    def _moe(self, i, x, x_ids):
        Wm = self.W.layers[i]["moe"]
        E = x.shape[0]
        if E <= 16:
            logits = K.tiny_gemm_bf16(x, Wm["gate_w"], out_dtype=torch.float32, max_m=16)
        else:
            logits = K.linear_bf16_fp32(x, Wm["gate_w"])
        packed = torch.empty((E, 6), dtype=torch.int32, device=x.device)
        w, ids = K.moe_fused_gate(logits, Wm["gate_bias"], topk=6, scoring_func="sqrtsoftplus",
                                  num_fused_shared_experts=0, bias_alt=Wm["gate_bias_vl"], input_ids=x_ids,
                                  bias_alt_token_id=K.IMAGE_TOKEN, renormalize=True, renormalize_epsilon=1e-20,
                                  routed_scaling_factor=1.5, apply_routed_scaling_factor_on_output=True,
                                  num_token_non_padded=None, packed_out=packed, sqrtsoftplus_log1p=True)
        xq, xs = K.routed_quant(x)
        from sglang.kernels.jit.utils import is_arch_support_pdl
        out = torch.empty(E, 5120, dtype=torch.bfloat16, device=x.device)
        routed = K.trtllm_fp4_block_scale_routed_moe(
            topk_ids=(ids, w), routing_bias=None, hidden_states=xq, hidden_states_scale=xs,
            gemm1_weights=Wm["w13"], gemm1_weights_scale=Wm["w13_s"], gemm1_bias=None, gemm1_alpha=None,
            gemm1_beta=None, gemm1_clamp_limit=Wm["clamp"], gemm2_weights=Wm["w2"], gemm2_weights_scale=Wm["w2_s"],
            gemm2_bias=None, output1_scale_scalar=Wm["ones"], output1_scale_gate_scalar=Wm["ones"],
            output2_scale_scalar=Wm["ones"], num_experts=384, top_k=6, n_group=1, topk_group=1,
            intermediate_size=640, local_expert_offset=0, local_num_experts=384, routed_scaling_factor=1.0,
            routing_method_type=self.c.topk_routing_method, do_finalize=True,
            tune_max_num_tokens=1 << (E - 1).bit_length(), output=out,
            enable_pdl=is_arch_support_pdl() and E <= 8192)[0]
        gu = self.mxfp8(x, Wm["sh_gate_up"])
        s_ = torch.empty(E, 576, dtype=torch.bfloat16, device=x.device)
        K.silu_and_mul_clamp(gu, s_, K.SWIGLU)
        shared = self.mxfp8(s_, Wm["sh_down"])
        return shared.add_(routed, alpha=1.0)

    # ------------------------------------------------------------------ DSpark KV injection
    def _draft_inject(self, aux, pos, loc):
        S, M = self.S, self.W.mtp
        mp = K.mxfp8_linear(aux, M[0]["main_proj"])
        main_x = K.rmsnorm(mp, M[0]["main_norm"])
        kv_all = K.mxfp8_linear(main_x, self.W.commit_wkv)
        swa_loc = loc.to(torch.int32)
        for s in range(3):
            K.fused_k_norm_rope_flashmla(kv_all[:, s * 512:(s + 1) * 512], M[s]["attn"]["kv_norm"], EPS, S.freqs[0],
                                         pos, swa_loc, S.dswa[s], 256, K.V4)


class _ChunkCache:
    """sparse_prefill_utils.SparsePrefillChunkCache for one request (bs = 1), transcribed: the SWA gather of the
    chunk (positions [seq_len - min(seq_len, E + 127), seq_len)), the c0 combined indices, and per compressed
    ratio the gather of every compressed position plus the per-layer combine with the indexer's raw top-k."""

    def __init__(self, k, seq_len, E, query_pos, req_to_token, full_to_swa):
        dev = query_pos.device
        self.k, self.E, self.seq_len = k, E, seq_len
        i32 = lambda v: torch.full((1,), v, dtype=torch.int32, device=dev)
        self.seq_lens = i32(seq_len)
        self.query_start_loc = torch.tensor([0, E], dtype=torch.int32, device=dev)
        self.query_pos = query_pos.to(torch.int32)
        gather = min(seq_len, E + SWA_WINDOW - 1)
        self.swa_gather_lens = i32(gather)
        swa_first_pos = i32(seq_len - gather)
        self.swa_offsets = torch.tensor([0, gather], dtype=torch.int32, device=dev)
        self.swa_token_ids = torch.empty(gather, dtype=torch.int32, device=dev)
        k["_build_swa_token_ids_kernel"][(1, 128)](self.swa_token_ids, swa_first_pos, self.swa_gather_lens,
                                                   self.swa_offsets, i32(REQ), req_to_token, req_to_token.stride(0),
                                                   full_to_swa)
        zero_topk = torch.zeros((E, 1), dtype=torch.int32, device=dev)
        self.c0_combined_indices, self.c0_combined_lens = self._combine(zero_topk, i32(0), self.swa_offsets[:-1],
                                                                        1, 0, None, None)
        self.compressed = {}

    def _combine(self, topk_indices, compressed_base, swa_base, ratio, topk, out_idx, out_lens):
        import triton
        E, dev = self.E, topk_indices.device
        width = (topk + SWA_WINDOW + 127) // 128 * 128
        if out_idx is None:
            out_idx = torch.full((E, width), -1, dtype=torch.int32, device=dev)
            out_lens = torch.zeros(E, dtype=torch.int32, device=dev)
        self.k["_combine_topk_swa_indices_kernel"][(1, 128)](
            out_idx, out_idx.stride(0), out_lens, topk_indices, topk_indices.stride(0), self.query_start_loc,
            self.query_pos, self.seq_lens, self.swa_gather_lens, compressed_base, swa_base, top_k=topk,
            COMPRESS_RATIO=ratio, WINDOW_SIZE=SWA_WINDOW, PADDED_TOP_K=triton.next_power_of_2(topk_indices.shape[-1]))
        return out_idx, out_lens

    def layer_inputs(self, ratio, raw, page_table, cps):
        g = self.compressed.get(ratio)
        dev = raw.device
        if g is None:
            c_max = max(self.seq_len // ratio, 1)
            nb = (c_max + cps - 1) // cps
            ptr = page_table.narrow(1, 0, nb).index_select(0, torch.zeros(1, dtype=torch.int64, device=dev))
            ka = torch.arange(c_max, dtype=torch.int32, device=dev)
            ids = (ptr.index_select(1, (ka // cps).long()) * cps + (ka % cps)).to(torch.int32)
            g = dict(flat=ids.reshape(-1).clamp_min(0),
                     cbase=torch.zeros(1, dtype=torch.int32, device=dev),
                     sbase=(c_max + self.swa_offsets[:-1]).to(torch.int32), idx=None, lens=None)
            self.compressed[ratio] = g
        topk = raw.shape[-1]
        if g["idx"] is None:
            g["idx"] = torch.full((self.E, (topk + SWA_WINDOW + 127) // 128 * 128), -1, dtype=torch.int32, device=dev)
            g["lens"] = torch.zeros(self.E, dtype=torch.int32, device=dev)
        idx, lens = self._combine(raw[:self.E], g["cbase"], g["sbase"], ratio, topk, g["idx"], g["lens"])
        return g["flat"], idx, lens
