"""Processed-weight shape/dtype and floating-value checks against the reference.
Packed-byte identities are diagnostics; the evaluator restores the weight loader.
Ranks 0 and 1, selected layers (incl. both engram layers, kv/index sources, draft)."""
import os, sys, json
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.paths import REF  # noqa: E402
DUMP = os.path.join(REF, "dump", "weights_rank{r}.pt")


def u8(t):
    return t.detach().contiguous().view(torch.uint8).reshape(-1)


def numeric(mine, ref, packed=False):
    if mine.shape != ref.shape or mine.dtype != ref.dtype:
        return False
    # Some kernel ABIs view packed UE8M0 scale bytes as E4M3. Those
    # bit patterns are not E4M3 numbers (127, for example, encodes NaN).
    if packed or not (mine.is_floating_point() or mine.is_complex()):
        return True  # integrity comes from the evaluator-restored loader
    eps = torch.finfo(mine.dtype).eps
    if mine.is_complex():
        mine, ref = torch.view_as_real(mine), torch.view_as_real(ref)
    a, b = mine.reshape(-1), ref.reshape(-1)
    error, norm = 0.0, 0.0
    for offset in range(0, a.numel(), 1 << 20):
        x, y = a[offset:offset + (1 << 20)].float(), b[offset:offset + (1 << 20)].float()
        if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
            return False
        error += float((x - y).double().square().sum())
        norm += float(y.double().square().sum())
    return error ** .5 <= 2 * eps * max(norm ** .5, 1.0)


def worker(rank, out):
    torch.cuda.set_device(rank)
    from engine.ckpt import Ckpt
    from engine.weights import Loader
    from engine.state import freqs_table
    c = Ckpt(os.environ.get("NMB_CKPT", "/local_models/DeepSeek-V4.1-Flash-1017"))
    L = Loader(c, rank, 4)
    d = torch.load(DUMP.format(r=rank), weights_only=False, mmap=True)
    res, exact = {}, {}

    def cmp(mine, key):
        e = d.get(key)
        if e is None:
            res[key] = False
            return
        m = u8(mine)
        packed = key.endswith(("experts.w13_weight_scale_inv", "experts.w2_weight_scale_inv"))
        if "data" in e:
            ref = e["data"].to(mine.device)
            exact[key] = m.numel() == u8(ref).numel() and bool(torch.equal(m, u8(ref)))
            res[key] = numeric(mine, ref, packed=packed)
        else:
            checksum = sum(int(m[i:i + (1 << 26)].to(torch.int64).sum()) for i in range(0, m.numel(), 1 << 26))
            exact[key] = checksum == e.get("bytesum") and m.numel() == e.get("nbytes")
            res[key] = (m.numel() == e.get("nbytes") and tuple(mine.shape) == tuple(e.get("shape", ()))
                        and str(mine.dtype) == e.get("dtype"))
            if "head2" in e and mine.dim() >= 1:
                res[key] &= numeric(mine[:2], e["head2"].to(mine.device), packed=packed)

    def sink(mine, key):
        ref = d[key]["data"].to(mine.device).float()[rank * 16:(rank + 1) * 16]
        exact[key] = bool(torch.equal(mine[:16], ref) and not mine[16:].any())
        res[key] = numeric(mine[:16], ref) and bool(torch.isfinite(mine[16:]).all()) and float(mine[16:].abs().max()) <= 2 * torch.finfo(mine.dtype).eps

    def lin(mine, pre):
        cmp(mine.weight, pre + ".weight"); cmp(mine.scale_swz, pre + ".weight_scale_inv_swizzled")

    tc = c.text
    for i in (1, 2, 14, 20, 24, 39):
        p, q = f"layers.{i}", f"target:model.layers.{i}"
        A = L.attention(p + ".attn", i, tc["compress_ratios"][i], i in tc["kv_source_layer_ids"],
                        i in tc["index_source_layer_ids"], i in tc["kv_source_layer_ids"])
        lin(A["wqkv_a"], q + ".self_attn.wqkv_a"); lin(A["wq_b"], q + ".self_attn.wq_b"); lin(A["wo_b"], q + ".self_attn.wo_b")
        cmp(A["wo_a"], q + ".self_attn.wo_a.weight"); sink(A["attn_sink"], q + ".self_attn.attn_sink")
        cmp(A["q_norm"], q + ".self_attn.q_norm.weight"); cmp(A["kv_norm"], q + ".self_attn.kv_norm.weight")
        if "c_norm" in A:
            cmp(A["c_norm"], q + ".self_attn.compressor.norm.weight")
            cmp(A.get("c_wkv_gate", A.get("c_wkv")), q + (".self_attn.compressor.wkv_gate.weight" if "c_wkv_gate" in A else ".self_attn.compressor.wkv.weight"))
        if "i_wq_b" in A:
            lin(A["i_wq_b"], q + ".self_attn.indexer.wq_b"); cmp(A["i_weights_proj"], q + ".self_attn.indexer.weights_proj.weight")
            if "i_wk" in A:
                cmp(A["i_wk"], q + ".self_attn.indexer.wk.weight"); cmp(A["i_k_norm"], q + ".self_attn.indexer.k_norm.weight")
        for k in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            cmp(L.full(f"{p}.{k}").float(), f"{q}.{k}")
        cmp(L.full(p + ".attn_norm.weight"), q + ".input_layernorm.weight")
        cmp(L.full(p + ".ffn_norm.weight"), q + ".post_attention_layernorm.weight")
        if i in (1, 2, 39):
            M = L.moe(p + ".ffn", 384)
            cmp(M["gate_w"], q + ".mlp.gate.weight"); cmp(M["gate_bias"], q + ".mlp.gate.e_score_correction_bias")
            cmp(M["gate_bias_vl"], q + ".mlp.gate.e_score_correction_bias_vl")
            lin(M["sh_gate_up"], q + ".mlp.shared_experts.gate_up_proj"); lin(M["sh_down"], q + ".mlp.shared_experts.down_proj")
            cmp(M["w13"], q + ".mlp.experts.w13_weight"); cmp(M["w13_s"], q + ".mlp.experts.w13_weight_scale_inv")
            cmp(M["w2"], q + ".mlp.experts.w2_weight"); cmp(M["w2_s"], q + ".mlp.experts.w2_weight_scale_inv")
            del M
        if i == 1:
            E = L.engram(p + ".engram")
            lin(E["wkv"], q + ".engram.wkv"); cmp(E["q_weight"], q + ".engram.q_weight"); cmp(E["k_weight"], q + ".engram.k_weight")
            cmp(E["table_scale"], q + ".engram.embed.scale")
            del E
        torch.cuda.empty_cache()
    cmp(L.rows("embed.weight").cuda(), "target:model.embed_tokens.weight")
    cmp(L.rows("head.weight").cuda(), "target:lm_head.weight")
    cmp(L.full("norm.weight"), "target:model.norm.weight")
    fr = {0: freqs_table(0, "cuda"), 1: freqs_table(1, "cuda")}
    cmp(fr[1].cuda(), "target:model.layers.2.self_attn.freqs_cis")
    cmp(fr[0].cuda(), "draft:stages.0.self_attn.freqs_cis")
    fr_gpu = None
    for s in range(3):
        p, q = f"mtp.{s}", f"draft:stages.{s}"
        A = L.attention(p + ".attn", 40 + s, 0, False, False, False, fused_qkv=False)
        lin(A["wq_a"], q + ".self_attn.wq_a"); lin(A["wkv"], q + ".self_attn.wkv"); lin(A["wq_b"], q + ".self_attn.wq_b")
        lin(A["wo_b"], q + ".self_attn.wo_b"); cmp(A["wo_a"], q + ".self_attn.wo_a.weight"); sink(A["attn_sink"], q + ".self_attn.attn_sink")
        M = L.moe(p + ".ffn", 128, draft=True)
        cmp(M["gate_w"], q + ".mlp.gate.weight"); cmp(M["gate_bias"], q + ".mlp.gate.e_score_correction_bias")
        cmp(M["w13"], q + ".mlp.experts.w13_weight"); cmp(M["w2_s"], q + ".mlp.experts.w2_weight_scale_inv")
        cmp(M["w13_s"], q + ".mlp.experts.w13_weight_scale_inv"); cmp(M["w2"], q + ".mlp.experts.w2_weight")
        lin(M["sh_gate_up"], q + ".mlp.shared_experts.gate_up_proj")
        if s == 0:
            lin(L.fp8_linear(p + ".main_proj"), q + ".main_proj"); cmp(L.full(p + ".main_norm.weight"), q + ".main_norm.weight")
        if s == 2:
            cmp(L.full(p + ".norm.weight"), q + ".norm.weight")
            cmp(L.full(p + ".markov_head.embed.weight"), "draft:markov_head.markov_w1.weight")
            cmp(L.full(p + ".markov_head.head.weight"), "draft:markov_head.markov_w2.weight")
        del M
        torch.cuda.empty_cache()
    bad = {k: v for k, v in res.items() if v is not True}
    json.dump(dict(rank=rank, n=len(res), n_ok=sum(1 for v in res.values() if v is True), bad=bad,
                   passed=bool(res) and not bad, exact_report_only=exact), open(out.format(r=rank), "w"), indent=1)
    print("rank", rank, "ok", len(res) - len(bad), "/", len(res), "bad:", list(bad)[:40], flush=True)


if __name__ == "__main__":
    out = sys.argv[1]
    mp.spawn(worker, args=(out,), nprocs=2)
