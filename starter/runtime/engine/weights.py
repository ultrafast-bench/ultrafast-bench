"""Per-rank TP=4 weights for DeepSeek-V4.1-Flash, post-processed into the layouts the block kernels
take (same layouts SGLang v0.5.21 builds at load time):

  dense fp8 32x32 linears -> e4m3 weight [N, K] + per-row e8m0 scales, 128x4 swizzled (mm_mxfp8)
  wo_a                    -> bf16 [2 groups * 1024, 4096] (dequantized at load)
  routed experts (fp4)    -> TRT-LLM-gen fp4 block-scale layout (pad I 576->640, [w3; w1], permuted)
  engram table            -> row shard [N*r//4, N*(r+1)//4) fp8 + e8m0
Weight ownership per block is recorded in BLOCK_WEIGHTS (block interface notes)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .ckpt import Ckpt, shard_range

H = 5120
N_HEADS, HEAD_DIM, ROPE_DIM = 64, 512, 64
Q_LORA, O_LORA, O_GROUPS = 1280, 1024, 8
MOE_I, MOE_I_PAD = 2304, 640
IDX_HEADS, IDX_DIM = 32, 128
EPILOGUE_TILE_M = 128


def _dev():
    return torch.device("cuda", torch.cuda.current_device())


@dataclass
class Mxfp8Linear:
    weight: torch.Tensor  # e4m3 [N, K]
    scale_swz: torch.Tensor  # swizzled e8m0 bytes

    @property
    def n(self):
        return self.weight.shape[0]


def _e8m0_rows(scale: torch.Tensor, n: int) -> torch.Tensor:
    """checkpoint e8m0 [ceil(N/32), K/32] -> per-row uint8 [N, K/32]."""
    return scale.view(torch.uint8).repeat_interleave(32, dim=0)[:n].contiguous()


def make_mxfp8(weight: torch.Tensor, scale_rows_u8: torch.Tensor) -> Mxfp8Linear:
    from flashinfer import block_scale_interleave
    w = weight.to(_dev(), non_blocking=True).contiguous()
    s = scale_rows_u8.to(_dev(), non_blocking=True).contiguous()
    return Mxfp8Linear(w, block_scale_interleave(s).contiguous())


class Loader:
    def __init__(self, ckpt: Ckpt, rank: int, world: int):
        self.c, self.rank, self.world = ckpt, rank, world

    # ---------------- generic readers
    def full(self, name, dtype=None):
        t = self.c.read(name).to(_dev(), non_blocking=True)
        return t if dtype is None else t.to(dtype)

    def rows(self, name, n_total=None):
        _, shape = self.c.meta(name)
        a, b = shard_range(shape[0], self.rank, self.world)
        return self.c.read(name, 0, a, b)

    def fp8_linear(self, prefix, row_shard=False, col_shard=False) -> Mxfp8Linear:
        w_name, s_name = prefix + ".weight", prefix + ".scale"
        _, (n, k) = self.c.meta(w_name)
        if row_shard:
            a, b = shard_range(n, self.rank, self.world)
            w = self.c.read(w_name, 0, a, b)
            s = _e8m0_rows(self.c.read(s_name), n)[a:b]
        elif col_shard:
            a, b = shard_range(k, self.rank, self.world)
            w = self.c.read(w_name, 1, a, b)
            s = _e8m0_rows(self.c.read(s_name, 1, a // 32, b // 32), n)
        else:
            w = self.c.read(w_name)
            s = _e8m0_rows(self.c.read(s_name), n)
        return make_mxfp8(w, s)

    def fp8_dequant_bf16(self, prefix, row_range=None) -> torch.Tensor:
        """weight.float() * scale.float() per 32x32 block -> bf16 (SGLang's wo_a load path)."""
        w = self.c.read(prefix + ".weight").to(_dev())
        s = self.c.read(prefix + ".scale").to(_dev())
        n, k = w.shape
        sf = s.float().repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)[:, :k]
        out = (w.float() * sf).to(torch.bfloat16)
        if row_range is not None:
            out = out[row_range[0]:row_range[1]].contiguous()
        return out

    # ---------------- attention
    def attention(self, p: str, layer_id: int, ratio: int, is_kv_source: bool, is_index_source: bool,
                  owns_index_k: bool, fused_qkv: bool = True) -> dict:
        r = self.rank
        W = {}
        wq_a_w, wkv_w = self.c.read(p + ".wq_a.weight"), self.c.read(p + ".wkv.weight")
        wq_a_s = _e8m0_rows(self.c.read(p + ".wq_a.scale"), Q_LORA)
        wkv_s = _e8m0_rows(self.c.read(p + ".wkv.scale"), HEAD_DIM)
        if fused_qkv:
            W["wqkv_a"] = make_mxfp8(torch.cat([wq_a_w, wkv_w]), torch.cat([wq_a_s, wkv_s]))
        else:
            W["wq_a"] = make_mxfp8(wq_a_w, wq_a_s)
            W["wkv"] = make_mxfp8(wkv_w, wkv_s)
            W["wkv_raw"] = (wkv_w, wkv_s)
        W["q_norm"] = self.full(p + ".q_norm.weight")
        W["kv_norm"] = self.full(p + ".kv_norm.weight")
        W["wq_b"] = self.fp8_linear(p + ".wq_b", row_shard=True)
        g = O_GROUPS // self.world
        W["wo_a"] = self.fp8_dequant_bf16(p + ".wo_a", (r * g * O_LORA, (r + 1) * g * O_LORA))
        W["wo_b"] = self.fp8_linear(p + ".wo_b", col_shard=True)
        sink = self.full(p + ".attn_sink").float()
        hl = N_HEADS // self.world
        sink_pad = torch.zeros(N_HEADS, dtype=torch.float32, device=_dev())
        sink_pad[:hl] = sink[r * hl:(r + 1) * hl]
        W["attn_sink"] = sink_pad
        if is_kv_source:
            cp = p + ".compressor"
            if ratio == 2:
                W["c_wkv_gate"] = torch.cat([self.full(cp + ".wkv.weight"), self.full(cp + ".wgate.weight")]).contiguous()
            else:
                W["c_wkv"] = self.full(cp + ".wkv.weight")
            W["c_norm"] = self.full(cp + ".norm.weight")
        if is_index_source:
            ip = p + ".indexer"
            W["i_wq_b"] = self.fp8_linear(ip + ".wq_b")
            W["i_weights_proj"] = self.full(ip + ".weights_proj.weight")
            if owns_index_k:
                W["i_wk"] = self.full(ip + ".wk.weight")
                W["i_k_norm"] = self.full(ip + ".k_norm.weight")
        return W

    # ---------------- MoE
    def experts(self, p: str, n_experts: int) -> dict:
        from flashinfer.fp4_quantization import block_scale_interleave
        from flashinfer.fused_moe.core import (_maybe_get_cached_w3_w1_permute_indices,
                                               get_w2_permute_indices_with_cache)
        a, b = shard_range(MOE_I, self.rank, self.world)  # 576 rows of this rank
        il = b - a
        dev = _dev()
        cache: dict = {}
        g1_w, g1_s, g2_w, g2_s = [], [], [], []
        for e in range(n_experts):
            ep = f"{p}.experts.{e}"
            w1 = self.c.read(ep + ".w1.weight", 0, a, b)
            w3 = self.c.read(ep + ".w3.weight", 0, a, b)
            s1 = self.c.read(ep + ".w1.scale", 0, a, b)
            s3 = self.c.read(ep + ".w3.scale", 0, a, b)
            w2 = self.c.read(ep + ".w2.weight", 1, a // 2, b // 2)
            s2 = self.c.read(ep + ".w2.scale", 1, a // 32, b // 32)
            # pad I 576 -> 640 (zero weights, scale 1.0 == e8m0 127), then reorder [w1; w3] -> [w3; w1]
            w13 = torch.zeros(2 * MOE_I_PAD, H // 2, dtype=torch.uint8, device=dev)
            s13 = torch.full((2 * MOE_I_PAD, H // 32), 127, dtype=torch.uint8, device=dev)
            w13[:il] = w3.view(torch.uint8).to(dev)
            w13[MOE_I_PAD:MOE_I_PAD + il] = w1.view(torch.uint8).to(dev)
            s13[:il] = s3.view(torch.uint8).to(dev)
            s13[MOE_I_PAD:MOE_I_PAD + il] = s1.view(torch.uint8).to(dev)
            w2p = torch.zeros(H, MOE_I_PAD // 2, dtype=torch.uint8, device=dev)
            s2p = torch.full((H, MOE_I_PAD // 32), 127, dtype=torch.uint8, device=dev)
            w2p[:, :il // 2] = w2.view(torch.uint8).to(dev)
            s2p[:, :il // 32] = s2.view(torch.uint8).to(dev)
            perm = _maybe_get_cached_w3_w1_permute_indices(cache, w13, EPILOGUE_TILE_M)
            g1_w.append(w13[perm.to(dev)].contiguous())
            perm_sf = _maybe_get_cached_w3_w1_permute_indices(cache, s13, EPILOGUE_TILE_M, num_elts_per_sf=16)
            g1_s.append(block_scale_interleave(s13[perm_sf.to(dev)].contiguous()))
            perm = get_w2_permute_indices_with_cache(cache, w2p, EPILOGUE_TILE_M)
            g2_w.append(w2p[perm.to(dev)].contiguous())
            perm_sf = get_w2_permute_indices_with_cache(cache, s2p, EPILOGUE_TILE_M, num_elts_per_sf=16)
            g2_s.append(block_scale_interleave(s2p[perm_sf.to(dev)].contiguous()))
        return dict(
            w13=torch.stack(g1_w), w13_s=torch.stack(g1_s).view(torch.float8_e4m3fn).reshape(n_experts, 2 * MOE_I_PAD, -1),
            w2=torch.stack(g2_w), w2_s=torch.stack(g2_s).view(torch.float8_e4m3fn).reshape(n_experts, H, -1),
            clamp=torch.full((n_experts,), 10.0, dtype=torch.float32, device=dev),
            ones=torch.ones(n_experts, dtype=torch.float32, device=dev),
        )

    def moe(self, p: str, n_experts: int, draft: bool = False) -> dict:
        W = {}
        W["gate_w"] = self.full(p + ".gate.weight")
        if draft:
            # SGLang v0.5.21 never loads the draft gates' correction bias (it stays zero) and the draft has no
            # VL routing; neither checkpoint tensor is read, so T5 reports them as unused.
            W["gate_bias"] = torch.zeros(n_experts, dtype=torch.float32, device=_dev())
        else:
            W["gate_bias"] = self.full(p + ".gate.bias").float()
            W["gate_bias_vl"] = self.full(p + ".gate.bias_vl").float()
        sp = p + ".shared_experts"
        a, b = shard_range(MOE_I, self.rank, self.world)
        w1, w3 = self.c.read(sp + ".w1.weight", 0, a, b), self.c.read(sp + ".w3.weight", 0, a, b)
        s1 = _e8m0_rows(self.c.read(sp + ".w1.scale"), MOE_I)[a:b]
        s3 = _e8m0_rows(self.c.read(sp + ".w3.scale"), MOE_I)[a:b]
        W["sh_gate_up"] = make_mxfp8(torch.cat([w1, w3]), torch.cat([s1, s3]))
        W["sh_down"] = self.fp8_linear(sp + ".w2", col_shard=True)
        W.update(self.experts(p, n_experts))
        return W

    def hc(self, p: str) -> dict:
        return {k: self.full(f"{p}.{k}").float() for k in
                ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale")}

    def engram(self, p: str) -> dict:
        _, (n, d) = self.c.meta(p + ".embed.weight")
        a, b = n * self.rank // self.world, n * (self.rank + 1) // self.world
        return dict(
            table=self.c.read(p + ".embed.weight", 0, a, b).to(_dev()),
            table_scale=self.c.read(p + ".embed.scale", 0, a, b).to(_dev()),
            row_lo=a, row_hi=b,
            wkv=self.fp8_linear(p + ".wkv"),
            q_weight=self.full(p + ".q_weight"), k_weight=self.full(p + ".k_weight"),
        )


@dataclass
class ModelWeights:
    embed: torch.Tensor = None  # vocab shard [V/4, H] bf16
    head: torch.Tensor = None  # vocab shard [V/4, H] bf16
    norm: torch.Tensor = None
    layers: list = field(default_factory=list)
    mtp: list = field(default_factory=list)
    commit_wkv: Mxfp8Linear = None


def load_weights(ckpt_path: str, rank: int, world: int, n_layers: int | None = None, log=print) -> ModelWeights:
    c = Ckpt(ckpt_path)
    tc = c.text
    L = Loader(c, rank, world)
    n_layers = tc["num_hidden_layers"] if n_layers is None else n_layers
    ratios = tc["compress_ratios"]
    kv_src, idx_src = set(tc["kv_source_layer_ids"]), set(tc["index_source_layer_ids"])
    eng = set(tc["engram_layer_ids"])
    mw = ModelWeights()
    t0 = time.time()
    mw.embed = L.rows("embed.weight").to(_dev())
    mw.head = L.rows("head.weight").to(_dev())
    mw.norm = L.full("norm.weight")
    for i in range(n_layers):
        p = f"layers.{i}"
        lw = dict(id=i, ratio=ratios[i])
        lw["attn_norm"] = L.full(p + ".attn_norm.weight")
        lw["ffn_norm"] = L.full(p + ".ffn_norm.weight")
        lw.update(L.hc(p))
        lw["attn"] = L.attention(p + ".attn", i, ratios[i], i in kv_src, i in idx_src, i in kv_src)
        lw["moe"] = L.moe(p + ".ffn", tc["n_routed_experts"])
        if i in eng:
            lw["engram"] = L.engram(p + ".engram")
        mw.layers.append(lw)
        log(f"[rank{rank}] layer {i} loaded ({time.time() - t0:.0f}s)")
    for s in range(tc["num_nextn_predict_layers"]):
        p = f"mtp.{s}"
        lw = dict(id=n_layers + s, ratio=0)
        lw["attn_norm"] = L.full(p + ".attn_norm.weight")
        lw["ffn_norm"] = L.full(p + ".ffn_norm.weight")
        lw.update(L.hc(p))
        lw["attn"] = L.attention(p + ".attn", n_layers + s, 0, False, False, False, fused_qkv=False)
        lw["moe"] = L.moe(p + ".ffn", tc["dspark_n_routed_experts"], draft=True)
        if c.has(p + ".main_proj.weight"):
            lw["main_proj"] = L.fp8_linear(p + ".main_proj")
            lw["main_norm"] = L.full(p + ".main_norm.weight")
        if c.has(p + ".markov_head.embed.weight"):
            lw["norm"] = L.full(p + ".norm.weight")
            lw["markov_w1"] = L.full(p + ".markov_head.embed.weight")
            lw["markov_w2"] = L.rows(p + ".markov_head.head.weight").to(_dev())
        mw.mtp.append(lw)
    # KI: the three draft-layer wkv projections stacked into one [1536, 5120] MXFP8 GEMM (SGLang CommitKvProj)
    raw = [m["attn"].pop("wkv_raw") for m in mw.mtp]
    mw.commit_wkv = make_mxfp8(torch.cat([w for w, _ in raw]), torch.cat([s_ for _, s_ in raw]))
    torch.cuda.synchronize()
    mw.ckpt_used = sorted(c.used)
    mw.ckpt_all = sorted(c.index)
    log(f"[rank{rank}] all weights loaded in {time.time() - t0:.0f}s, "
        f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    return mw


# ---------------------------------------------------------------------------------------------------------------
# processed-weight cache: the post-processed per-rank tensors, so later processes skip reading and re-processing
# the checkpoint.  Key = checkpoint files (name, size, mtime) + this module's and ckpt.py's source + rank / world /
# layer count; a mismatch rebuilds.  Location $NMB_WCACHE (default <task root>/cache/wcache); NMB_WCACHE=0 off.
def _map(obj, fn):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, Mxfp8Linear):
        return Mxfp8Linear(fn(obj.weight), fn(obj.scale_swz))
    if isinstance(obj, ModelWeights):
        new = ModelWeights()
        for k, v in vars(obj).items():
            setattr(new, k, _map(v, fn))
        return new
    if isinstance(obj, dict):
        return {k: _map(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_map(v, fn) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_map(v, fn) for v in obj)
    return obj


def _cache_key(ckpt_path, rank, world, n_layers):
    import hashlib
    import os
    h = hashlib.sha256()
    for f in sorted(os.listdir(ckpt_path)):
        st = os.stat(os.path.join(ckpt_path, f))
        h.update(f"{f}:{st.st_size}:{int(st.st_mtime)};".encode())
    here = os.path.dirname(os.path.abspath(__file__))
    for src in ("weights.py", "ckpt.py"):
        h.update(open(os.path.join(here, src), "rb").read())
    import flashinfer
    h.update(f"{rank}/{world}/{n_layers}/torch={torch.__version__}/flashinfer={flashinfer.__version__}".encode())
    return h.hexdigest()[:20]


def load_weights_cached(ckpt_path, rank, world, n_layers=None, log=print):
    import os
    from .paths import WCACHE as root
    if root == "0":
        return load_weights(ckpt_path, rank, world, n_layers=n_layers, log=log)
    path = os.path.join(root, _cache_key(ckpt_path, rank, world, n_layers), f"rank{rank}.pt")
    t0 = time.time()
    if os.path.exists(path):
        cpu = torch.load(path, weights_only=False, mmap=True)
        mw = _map(cpu, lambda t: t.to(_dev(), non_blocking=True))
        torch.cuda.synchronize()
        log(f"[rank{rank}] all weights loaded in {time.time() - t0:.0f}s from cache {path}, "
            f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB")
        return mw
    mw = load_weights(ckpt_path, rank, world, n_layers=n_layers, log=log)
    t1 = time.time()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(_map(mw, lambda t: t.cpu()), tmp)
    os.replace(tmp, path)
    log(f"[rank{rank}] processed weights cached in {time.time() - t1:.0f}s: {path}")
    return mw
