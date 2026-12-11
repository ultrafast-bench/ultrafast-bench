# DSV4.1 FFN/MoE half, layer-loop glue, embedding/engram, head: notes

Scope: SGLang v0.5.21, TARGET_VERIFY R=6 rows, bs=1, TP=4 (MoE is TP, ep=1, local I = 576 padded
to 640), SM103, CUDA-graph replay path, default env. Everything below runs on ONE stream in this
order. Companion notes: `dsv4_kernel_path.md` (attention half), `dspark_semantics.md`.
Prefixes: `M`=srt/models/deepseek_v4.py, `V2`=srt/models/deepseek_v2.py,
`MX`=srt/layers/quantization/mxfp4_flashinfer_trtllm_moe.py, `ARM`=kernels/ops/communication/all_reduce_mhc.py,
`ARF`=kernels/ops/communication/all_reduce_fusion.py, `CA2`=srt/distributed/device_communicators/custom_all_reduce_v2.py,
`E`=srt/layers/engram.py, `LP`=srt/layers/logits_processor.py, `K`=python/sglang/kernels.
Config values (cfg.*) come from the ckpt config.json. Code defaults (srt/configs/deepseek_v4.py:66-138):
- rms_norm_eps: code default 1e-6; dsv4_kernel_path.md records 1e-20. **Read it from the ckpt.**
- hc_eps 1e-6, hc_sinkhorn_iters 20, hc_mult 4
- routed_scaling_factor 1.5, norm_topk_prob True, num_experts_per_tok 6
- image_token_id 129264
- swiglu_limit (10.0 per the notes)

Shapes: H=5120, HC=4, R=6. `h` is the residual stream: [R,4,5120] bf16, contiguous.

---------------------------------------------------------------------------------------------
## 0. Model.forward and glue (M:4676-4840, M:4386-4557)

```python
# --- embedding (M:4691; vocab_parallel_embedding.py:530-590) ---
from sglang.kernels.ops.embeddings.vocab_parallel_embedding import vocab_parallel_embedding as fused_vocab_parallel_embedding
# Shard: vocab 129280/4 = 32320 rows per rank, org_vocab_start = rank*32320, end = +32320.
# No padding and no added vocab (unchecked: padding = 0 iff 129280 % (64*4) == 0, which holds).
e = fused_vocab_parallel_embedding(input_ids,            # [R] int64 (the verify ids)
        embed_w,                                         # [32320,5120] bf16, this rank's shard
        org_vocab_start, org_vocab_end, 0, 0, 0)         # out-of-shard rows are zero; [R,5120] bf16
e = tensor_model_parallel_all_reduce(e)                  # CA-v2 1shot_push (sec. 3.2), 61 KB, outplace
h = e.unsqueeze(1).repeat(1, 4, 1)                       # [R,4,5120] bf16 (M:4697)
input_ids_global = input_ids                             # getattr(fb,"input_ids_global",input_ids), M:4713
# DSPARK capture list: dspark_layers_to_capture = [37,38,39] (M:4716, set_dspark_layers_to_capture M:5034)
```
`maybe_detect_oob` (M:580 of the embedding file) is a debug probe. It launches nothing by default (not verified).

```python
# --- engram hashing, once per forward (M:4398-4422; E:275-378) ---
from sglang.kernels.ops.embeddings.engram_hash import engram_hash_ids, MODE_VERIFY, engram_commit_history
hash_ids, _tokens = engram_hash_ids(
    input_ids, fb.positions,             # [R] ids, [R] int64 positions L..L+5
    mode=MODE_VERIFY, history=hasher.history,   # int32 [num_req_slots+1, 3], oldest first; read only
    token_map=hasher.token_map, multipliers=hasher.multipliers, primes=hasher.primes,
    offsets=hasher.offsets, pad_id=hasher.pad_id,   # pad_id = token_map[cfg.engram_pad_token_id]
    num_real=R, req_slots=fb.req_pool_indices,      # [1]; history row = history[req_slots[t // block]]
    block=R,                                        # = spec_info.draft_token_num = 6
    row=None, starts=None,
    image_token_id=cfg.image_token_id, mm_pad_shift=MM_PAD_SHIFT_VALUE)  # srt/managers/schedule_batch.py
# hash_ids: int64 [R, 2 (engram layers 1,14), 24 = (max_ngram 4 - 1) * 8 heads]; already global table rows.
# VERIFY does NOT write history (commit_rows=None, E:315-320).
```
- **Predecessor rule** (torch reference `E:400-445`): for token t (offset o = t mod R) at shift s:
  - s ≤ o: use `ids[t-s]`
  - otherwise: `history[row][n-2-(s-o-1)]`
- `blocked` holds where `pos < s`.
- With an image token, an image id blocks all older predecessors (cummax).
- **After accept** (outside the graph, `dspark_worker_v2.py:905` → `ngram_embedding_manager.py:94-104` → `E:447-470`):
  ```python
  engram_commit_history(hasher.history, verify_ids_2d,   # [1,6] raw ids (int64)
                        req_pool_indices, commit_lens)   # commit_lens = correct_len+1, int
  # new history[req] = cat(old_history[req](3), verify_ids)[commit : commit+3]  (raw ids, not token-mapped)
  ```

```python
# --- per-layer loop (M:4434-4553), i = 0..39 ---
prev_pre = None; precomputed_attn = None            # combined_attn/normalized_attn stay None for R<=8
for i in range(40):
    if layers[i].engram is not None:                 # i in (1, 14)
        precomputed_attn = None
        before = h
        h = engram_forward(layers[i].engram, h, hash_ids[:, engram.layer_hash_index])  # idx 0 for L1, 1 for L14
        h = torch.where((input_ids == cfg.image_token_id)[:, None, None], before, h)   # M:4459-4465
    if i in (37, 38, 39):
        aux.append(h.mean(dim=1))                    # bf16 [R,5120]; attention INPUT of layer i
    next_norm = layers[i+1].input_layernorm if (i+1 < 40 and layers[i+1].engram is None) else None
        # Other gates hold for R<=8 verify (M:4501-4532): blackwell, the next layer accepts mxfp8 swizzled
        # input, bf16 [5120] weight, not batch-invariant.
        # -> next_norm is None for i = 0, 13 and 39.
    next_input = []
    h, prev_pre = layer_forward(i, h, prev_pre, precomputed_attn, next_norm, next_input)   # sec. 1
    precomputed_attn = next_input[0] if next_input else None   # (normalized bf16, Mxfp8SwizzledInput)
# --- head (M:4810-4837, sec. 4) ---
```

---------------------------------------------------------------------------------------------
## 1. DeepseekV4DecoderLayer.forward_hc_pre_from_prev, R ≤ 8 (M:3505-3747)

```python
residual = h                                          # h_in [R,4,5120]
# A1  attn input combine+norm (_hc_combine M:3192-3277)
if prev_pre is None:          # layer 0
    x = sgl_kernel.rmsnorm(h[:, 0, :].contiguous(), input_layernorm.weight, cfg.rms_norm_eps)  # layernorm.py:612
    x_quant = None            # wqkv_a quantizes internally
elif precomputed_attn is None: # layers 1 and 14 (after engram)
    from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm_mxfp8
    x, q, sf = hc_combine_norm_mxfp8(h.flatten(1), prev_pre, input_layernorm.weight, cfg.rms_norm_eps)
    x_quant = Mxfp8SwizzledInput(q, sf)   # srt/layers/quantization/mxfp8_input.py (NamedTuple data, scales)
else:                          # all other layers
    x, x_quant = precomputed_attn       # produced by layer i-1's moe_finalize_all_reduce_mhc_quant
# A2  attn stats on h_in (computed lazily; materialized just before the AR kernel)
attn_pre, attn_post, attn_comb = hc_mix_stats_sinkhorn(
    h.flatten(1), hc_attn_fn, hc_attn_scale, hc_attn_base, 4, cfg.hc_sinkhorn_iters,
    cfg.rms_norm_eps, cfg.hc_eps)   # K/ops/layernorm/mhc.py:2441
    # out fp32 pre [R,4], post [R,4], comb [R,4,4]
    # hc_*_fn fp32 [24,20480], scale [3], base [24]
# A3-A5 attention (dsv4_kernel_path.md sec. 1.2)
# A6 wo_b with skip_all_reduce=True -> o [R,5120] bf16 partial (M:2517-2521), then (M:2525-2558):
from sglang.kernels.ops.communication.all_reduce_mhc import all_reduce_mhc_norm
o_red, h_mid, x_ffn = all_reduce_mhc_norm(o, residual, attn_post, attn_comb, attn_pre,
        post_attention_layernorm.weight, cfg.rms_norm_eps, world_size=4)
# == moe_finalize_all_reduce_mhc_norm(o, idx=arange(R,int32), w=ones(R,1,fp32), top_k=1, shared=None,
#        residual, post, comb, pre, w_norm, eps, world_size=4)   (ARM:213-241; _identity_routing cached)
# JIT module = MoeFinalizeAllReduceKernel<4,5120,1,cluster=5,pdl=True,float32,True>::run_mhc_norm
# h_mid [R,4,5120] bf16 (new tensor); x_ffn = RMSNorm(sum_k attn_pre[k] * h_mid[:,k]) bf16 [R,5120]
```
- **Gate for A6:** `get_registered_comm(4) is not None` (M:3557-3604). It is True on every graph replay.
- If the gate is False (the first warmup's layer 0 only; sec. 4): `tensor_model_parallel_all_reduce(o)`, then `_hc_post_with_combine` → `self.hc_post`, then FFN `_hc_combine` → Triton `hc_combine_norm`.

```python
# F0  FFN input: x = x_ffn  (ffn _hc_combine returns normalized directly, M:3643-3650; no quant list)
residual = h_mid
# F1  FFN MhcPostFusion (M:3672-3699):
mhc = MhcPostFusion(residual=h_mid, post=None, comb=None, stats_stream, record_stats=ffn_stats,
                    combine_only=False); if next_norm: mhc.norm_weight=next_norm.weight; mhc.norm_eps=eps
#     ffn_stats = hc_mix_stats_sinkhorn(h_mid.flatten(1), hc_ffn_fn, hc_ffn_scale, hc_ffn_base, 4, 20, eps, hc_eps)
# F2  y = DeepseekV2MoE.forward(x, fb, input_ids=input_ids, input_ids_global=input_ids)   (sec. 2)
#     -> in-graph path is forward_normal_dual_stream (V2:976-1202); it fills mhc.output (+ normalized, quantized)
ffn_pre = mhc.pre
h_out = mhc.output                               # [R,4,5120] bf16
if mhc.quantized is not None:                    # only when next_norm was set
    next_input.append((mhc.normalized, Mxfp8SwizzledInput(*mhc.quantized)))   # M:3713-3716
return h_out, ffn_pre                            # ffn_pre becomes the next layer's prev_pre
```
`MhcPostFusion` (srt/layers/moe/mhc_post_fusion.py) is only a ContextVar carrier. `materialize_stats()` runs `record_stats` once. Single-stream: compute the stats any time after `h_mid` exists and before the fused kernel.

---------------------------------------------------------------------------------------------
## 2. DeepseekV2MoE.forward_normal_dual_stream, single-stream order (V2:976-1202)

Dispatch: `_can_dual_stream_graph` is False (`SGLANG_ENABLE_PCG_DSV2_DUAL_STREAM`=False, V2:252). `alt_stream` is set, `get_is_capture_mode()` is True and we are not in a breakable graph. So we take `forward_normal_dual_stream` (V2:950-962). `pre_quant_input = None` (`SGLANG_OPT_MOE_QUANT_ONCE`=False, environ.py:1282).

```python
x = hidden_states                                  # [R,5120] bf16 (= x_ffn)
# (1) router gate (MoEGate.forward V2:520-555): weight bf16 [384,5120]; tiny max = 16 (deepseek_common/utils.py:185-203)
from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
logits = tiny_gemm_bf16(x, gate.weight, out_dtype=torch.float32, max_m=16)   # [R,384] fp32; n_split default
# (2) vision_topk -> moe_fused_gate (srt/multimodal/dsv41/vl_routing.py:23-71; K/ops/moe/moe_fused_gate.py:337-502)
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
packed = torch.empty((R, 6), dtype=torch.int32)            # flashinfer_mxfp4 backend -> packed_out given
topk_w, topk_ids = moe_fused_gate(
    logits, gate.e_score_correction_bias,                  # fp32 [384]
    topk=6, scoring_func="sqrtsoftplus", num_fused_shared_experts=0,
    bias_alt=gate.e_score_correction_bias_vl,              # fp32 [384]
    input_ids=input_ids_global,                            # [R] (== input_ids)
    bias_alt_token_id=cfg.image_token_id,
    renormalize=True,                                      # norm_topk_prob and top_k > 1
    renormalize_epsilon=1e-20,                             # _RENORMALIZE_SUM_EPSILON, srt/layers/moe/topk.py:147
    routed_scaling_factor=1.5,
    apply_routed_scaling_factor_on_output=True,   # Mxfp4FlashinferTrtllmMoEMethod.fuse_routed_scaling_factor_in_topk=True (MX:113)
    num_token_non_padded=fb.moe_num_token_non_padded(),    # device int scalar = R; HAS_PADDING=True variant
    packed_out=packed,                                     # (id<<16)|bf16(w); NOT consumed by the mxfp4 apply
    sqrtsoftplus_log1p=True)
# topk_w fp32 [R,6] (x1.5 included), topk_ids int32 [R,6].
# Launch: grid (cdiv(R,1),) with BLOCK_M=1 (BLOCK_N=512), num_warps=1. PDL OFF on SM103 for N=384,K=6,M<=8.
# (3) routed-input MXFP8 quant (capture: on moe_routed_quant_stream; warmups: inside apply). Same kernel:
from flashinfer import mxfp8_quantize       # via fp8_utils.flashinfer_mxfp8_quantize (fp8_utils.py:532-548)
x_q, x_sf = mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=5120, backend="cute-dsl",
                           sf_swizzle_layout=SfLayout.layout_linear)        # MX:331-347
x_sf = x_sf.view(torch.float8_e4m3fn).reshape(R, -1)      # [R,160] (ue8m0 bytes typed as e4m3fn)
# (4) routed experts, deferred finalize (FusedMoE.forward_deferred_finalize layer.py:1622-1640 -> MX:349-479)
from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
res = trtllm_fp4_block_scale_routed_moe(
    topk_ids=(topk_ids, topk_w),          # unpacked tuple (int32 ids, fp32 weights)
    routing_bias=None,
    hidden_states=x_q, hidden_states_scale=x_sf,
    gemm1_weights=w13,                    # uint8 [384, 2*640, 2560] shuffled, [up;gate] order
    gemm1_weights_scale=w13_s,            # e8m0 bytes viewed e4m3fn [384, 1280, 160], interleaved
    gemm1_bias=None, gemm1_alpha=None, gemm1_beta=None,
    gemm1_clamp_limit=torch.full((384,), cfg.swiglu_limit, fp32),   # MX:134-143
    gemm2_weights=w2,                     # uint8 [384, 5120, 320]
    gemm2_weights_scale=w2_s,             # [384, 5120, 20] (640/32)
    gemm2_bias=None,
    output1_scale_scalar=ones(384,fp32), output1_scale_gate_scalar=ones(384,fp32),
    output2_scale_scalar=ones(384,fp32),
    num_experts=384, top_k=6, n_group=1, topk_group=1,
    intermediate_size=640,                # w2.shape[2]*2 (uint8)
    local_expert_offset=0, local_num_experts=384,
    routed_scaling_factor=1.0, routing_method_type=int(RoutingMethodType.TopK),
    do_finalize=False,                    # is_deferred_finalize_enabled() inside the context
    tune_max_num_tokens=8,                # next_power_of_2(R)
    output=None,                          # symm_output only for 96 < T <= 384 or no-defer
    enable_pdl=True)                      # is_arch_support_pdl() and R <= SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS(8192)
gemm2_out, expert_weights, idx = res[:3]  # bf16 [P,5120]; bf16|fp32 [R,6]; int32 [R*6]
# (5) shared expert, after routed (alt_stream in capture; V2:1097-1107, MLP V2:308-458)
gu = mxfp8_linear(x, shared.gate_up_proj)            # [R,1152] bf16 = [gate 576 | up 576] of this rank
s  = torch.empty(R, 576, bf16); silu_and_mul_clamp(gu, s, float(cfg.swiglu_limit))  # K/ops/moe/dsv4.py:178
shared_out = mxfp8_linear(s, shared.down_proj)       # [R,5120] bf16 partial, reduce_results=False
# (6) fused finalize + shared add + AR + hc_post [+ next norm + MXFP8] (V2:1132-1202)
```
- **(4) Tactic/autotune:** autotuning runs in the `maybe_flashinfer_autotune_speculative_draft` warmup. The chosen tactic sits in flashinfer's autotuner cache, keyed by `tune_max_num_tokens`. (not verified) We must reproduce the same tactic, or get the same bits independent of tactic.
- **(4) `expert_weights` dtype (not verified):** flashinfer ≥ 0.6.18 returns the caller's dtype (fp32) for unpacked routing (`moe_runner/flashinfer_trtllm.py:98-121`). The dtype selects the JIT template variant of the finalize kernel.
- **(5) Fast path not taken:** the deep_gemm fast path at V2:367-402 needs uint8 weights; ours are `float8_e4m3fn`, so it does not apply.
- **`mxfp8_linear`:** `Fp8LinearMethod.apply` → `flashinfer_mxfp8_blockscaled_linear(input=x, weight=W e4m3 [N,K], weight_scale=layer.weight_scale_inv_swizzled, backend="cute-dsl", pin_tactic=True)` (fp8.py:1165-1222, fp8_utils.py:751-760, 1493-1560). The body:
  ```python
  q, sf = flashinfer_mxfp8_quantize(x2d, is_sf_swizzled_layout=True, alignment=32)   # backend default "cute-dsl"
  with flashinfer.autotuner.autotune(False, skip_ops={"mxfp8_gemm"}):
      out = flashinfer.mm_mxfp8(q, W.t(), sf, w_scale_swz.t() if 2-D else w_scale_swz,
                                out_dtype=torch.bfloat16, use_8x4_sf_layout=False, backend="cute-dsl")
  ```
  `w_scale_swz.t()` applies only when the scale is 2-D.
- **Gate for (6):** `use_fused_finalize_all_reduce` (V2:1055-1065) needs:
  - `_fuse_finalize_all_reduce` (dsv4, hc_pre_from_prev, blackwell, tp=4; V2:620-625)
  - R ≤ 384
  - `should_use_fuse_finalize_all_reduce` (MX:576-600): mxfp4 trtllm method, precision "default", fused scaling; `valid_cluster_sizes(5120)` = [1,2,4,5]; the probe returns 4; R ≤ `num_push_blocks` (512); `R*5120*2 ≤ 4 MiB`

```python
# (6) single stream: materialize mhc stats first, then:
args = (gemm2_out, idx, expert_weights, 6, shared_out, h_mid, ffn_post, ffn_comb)
if next_norm is not None:     # layers 1..12, 14..38
    from sglang.kernels.ops.communication.all_reduce_mhc import moe_finalize_all_reduce_mhc_quant
    y, h_out, normalized, q, sf = moe_finalize_all_reduce_mhc_quant(*args, ffn_pre,
            next_norm.weight, cfg.rms_norm_eps, world_size=4)        # ARM:285-361, asserts 0<R<=8
    # JIT MoeFinalizeAllReduceKernel<4,5120,6,5,True,w_dtype,True,True>::run_mhc_quant
    # q: e4m3 [R,5120]; sf: uint8 flat [(5120//32)*128] = 128x4-swizzled ue8m0 (rows padded to 128)
    # -> next layer x = normalized, x_quant = Mxfp8SwizzledInput(q, sf)
else:                         # layers 0, 13, 39
    from sglang.kernels.ops.communication.all_reduce_mhc import moe_finalize_all_reduce_mhc
    y, h_out = moe_finalize_all_reduce_mhc(*args, world_size=4)     # ARM:79-112; <...,True>::run_mhc
```
- **What the kernel computes** (header `K/jit/csrc/distributed/all_reduce_fusion.cuh:1-28`):
  - `local = Σ_k w[t,k]*gemm2_out[idx[t*6+k]]` (fp32), then `+ shared` (rounding points equal the unfused `finalize → shared.add_(routed)`)
  - 1shot Lamport push all-reduce, fp32, in rank order
  - `h_out = post*y + comb·h_mid`
  - quant variant: `normalized = RMSNorm(Σ pre·h_out)`, then MXFP8
- **`y` is unused downstream.** Every output tensor is a fresh `torch.empty` (graph-pool static under capture).
- **Unfused fallback** (eager `forward_normal`, never in replay; V2:1236-1394):
  - `experts()` with `do_finalize=True`
  - `shared.add_(routed)` (MX:487-525)
  - `post_experts_all_reduce`
  - `hc_post` (the next layer then takes the `hc_combine_norm_mxfp8` path)

---------------------------------------------------------------------------------------------
## 3. Communicators

### 3.1 The fused push plane used by `all_reduce_mhc_norm` and `moe_finalize_all_reduce_mhc[_quant]`
Created lazily by `_fused_finalize_all_reduce_comm_world_size()` (MX:534-574). It is reached from `should_use_fuse_finalize_all_reduce`, which is called only in `forward_normal_dual_stream`. It returns None while a stream is capturing.
```python
ca = get_parallel().tp_group.ca_comm                       # CustomAllReduceV2 (default, ENV OPT_USE_CUSTOM_ALL_REDUCE_V2)
fused = CustomAllReduceV2(ca.group, ca.device,             # group = TP cpu_group (parallel_state.py:510-519)
        max_pull_size=0, max_pull_blocks=0,                # push-only: no PullPlane
        max_push_size=4*1024*1024, max_push_blocks=512)
register_comm_cleanup(fused)                               # kernels/ops/communication/mp.py
all_reduce_fusion.register_comm(fused.obj)                 # _COMM_MAP[4] = Communicator (ARF:47-62)
```
- **Inside `CustomAllReduceV2.__init__` / `_init_workspace`** (CA2:101-306):
  - `max_push_size = ceil_align(4 MiB, 1024)` = 4194304 (`FORCE_*_KB` envs unset). `num_push_blocks` = 512.
  - One symmetric allocation per rank via `torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p((total,), [1], uint8, dev, group_name)` + `rendezvous`. `total = 2*4*4 MiB` = 32 MiB, push slots only.
  - `slabs[i] = symm_mem.get_buffer(i, [total], uint8)` (peer VAs). `slabs[rank].zero_()`, then `cuda.synchronize()` and a barrier.
  - `workspaces = [slab[0:total].view(8, 4194304) for slab in slabs]`, i.e. `[2*world_size, slot_bytes]` per rank.
  - `counter = torch.zeros(512, uint32).view(-1,1).view(uint8)` → `[512, 4]` uint8, rank-local.
  - `PushPlane(rank, 4, workspaces=..., counter=..., mc_workspace=multicast_ptr or None)` (`kernels/ops/communication/all_reduce.py:55-82`). Then `obj = Communicator(push=PushPlane, pull=None)`.
  - Also allocated: `graph_params` uint64 `[131072, 4]` and `IPCManager` (pull/graph use only; irrelevant here).
- **Equivalent in our runtime.** Build `sglang.kernels.ops.communication.all_reduce.PushPlane` / `Communicator` directly over our own IPC buffers, then call `all_reduce_fusion.register_comm(comm)`. Requirements:
  - Each rank: one 32 MiB device buffer, zero-filled before first use.
  - `workspaces[i]` = this rank's mapped VA of rank i's buffer, as a uint8 `[8, 4194304]` tensor view.
  - A rank-local zeroed `[512, 4]` uint8 counter.
  - `mc_workspace` may be None.
- **Protocol** (`all_reduce_fusion.cuh:16-28`, 742-777):
  - Phase is `counter & 1`. Producer r writes slot r of every peer. The consumer polls for "no +0.0 word", reduces, then restores the zeros.
  - Grid: `(R + 1 bumper, cluster=5)`. Counter b belongs to row b; the bumper flips counters `[R, 512)`, so the whole array keeps one parity.
  - The attention AR and the MoE finalize share this plane. Every rank must issue the same sequence with the same R.
  - Never touch the plane from another kernel family, except CA-v2 generic push kernels, which are parity-compatible.
- **`slot_bytes` must be ≥ R*5120*2.** 4 MiB is what keeps the plane identical to SGLang's. The value is not baked into the math.

### 3.2 The plain all-reduce (embedding, engram lookup) = TP group `ca_comm`
- Built in `parallel_state.py:510-519`: `CustomAllReduceV2(group=cpu_group, device)`.
- Config for SM10x, world 4 (`configs/custom_all_reduce_v2.py:178-181, 281-289`):
  - graph thresholds (2.25 MB, 2.25 MB, 128 MB); eager (3 MB, 3 MB, 32 MB)
  - `num_push_blocks` = SM count; `num_pull_blocks` = 96
  - `max_push = min(3 MB, 16 MB)` = 3 MiB per slot; the pull buffer is 32 MB
- Our sizes: embedding R*5120*2 = 61440 B; engram R*24*256*2 = 73728 B.
  - `_pick_config` → `ONE_SHOT_PUSH`, with `use_graph=False` and no multicast, in both eager and capture (CA2:335-345).
  - The call: `custom_all_reduce(ca.obj, inp, AllReduceAlgo.ONE_SHOT_PUSH, graph_params=None, use_multicast=False)`, which is `get_all_reduce_module(bf16, 4).all_reduce(comm, inp, "1shot_push", None, False)` (`kernels/ops/communication/all_reduce.py:206-227`). Outplace; returns a new tensor.
- This is a separate plane, with its own counter of `num_sm` entries, separate from 3.1.
- Path: `GroupCoordinator.all_reduce` → `_resolve_outplace_all_reduce_method` = "ca" (`parallel_state.py:770-800, 952-968`), assuming flashinfer AR, mscclpp and the symm-mem pynccl path are off (defaults) (not verified).

---------------------------------------------------------------------------------------------
## 4. Engram application (layers 1 and 14; E:879-925, 667-790)

```python
ids = hash_ids[:, idx]                                     # [R,24] int64, idx = 0 (L1) or 1 (L14)
out = torch.empty(R, 24, 256, bf16)
from sglang.kernels.ops.embeddings.engram_gather import engram_gather
engram_gather(embed.weight.data_ptr(), embed.scale.data_ptr(),   # local shard: fp8 [rows,256], e8m0 [rows,8]
              ids.reshape(-1), out.view(-1, 256), 256, FP8_BLOCK_SIZE,   # 32 (kernels/ops/attention/dsv4/torch_quant.py)
              row_lo=row_start, row_hi=row_start + rows)  # row_start = N*rank//4; out-of-range ids give 0 rows
emb = tensor_model_parallel_all_reduce(out)                # CA-v2 1shot_push, 73728 B
kv = mxfp8_linear(emb.flatten(-2), engram.wkv)             # [R,6144] -> [R,25600] bf16 (ReplicatedLinear fp8 32x32)
from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
h_new = fused_engram_gate(h, kv, engram.q_weight, engram.k_weight, cfg.rms_norm_eps, 1e-6)
    # x [R,4,5120] bf16; q_w/k_w [4,5120] (default dtype -> bf16 (not verified)); returns a new [R,4,5120]
h = torch.where((input_ids == cfg.image_token_id)[:, None, None], h_before, h_new)
```
- Num rows: L1 384006168, L14 384016682 (`dsv4_kernel_path.md`). The host table is off by default.
- **Torch reference for the gate** (E:842-875):
  - `rstd = rsqrt(mean(h²)+eps) · rsqrt(mean(key²)+eps)` per (token, copy)
  - `dot = Σ(h·qw·kw·key) · rstd · 5120^-0.5`
  - `gate = sigmoid(sign(dot)·sqrt(max(|dot|, 1e-6)))`
  - `out = h + gate·value`

---------------------------------------------------------------------------------------------
## 5. Final head (M:4810-4837; CausalLM.forward M:5079-5150; LP)

```python
from sglang.kernels.ops.layernorm.mhc import hc_combine          # mhc.py:2716
pre_hc_head = h.flatten(1)                                     # [R,20480] bf16
y = hc_combine(pre_hc_head.float(), prev_pre, 4, torch.bfloat16)  # fp32 copy in; prev_pre = ffn_pre of layer 39
y = sgl_kernel.rmsnorm(y, model.norm.weight, cfg.rms_norm_eps)  # RMSNorm.forward_cuda, layernorm.py:612
# logits_processor(input_ids, y, lm_head, fb, aux, hidden_states_before_norm=None)   (M:5133-5142)
logits = torch.matmul(y.to(W.dtype), W.T)                       # W = lm_head.weight bf16 [32320,5120] -> bf16 [R,32320]
                                                               # (LP:1004-1007; use_fp32_lm_head False)
logits = MultimemAllGatherer(logits)                           # LP:482-487, 913-925; triton_symm_mem_ag.py:449-560
    # multimem path when the symm state was built (first EAGER call) and multicast exists,
    # else tensor_model_parallel_all_gather(logits, dim=-1). Gives [R,129280] bf16 in rank-major
    # vocab order. Exact either way.
logits = logits[:, :129280]; next_token_logits = logits.float()  # LP:1139-1159 (graph: copy_ into fp32 buffer)
hidden_states_out = torch.cat(aux, dim=-1)                     # [R,15360] bf16 (aux_hidden_states.py:69-74)
```
- `lm_head` is `ParallelLMHead`, or `embed_tokens` if tied (M:4886-4895). There is no logit_scale or softcap (not verified).
- **Logit precision:** logits are rounded to bf16 before `.float()`.

---------------------------------------------------------------------------------------------
## 6. Special cases and eager-vs-graph differences

**Layer 0**
- Attention input is `rmsnorm(h[:,0])`. There is no hc_combine because the embedding copies are identical, and no precomputed MXFP8.
- `next_norm` is None (layer 1 is engram), so the FFN epilogue is `moe_finalize_all_reduce_mhc`, with no norm and no quant.

**Engram layers 1 and 14**
- Engram is applied to the residual before the attention half.
- Attention input is `hc_combine_norm_mxfp8(h, prev_pre, ...)`.
- Layers 0 and 13 emit no `next_input`. That is consistent: engram changes h anyway.

**Layer 39**
- `next_norm` is None, so the epilogue is `moe_finalize_all_reduce_mhc`. Its `ffn_pre` feeds the head `hc_combine`.

**Comm registration is lazy.** The two eager warmups in `full_cuda_graph_backend.capture_one` (lines 137-151) run under `model_capture_mode()` with no stream capturing. That executes `forward_normal_dual_stream` eagerly, and the probe registers the fused comm at the first layer-0 MoE.
- Consequences, in the very first warmup:
  - Layer 0's attention AR is unfused: `tensor_model_parallel_all_reduce`, Triton `mhc_post_split_h`, Triton `hc_combine_norm`.
  - Every later sublayer is fused.
- All captured graphs and replays are fully fused.
- Forwards outside capture mode (`EagerRunner` → `forward_normal`) never call the probe. In them:
  - the MoE is always unfused: full finalize, `shared.add_`, CA all-reduce, `hc_post`
  - the next layer then uses `hc_combine_norm_mxfp8`
  - the attention AR is fused only once the comm already exists
- The header claims these unfused vs fused results are bit-identical; this is unverified (not verified).
- **Our runtime:** create and register the fused Communicator before the first forward. Always take the fused path.

**Other lazy or one-time state**
- **`MultimemAllGatherer` state:** built on the first eager call; it cannot be built under capture.
- **`_identity_routing(R)`:** cached tensors for the attention AR.
- **flashinfer autotune cache:** filled during warmup by `maybe_flashinfer_autotune_speculative_draft`.
- **Custom-op JIT modules:** `cache_once`, compiled on first call.
- **CA-v2 graph registration** of pull inputs happens after capture. It is irrelevant: our sizes use push only.

**Capture-only stream variants (same kernels, single-stream safe)**
- Routed MXFP8 quant on `moe_routed_quant_stream` (event-joined in apply).
- Shared expert on `alt_streams[0]`.
- Stats on `hc_stats_stream`. Note: verify uses the stats stream even when eager.
- `forward_normal_dual_stream` vs `forward_normal` changes the kernels (fused vs unfused finalize), not just the streams.

**PDL**
- `trtllm` MoE: `enable_pdl=True`.
- The fused finalize/AR JIT is built with `is_arch_support_pdl()`.
- `moe_fused_gate`: no PDL on SM103.
- PDL changes only overlap, not math.

---------------------------------------------------------------------------------------------
## 7. Per-layer op list (R=6, layer i in 2..12, 15..38; single stream)
1. **Attention half** (`dsv4_kernel_path.md` sec. 1.2): `x`, `x_quant` from `precomputed_attn` → wqkv_a … wo_b (partial `o`).
2. **Attention stats:** `hc_mix_stats_sinkhorn(h_in)`.
3. **Attention AR:** `all_reduce_mhc_norm(o, h_in, post, comb, pre, post_attention_layernorm.w)`, giving `h_mid` and `x_ffn`.
4. **Router:** `tiny_gemm_bf16(x_ffn, gate.w)`, then `moe_fused_gate`.
5. **Routed experts:** `mxfp8_quantize(x_ffn, linear)`, then `trtllm_fp4_block_scale_routed_moe(do_finalize=False)`.
6. **Shared expert:** `mxfp8_quantize` → `mm_mxfp8(gate_up)` → `silu_and_mul_clamp` → `mxfp8_quantize` → `mm_mxfp8(down)`.
7. **FFN stats:** `hc_mix_stats_sinkhorn(h_mid)`.
8. **FFN epilogue:** `moe_finalize_all_reduce_mhc_quant(...)`, giving `h_out`, plus the next layer's `(normalized, q, sf)`.

## Open questions
- Exact `rms_norm_eps` and `swiglu_limit` from the ckpt config (code default 1e-6 vs the notes' 1e-20).
- flashinfer version: does `expert_weights` come back bf16 or fp32? This picks the finalize JIT template variant.
- flashinfer trtllm MoE and `mm_mxfp8` tactic choice: `mm_mxfp8` is pinned (`autotune(False)`). The MoE tactic comes from the autotune cache keyed by `tune_max_num_tokens=8`, so we need the same tactic for bit-exactness.
- Are the TP `ca_comm` and the fused plane both `CustomAllReduceV2` on the target box (NVLink full mesh check)? And is the flashinfer AR (`_fi_workspace_hint`) None?
- Multimem all-gather vs NCCL for the logits: either is exact; we only need concatenation order.
