# DSpark draft side + accept/commit, CUDA-graph mode (SGLang v0.5.21, DSV4.1-Flash)

Scope: bs=1, greedy, TP=4, gamma=5 (draft 5 rows, verify 6 rows), SM100/SM103, default env.
Default graph path = draft decode graph (TARGET_VERIFY bucket, 5 tokens) with folded greedy
proposal hook + target verify graph with `DsparkVerifyEpilogue._static_epilogue` tail hook.
Companion notes: `dspark_semantics.md` (round math), `dsv4_kernel_path.md` (target kernels, KV
layout, all-reduce). Everything here is source-read, not traced.

Prefixes: `S`=`.../python/sglang/srt`, `K`=`.../python/sglang/kernels`,
`DM`=`S/models/deepseek_v4_dspark.py`, `M`=`S/models/deepseek_v4.py`, `V2`=`S/models/deepseek_v2.py`,
`B`=`S/layers/attention/deepseek_v4_backend.py`, `SD`=`S/speculative/dspark_components`,
`KD`=`K/ops/speculative/dspark`.

Shapes per rank: H=5120, hc=4, heads 64/4=16 local (padded to 64 for the kernel), head_dim 512,
rope 64, q_lora 1280, o_groups 2 local x o_lora 1024, vocab 129280 -> V_loc=32320, markov rank 256.
Draft config = target config with `n_routed_experts=dspark_n_routed_experts` (128),
`num_experts_per_tok=dspark_num_experts_per_tok` (3), `vision_n_layers=0` (`DM:593-606`).
Draft stage s has `layer_id=s` (0,1,2) in the *draft* KV pool (`DM:867-883`).

Env defaults that select this path (`S/environ.py:538-553,1383,1393`): `SGLANG_DSPARK_FAST_KERNEL=1`,
`FP32_LM_HEAD=0`, `FOLDED_SAMPLING=AUTO`, `FOLDED_PROPOSAL=1`, `EMBED_IN_GRAPH=1`,
`OPT_MARKOV_W2_BF16=1`, `OPT_MARKOV_W2_TP_SHARD=1`, `NVLINK_VOCAB_GATHER=1`, `ENABLE_MULTI_STREAM=1`,
`SGLANG_RAGGED_VERIFY_MODE="static"`, `SGLANG_SPEC_TP_SYNC="all"`.

----------------------------------------------------------------------------------------------
## 0. Round driver (host order, `SD/dspark_worker_v2.py:734-984`)

```python
# state on device: L (seq_lens [1] i64), bonus [1] i64, req slot r, engram history
vw = alloc_verify_window(...)                       # SD/dspark_planner.py:822-848
#   positions_2d = L + arange(6)            [1,6] i64
#   verify_cache_loc = req_to_token[r, L:L+6]  [6] (assign_extend_cache_locs_func, Triton)
# ---- draft graph replay (static inputs, SD/dspark_draft.py:357-473) ----
draft_block_ids = [bonus, 128799, 128799, 128799, 128799]     # [1,5] i64 persistent buf, col0 copy_
fb_d = ForwardBatch(TARGET_VERIFY, bs=1, input_ids=draft_block_ids.flatten(),   # [5]
                    seq_lens=L, positions=positions_2d[:, :5].reshape(-1),     # L..L+4
                    out_cache_loc=verify_cache_loc_2d[:, :5].reshape(-1),      # [5]
                    req_pool_indices=[r], spec_info.draft_token_num=5)
replay -> draft_sampler.out[:5]  (i64 draft tokens d0..d4)
# ---- target verify graph replay ----
verify_ids_2d = cat([draft_block_ids[:, :1], d[None]], 1)      # [1,6] (:822-826)
epilogue.begin_static_step(bs=1, armed=fold_eligible=True)   # host: verify_lens_buf[:1]=6, inject_gate=1
replay target verify (ids6, L+[0..5], verify_cache_loc) + tail hook _static_epilogue (section 3)
acc = epilogue.read_accept(1)        # correct_len, bonus, commit_lens, new_seq_lens, out_tokens
engram commit (section 4); no host-side commit_hidden (folded_commit=True, :940-952)
next: bonus <- acc.bonus ; L <- acc.new_seq_lens ; emit acc.out_tokens[0, :commit_len]
```
`fold_eligible` (:828-840): epilogue exists (dsv41 & static & MoE draft & no DP-attn & pp=1, :317-355)
and the proposal was folded and greedy, no grammar/penalties, SIMULATE_ACC_LEN<=0.
`folded_accept = fold_eligible and can_run_cuda_graph` (:889-893). Otherwise the eager fallback runs
the same kernels outside the graph (`SD/dspark_verify.py:138-206,354-396`).

----------------------------------------------------------------------------------------------
## 1. Draft model forward (inside the draft graph)

### 1.0 Embedding + hc expand (`DM:978-1009`)
```python
x = target.embed_tokens(input_ids)       # VocabParallelEmbedding (shared via attach_shared_modules, DM:924-930)
#   masked local gather (get_masked_input_and_mask + quant_method.embedding) -> zero out-of-shard rows
#   -> tensor_model_parallel_all_reduce   (S/layers/vocab_parallel_embedding.py:560-588)   [5,5120] bf16
x = x.unsqueeze(1).repeat(1, 4, 1)       # [5,4,5120] bf16
pre = None
for s in 0..2: x, pre = stages[s](positions, x, fb_d, pre)
from sglang.kernels.ops.layernorm.mhc import hc_combine
x = hc_combine(x.flatten(1).float(), pre, 4, torch.bfloat16)  # fp32 copy [5,20480] -> bf16 [5,5120]  (DM:1004-1007)
return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)
```

### 1.1 One stage = `DSparkV4Stage._forward_hc_pre_from_prev` (`DM:730-770`)
Note: this is the stage's own loop, NOT `DeepseekV4DecoderLayer.forward_hc_pre_from_prev`; no
MhcPostFusion, no fused AR+mhc kernels, no precomputed MXFP8 inputs.
```python
residual = h                                            # [5,4,5120] bf16
# A1 attention input (M:3192-3277 _hc_combine, no `quantized` list passed):
if prev_pre is None:   # stage 0
    x = input_layernorm(h[:, 0, :].contiguous())        # RMSNorm.forward_cuda -> sgl rmsnorm, eps=rms_norm_eps
else:                  # stages 1,2: Blackwell, m=5<=96, bf16
    from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm
    x = hc_combine_norm(h.flatten(1), prev_pre, input_layernorm.weight, input_layernorm.variance_epsilon)
x = self_attn(positions, x, fb_d)                        # section 1.2, returns all-reduced [5,5120] bf16
from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn
attn_pre, attn_post, attn_comb = hc_mix_stats_sinkhorn(h.flatten(1), hc_attn_fn, hc_attn_scale,
        hc_attn_base, 4, hc_sinkhorn_iters, rms_norm_eps, hc_eps)   # M:3279-3389; fp32 [5,4],[5,4],[5,4,4]
from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
h = mhc_post_split_h(x, residual, attn_post, attn_comb)  # M:2922-2960 (Blackwell, <=384 rows)
residual = h
x = hc_combine_norm(h.flatten(1), attn_pre, post_attention_layernorm.weight, eps)  # [5,5120] bf16
x = moe(x)                                               # section 1.3 (DM:772-778 -> M:3749-3870)
ffn_pre, ffn_post, ffn_comb = hc_mix_stats_sinkhorn(h.flatten(1), hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        4, iters, rms_norm_eps, hc_eps)
h = mhc_post_split_h(x, residual, ffn_post, ffn_comb)
return h, ffn_pre
```
Stage-0 `prev_pre=None`: SGLang does NOT compute an identity mix; it RMS-norms copy 0 directly
(`M:3226-3227`). Bit-equal to any convex mix only if the mix is exactly 1.0 on copy 0; reproduce
the `x[:,0,:]` form. Stats are computed on `hc_stats_stream` (target-verify mode, `M:3414-3444`) and
joined before `hc_post`; single-stream order is equivalent.

### 1.2 `DSparkAttention.forward` (`DM:252-367`), compress_ratio=0, fuse_wqa_wkv=False
RoPE table: `freqs_cis = precompute_freqs_cis(dim=64, seqlen=max_pos, original_seq_len=0,
base=rope_theta(10000), factor=1)` (unscaled; `DM:119`, `M:916-946` logic).
```python
# KV first (alt_streams[0] in capture, joined before attention, DM:281-305)
kv, _ = wkv(x)          # ReplicatedLinear 5120->512 fp8 32x32 -> MXFP8 cute-dsl: flashinfer_mxfp8_quantize
                        #   + mm_mxfp8 (S/layers/quantization/fp8.py:1165-1218). [5,512] bf16
pool.set_swa_key_buffer_radix_fused_norm_rope(           # S/mem_cache/deepseek_v4_memory_pool.py:1984-2022
    layer_id=s, swa_loc=attn_backend.get_swa_out_cache_loc(fb_d),  # int32 [5] = full_to_swa[out_cache_loc]
    kv=kv, kv_weight=kv_norm.weight, eps=rms_norm_eps, freqs_cis=freqs_cis, positions=positions)
#  -> K/ops/attention/dsv4/elementwise.py:293 fused_k_norm_rope_flashmla(kv, kv_weight, eps, freqs_cis,
#     positions, out_loc=swa_loc, kvcache=pool.get_swa_raw_buffer(s), page_size=swa_page_size,
#     layout=V4)   JIT main_norm_rope.cuh: RMSNorm fp32 + RoPE(last 64) + fp8 quant, skips out_loc<0
# Q (main stream)
q_padded = x.new_empty(5, 64, 512)          # UNINITIALIZED pad heads (DM:276-279); q_out = q_padded[:, :16]
q, _ = wq_a(x)                              # ReplicatedLinear 5120->1280, MXFP8 cute-dsl (quantize inside)
q = q_norm(q)                               # RMSNorm(1280) sgl rmsnorm, eps
q, _ = wq_b(q)                              # ColumnParallel 1280->16*512 MXFP8 cute-dsl -> [5,8192]
q = q.view(5, 16, 512)
from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
fused_rope_inplace(q[..., -64:], None, freqs_cis, positions=positions)   # q_head_norm=False (DM:195-210)
q_out.copy_(q); q = q_padded                                              # [5,64,512]
attn_sink = _local_attn_sink()              # fp32 [64]: this rank's 16 sinks, zero pad (M:983-1006)
o = attn_backend.forward(q=q, k=kv, v=kv, layer=self.attn, forward_batch=fb_d,
                         compress_ratio=0, attn_sink=attn_sink, save_kv_cache=False)
#  B:3273-3445: no store (save_kv_cache=False); swa_k_cache = pool SWA buf viewed (pages,256,1,584);
#  q.unsqueeze(1) -> [5,1,64,512]; indices.unsqueeze(1) -> [5,1,192]
#  is_dsv41 & sm100 & can_use_swapab_attention (<=8 rows, 16 heads, scale 512^-0.5) & target_verify:
from sglang.kernels.ops.attention.dsv4.decode_attention_sm100 import swapab_attention
o = swapab_attention(q[..., :16, :], swa_k_cache, swa_page_indices, swa_topk_lengths, attn_sink,
                     None, None, None)                            # B:3413-3442
o = o[:, :16, :]                                                  # bf16 [5,16,512] (view)
fused_rope_inplace(o[..., -64:], None, freqs_cis, positions=positions, inverse=True)   # DM:325-328
o = o.view(5, 2, 4096)                                            # strides (32768,4096,1)
from sglang.kernels.ops.gemm.dsv4_wo_a import wo_a_bf16_small_batch
o = wo_a_bf16_small_batch(o, wo_a.weight.view(2, 1024, 4096))     # M:454-529 fast path: dsv41,
#   is_target_verify & 2<=T<=8 & Blackwell; wo_a bf16 = ckpt fp8 dequantized at load (DM:1074)
out, _ = wo_b(o.reshape(5, 2048))   # RowParallel 2048->5120 MXFP8 cute-dsl + tensor_model_parallel_all_reduce
                                    # (reduce_results=True; CustomAllReduceV2 1-shot push) -> [5,5120] bf16
```
Differences vs target MQALayer: no fused wqkv_a, no rmsnorm_mxfp8, no q_rope_store, no
fused_rope_wo_a, no all_reduce_mhc_norm; separate inverse-RoPE kernel then small-batch wo_a.

### 1.3 Draft attention index metadata (graph mode)
Out-of-graph (`B:2201-2233` `init_forward_metadata_out_graph`, TARGET_VERIFY & is_dspark_draft):
`init_forward_metadata_dspark_draft_block(... block_size=5, dspark_swa_buffers=captured storage)`
-> `init_forward_metadata_prefill(need_compress=False, dspark_block_size=5)` (`B:1766-1802`). Only
storage is reused; inside the graph `init_forward_metadata_in_graph` rebuilds from live buffers
(`B:2061-2111`), which is all attention reads:
```python
swa_out_cache_loc = pool.translate_loc_from_full_to_swa(out_cache_loc).to(int32)   # [5] (B:2071-2079)
from sglang.kernels.ops.speculative.dspark.dspark_attn_metadata import (
    BuildBlockSeqLensCausal, ComputeDsparkWindowGather, BuildDsparkSwaPageIndices)
slc = BuildBlockSeqLensCausal.execute(seq_lens=fb_d.seq_lens, block_size=5, device=dev)  # int32 [L+1..L+5]
rp  = fb_d.req_pool_indices.repeat_interleave(5)
g = ComputeDsparkWindowGather.execute(seq_lens_casual=slc, req_pool_indices_repeated=rp,
                                      block_size=5, swa_window=128)          # Triton _window_gather_kernel
#   prefix = slc[0]-1 = L; context_lens = min(L,128) int32 [1]; offsets = clamp(L-128+arange(128),0) i64 [1,128];
#   invalid = (L-128+arange(128)) < 0
swa_page_indices, swa_topk_lengths = BuildDsparkSwaPageIndices.execute(
    req_to_token=backend.req_to_token, full_to_swa_mapping=pool.full_to_swa_index_mapping,
    req_pool_indices_per_request=g.req_pool_indices_per_request, offsets=g.offsets, invalid=g.invalid,
    out_loc=out_cache_loc[:5], context_lens=g.context_lens, block_size=5, swa_window=128,
    page_index_aligned_size=64)                                             # B:3973-4000; KD/dspark_attn_metadata.py:320-411
# row q (all 5 identical): width 192 = ceil_align(128+5,64), int32
#   [0, cl)        : full_to_swa[req_to_token[r, L-cl+k]]   (positions L-cl .. L-1, oldest first)
#   [cl, cl+5)     : full_to_swa[out_cache_loc[k-cl]]       (block rows L..L+4)
#   [cl+5, 192)    : -1
# swa_topk_lengths = cl+5 for every row  -> block is NON-causal (all 5 block keys visible to all 5 queries)
```
`swa_page_indices`/`lengths` from the out-of-graph prefill builder are overwritten; ignore them.
`full_to_swa_index_mapping` is the DRAFT pool's mapping (separate allocator view from the target's).

### 1.4 MoE (`DM:772-778` -> `M:3749-3870` -> `V2.DeepseekV2MoE.forward`, `V2:916-975`)
In capture: `alt_stream` set, `num_fused_shared_experts==0` -> `forward_normal_dual_stream` (`V2:977-1235`).
Same kernel family as target (fp4 experts via `Mxfp4FlashinferTrtllmMoEMethod`), but: 128 experts,
top-3, NO VL bias (`vision_n_layers=0` -> `vl_correction_bias=False`, `M:2645-2646`; ckpt
`.gate.bias_vl` dropped `DM:1198-1199`), no hash routing, input_ids=None.
```python
logits = gate(x)              # MoEGate bf16 [128,5120]: tiny_gemm_bf16(x, W, out_dtype=fp32, max_m=16)
                              #   if can_use_tiny_gemm(128,5120) else linear_bf16_fp32 (V2:518-557)  -> fp32 [5,128]
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate     # via TopK -> biased_topk (topk.py:1450-1478)
w, ids = moe_fused_gate(logits, gate.e_score_correction_bias, topk=3, scoring_func="sqrtsoftplus",
        num_fused_shared_experts=0, renormalize=norm_topk_prob, routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=experts.should_fuse_routed_scaling_factor_in_topk,  # True
        num_token_non_padded=fb_d.moe_num_token_non_padded(),   # int32 [1] = 5
        packed_out=<int32 [5,3] if _fused_gate_emits_packed_ids>, sqrtsoftplus_log1p=True)
x_q, x_sf = experts.quant_method.quantize_routed_input(x, 5120)   # routed_quant_stream: flashinfer_mxfp8_quantize(
              #   x, False, alignment=5120, backend=cute-dsl); sf viewed [5,160]  (mxfp4...:329-344)
deferred = experts.forward_deferred_finalize(x, topk_out, pre_quant_input=...)  # trtllm_fp4_block_scale_routed_moe,
              #   do_finalize=False (same args as target F4, dsv4_kernel_path.md section 1.3)
shared = _forward_shared_experts(x)      # alt_stream: gate_up MXFP8, silu_and_mul_clamp(10), down MXFP8
from sglang.kernels.ops.communication.all_reduce_fusion import moe_finalize_all_reduce
y = moe_finalize_all_reduce(deferred.gemm2_out, deferred.expanded_idx_to_permuted_idx,
        deferred.expert_weights, deferred.top_k, shared, world_size=4, hidden_dim=5120,
        prefetch_metadata=False)          # V2:1188-1198 (no mhc fusion context in the draft stage)
```
`use_fused_finalize_all_reduce` gate (`V2:1056-1066`, `mxfp4...:571-600`): tp=4, rows<=384, the
fused-finalize comm registered (lazy, by an eager MoE probe) — else unfused finalize + `post_experts_all_reduce`.

----------------------------------------------------------------------------------------------
## 2. Draft head in the graph (folded greedy proposal)

Hook: `make_draft_sampler_capture_hook` -> `draft_sampler(out.hidden_states, fb_d.input_ids)`
(`S/speculative/draft_worker_common.py:141-152`, registered `SD/dspark_worker_v2.py:493-500`).
`folded_sampling=False` because `markov_head.supports_sharded_greedy` (dsv41 & tp_shard & bf16 w2,
`DM:511-515`; `SD/dspark_draft_sampler.py:198-200`). Path `DsparkDraftSampler.__call__` (`:110-176`):
```python
hidden = out.hidden_states                     # [5,5120] bf16 (already hc-collapsed)
h = stages[2].norm(hidden)                     # RMSNorm eps=rms_norm_eps (DM:1035-1036)
base = torch.matmul(h.to(W.dtype), W.T)        # W = target lm_head.weight shard [32320,5120] bf16
                                               # project_through_lm_head (S/models/dspark.py:41-48); no gather
base = base.view(1, 5, 32320)                  # bf16 logits (rounding point #1)
anchor = input_ids.view(1, 5)[:, 0]            # = bonus
# DSparkV4MarkovHead.sample_block_greedy_fused (DM:517-540)
W2 = markov_w2.weight[v0:v1]                   # bf16 [32320,256], v0 = rank*32320
prev = anchor.long()
for k in range(5):
    lat  = markov_w1(prev)                     # VocabParallelEmbedding(enable_tp=False) [1,256] bf16
    bias = F.linear(lat.to(bf16), W2)          # cuBLAS bf16 [1,32320] (rounding point #2)
    from sglang.kernels.ops.speculative.dspark.sharded_greedy import sharded_greedy_step
    prev = sharded_greedy_step(bias, base[:, k], group=tp_group, vocab_start=v0,
                               gather=vocab_gather.gather_stacked)   # i64 [1]
    tokens.append(prev)
draft_sampler.out[:5].copy_(torch.stack(tokens, 1).reshape(-1))      # i64 [5]
```
`sharded_greedy_step` (`KD/sharded_greedy.py:64-109`):
```python
parts = cdiv(32320, 4096) = 8
partial = empty([1, 8, 2], fp32)
_sharded_greedy_partial_kernel[(1, 8)](bias, base_k, partial, bias.stride(0), base_k.stride(0),
    WIDTH=32320, OFFSET=v0, PARTS=8, BLOCK=4096, num_warps=4)
#   value = fp32(base) + fp32(bias); per 4096-block: max (NaN wins), idx = min global idx among maxima;
#   stores (max, bitcast<float>(idx int32))
gathered = vocab_gather.gather_stacked(partial.view(1, 16))   # [4,16] fp32, rank-major
_sharded_greedy_finish_kernel[(1,)](gathered, out_i64, BS=1, PARTS=8, WORLD=4, BLOCK=32, num_warps=4)
#   idx &= 0x7fffffff (Lamport -0 sentinel), global max over 32 (rank,part) entries, ties -> lowest idx
```
Cross-rank collective: `make_vocab_gather(tp_group, local_width=32320, dtype=fp32, prefer_nvlink=True)`
(`DM:448-453`; `S/distributed/device_communicators/vocab_gather.py:198-226`) -> `NVLinkVocabGather`
when the custom-AR has a multicast plane; `gather_stacked` = `nvlink_comm.all_gather_push(comm, local,
out[4,16])` (64 B/rank, `:126-147`); fallback NCCL `group.all_gather(local, dim=0)`. Payload is
exact (fp32 values + int bits), so transport choice does not change the result.
Tie rule: lowest GLOBAL vocab index; NaN-first like torch. No SpecTpSync broadcast on this path.
Base-logit and markov-bias bf16 rounding happen before the fp32 add; ds_inference reference differs.
Confidence: none (static mode, `confidence_out=None`).

----------------------------------------------------------------------------------------------
## 3. Verify epilogue in the target verify graph (`SD/dspark_verify.py:532-812`)

Hook `capture_hook` (`:576-598`): target runner, TARGET_VERIFY, not ragged -> `_static_epilogue`.
Inputs from the verify graph: `out.next_token_logits` = all-gathered target logits fp32 [6,129280]
(logits processor gathers then `.float()`, `dsv4_kernel_path.md` 1.5), `out.hidden_states` = aux
`cat([h37.mean(1), h38.mean(1), h39.mean(1)], -1)` bf16 [6,15360] (`M:4472-4477`,
`S/layers/aux_hidden_states.py:69-74`), `fb.input_ids` [6] = verify_ids, `fb.seq_lens`=[L],
`fb.positions`=L+[0..5], `fb.out_cache_loc` [6].
```python
cand = fb.input_ids.view(1, 6)
# _accept (:743-775) -> accept_greedy_triton(candidates=cand, target_logits=logits, verify_num_draft_tokens=6,
#                                           cutoff_verify_lens=None, fused_argmax=True)  KD/dspark_accept.py:691-713
from sglang.kernels.ops.speculative.row_argmax import row_argmax
t = row_argmax(logits)        # fp32, rows<=64: _argmax_partial_kernel[(6,64)](BLOCK=2048, num_warps=8)
                              # + _argmax_final_kernel[(6,)](SPLITS=64); ties -> lowest index  (row_argmax.py:90-113)
t = t.view(1, 6)
correct_len, bonus = compute_dflash_correct_drafts_and_bonus(candidates=cand, target_predict=t)
#   S/speculative/dflash_utils.py:892-940 Triton _fused_correct_drafts_and_bonus_kernel[(1,)]:
#   correct_len = #leading k in 0..4 with cand[k+1]==t[k] (int32); bonus = t[correct_len] (i64)
cap_trim_lens = zeros_like(correct_len)
tp_sync.sync(DSPARK_ACCEPT_GRAPH, correct_len/bonus/cap_trim_lens)   # SPEC_TP_SYNC=all ->
#   3x tp_group.broadcast(src=0) in place (pynccl, captured)  (S/speculative/spec_tp_sync.py:116-119)
fin = finalize_accept_lens_triton(correct_len=correct_len, cap_trim_lens=cap_trim_lens, prefix_lens=fb.seq_lens[:1])
#   commit_lens = correct_len+1 (int32), new_seq_lens = L + commit (i64)   (KD/dspark_accept.py:773-822)
out_tokens = BuildOutTokens.execute(draft_tokens=cand[:, 1:].contiguous(), correct_len=correct_len,
             bonus=bonus, verify_num_draft_tokens=6, gamma=5)
#   Triton _build_out_tokens_kernel: out[k] = bonus if k==cl else (d[k] if k<5 else 0)  (verify_window.py:867-911)
correct_len_buf[:1] <- correct_len; bonus_buf <- bonus; cap_trim_lens_buf <- 0;
commit_lens_buf <- fin.commit_lens; new_seq_lens_buf <- fin.new_seq_lens; out_tokens_buf[:1] <- out_tokens
# commit (folds_commit: draft pool has set_swa_key_buffer_radix_fused_norm_rope)
g = torch.minimum(commit_lens, verify_lens_buf[:1].to(int32)) * inject_gate_buf   # = commit_lens when armed
kv_injector.inject_target_hidden(target_hidden=out.hidden_states, cache_loc=fb.out_cache_loc,
    cache_loc_2d=fb.out_cache_loc.view(1, 6), positions=fb.positions, commit_lens=g, state_slot=None)
```
Note the argmax is over the full gathered vocab (logits all-gathered first by the target logits
processor), not shard-wise.

### 3.1 Commit KV injection (`SD/dspark_kv_inject.py:35-160`, `DM:932-976`)
```python
# _inject_mla, CUDA contiguous path (:124-141)
from sglang.kernels.ops.speculative.dspark.commit_swa import committed_swa_locations
swa_loc = committed_swa_locations(cache_loc_i64[6], draft_pool.full_to_swa_index_mapping, g_int32[1], 6)
#   Triton [(1,)]: swa_loc[j] = full_to_swa[cache_loc[j]] if j < commit_len else -1   int32 [6]
# DeepseekV4ForCausalLMDSpark.write_target_hidden_kv(main_hidden=aux[6,15360], swa_loc, positions, pool)
mp, _ = stages[0].main_proj(aux)      # ReplicatedLinear 15360->5120, fp8 32x32 -> MXFP8 cute-dsl
                                      #   (flashinfer_mxfp8_quantize + mm_mxfp8) -> [6,5120] bf16
main_x = stages[0].main_norm(mp)      # RMSNorm(5120) sgl rmsnorm, eps=rms_norm_eps
from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj
kvs = CommitKvProj.execute(main_x=main_x, wkv_linears=[st.self_attn.wkv for st in stages],
                           allow_strided_output=True)   # Blackwell, no unified_kv, not uniform_fp8
#   commit_kv_proj_fused (KD/dspark_draft_model.py:429-461): stacked weight cat(wkv0,wkv1,wkv2) [1536,5120] e4m3
#   + cat of the three 128x4-swizzled e8m0 scales (512 rows each, 128-aligned, :516-541);
#   kv_all = wkv0.quant_method.w8a8_mxfp8_linear(input=main_x, weight=W_stk, weight_scale=S_stk,
#                                                input_scale=None, bias=None)      # ONE GEMM, [6,1536] bf16
#   kvs = kv_all.split(512, -1)                  # 3 strided views [6,512] (row stride 1536)
for s in 0..2:
    pool.set_swa_key_buffer_radix_fused_norm_rope(layer_id=s, swa_loc=swa_loc.to(int32), kv=kvs[s],
        kv_weight=stages[s].self_attn.kv_norm.weight, eps=stages[s].self_attn.eps,
        freqs_cis=stages[s].self_attn.freqs_cis, positions=positions)   # fused_k_norm_rope_flashmla
#   rows with swa_loc == -1 are skipped by the kernel (main_norm_rope.cuh:362-365)
```
Rows j < commit_len (positions L..L+commit_len-1 = old anchor + accepted drafts) get target-hidden
KV; the 5 noise-block rows written by the draft at positions L..L+4 are overwritten for j<commit_len;
the rest are stale but never read (next window ends at new L-1). The new bonus (position new L) is
never injected; it is next round's block row 0.

----------------------------------------------------------------------------------------------
## 4. Between rounds, engram, prefill

### 4.1 Device-side tail (what a single-stream runtime must update after the verify graph)
```python
L_new  = new_seq_lens_buf[0]          # = L + commit_len
bonus  = bonus_buf[0]                 # next anchor; draft_block_ids[0,0] <- bonus
emit   = out_tokens_buf[0, :commit_len]
# engram history (outside the graph in SGLang, SD/dspark_worker_v2.py:905-909 -> S/layers/engram.py:447-458)
from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history
engram_commit_history(history, verify_ids_2d, req_pool_indices, commit_lens)
#   history int32 [slots+1, 3]; verify_ids_2d i64 [1,6]; commit_lens int32 [1]
#   history[r] = cat(history[r], verify_ids)[commit_len : commit_len+3]   (anchor+accepted, not bonus)
# next round inputs:
positions_2d     = L_new + arange(6)
verify_cache_loc = req_to_token[r, L_new : L_new+6]    # must be allocated before the round
draft seq_lens = L_new ; target verify seq_lens = L_new
```
No rollback anywhere: target KV/SWA/compressor/indexer rows and draft SWA rows at positions >= L_new
are simply rewritten next round (see `dspark_semantics.md` section 2). Draft graph metadata reads only
`seq_lens`, `req_pool_indices`, `out_cache_loc`, `positions`, `input_ids` and `req_to_token` /
`full_to_swa` on device, so no host sync is needed between rounds except output streaming.

### 4.2 Prefill (`SD/dspark_worker_v2.py:580-684`)
```python
target extend over prompt 0..P-1 (CaptureHiddenMode.FULL); next_token = greedy argmax of last row
tp_sync.sync(DSPARK_TARGET, next_token)             # broadcast from rank 0
positions = compute_position(prefill_backend, prefix_lens=[0], extend_lens=[P], P)   # 0..P-1
idx = logits_output.hidden_states_token_indices      # V4.1 late-layer tail: last min(P,128) rows
                                                     # (B:1511-1530 tail_len=SWA_WINDOW; M:5120-5145)
cache_loc = out_cache_loc[idx]; positions = positions[idx]
kv_injector.inject_target_hidden(target_hidden=aux_tail[n,15360], cache_loc=cache_loc,
                                 positions=positions)   # commit_lens=None, cache_loc_2d=None
#   _inject_mla else-branch: swa_loc = draft_pool.translate_loc_from_full_to_swa(cache_loc).to(int32)
#   (no gating) -> write_target_hidden_kv (same main_proj/main_norm/stacked wkv/fused store as 3.1)
draft_input = (bonus=next_token, new_seq_lens=P)       # no draft forward at prefill
```

----------------------------------------------------------------------------------------------
## 5. Kernel sequence per round (draft graph, then verify graph tail) — checklist
Draft graph (bs=1, 5 rows): swa_out_cache_loc translate; BuildBlockSeqLensCausal;
ComputeDsparkWindowGather; BuildDsparkSwaPageIndices; embed gather + AR;
x3 stages { [rmsnorm | hc_combine_norm]; wkv MXFP8 (quant+GEMM); fused_k_norm_rope_flashmla;
wq_a (quant+GEMM); rmsnorm; wq_b (quant+GEMM); fused_rope_inplace; copy into q_padded;
swapab_attention (gluon partial + combine); fused_rope_inplace(inverse); wo_a_bf16_small_batch;
wo_b (quant+GEMM); all-reduce; hc_mix_stats_sinkhorn; mhc_post_split_h; hc_combine_norm; router GEMM;
moe_fused_gate; routed mxfp8 quant; trtllm fp4 routed MoE; shared gate_up/silu_clamp/down;
moe_finalize_all_reduce; hc_mix_stats_sinkhorn; mhc_post_split_h };
`.float()` copy; hc_combine; rmsnorm; lm_head matmul; x5 { markov_w1 embedding; bf16 GEMV;
partial argmax; all_gather_push; finish argmax }; copy to out.
Verify tail: row_argmax (2 kernels); correct/bonus kernel; 3 NCCL broadcasts; finalize; out tokens;
buffer copies; min*gate; committed_swa_locations; main_proj (quant+GEMM); rmsnorm; stacked wkv
(quant+GEMM); 3x fused_k_norm_rope_flashmla. Host after: engram_commit_history.

----------------------------------------------------------------------------------------------
## Open questions
1. Draft config values not verified from config.json here: `dspark_num_experts_per_tok`(=3?),
   `moe_intermediate_size`, `routed_scaling_factor`, `norm_topk_prob`, `n_shared_experts` for stages.
2. Router GEMM kernel: depends on `can_use_tiny_gemm(128, 5120, max_m=16)` (not evaluated).
3. `packed_out` for the draft gate depends on `_fused_gate_emits_packed_ids` (topk.py:1636+), not traced.
4. Stacked commit wkv: requires every draft `wkv.block_fp8_mxfp8_ready` (else block-fp8 stacked GEMM
   or per-linear path). A single N=1536 MXFP8 GEMM may tile differently from 3x N=512 — replicate the
   stacked GEMM, do not assume equality.
5. Draft fused finalize-AR comm registration timing (first eager calls may use the unfused path).
6. `SpecTpSync` broadcasts (3 per verify) are numerically no-ops if ranks agree; a runtime may drop
   them only if rank agreement is guaranteed.
7. Target `lm_head.quant_method` assumed unquantized bf16 (else `quant_method.apply` kernel).
8. swapab output head count (16 vs 64-padded) — code slices to 16 either way.
