# DeepSeek-V4.1-Flash kernel call path in SGLang v0.5.21 (target decode / target-verify)

Scope: batch 1, TP=4 on one node, SM100/SM103, default server args,
`speculative_algorithm=DSPARK`. Covers plain decode (R=1) and target-verify of R rows.
Read from source. Items marked (not verified) were not confirmed against a runtime trace.

Path prefixes:
- `S` = `reference/sglang/python/sglang/srt`
- `K` = `.../python/sglang/kernels`
- `M` = `S/models/deepseek_v4.py`
- `V2` = `S/models/deepseek_v2.py`
- `B` = `S/layers/attention/deepseek_v4_backend.py`
- `P` = `S/mem_cache/deepseek_v4_memory_pool.py`
- `ENV` = `S/environ.py`
- `REF` = `<ckpt>/inference/model.py` (DeepSeek's reference code shipped with the checkpoint)

---------------------------------------------------------------------------------------------
## 0. Global resolution of branches (what the defaults select)

**Config and model**
- **Config:** `DeepseekV41Config` (`S/configs/deepseek_v41.py:23-66`). It flattens `text_config`, forces `model_type="deepseek_v41"` and maps the arch to `DeepseekV4ForCausalLM`. Defaults: `hc_pre_from_prev_sublayer=True`, `q_head_norm=False`. Ours: `vision_n_layers=32` (from `vision_config`). There is no `num_hash_layers` key, so no hash-routed layers (`V2:627`).
- **Every `is_dsv41` / `model_type=="deepseek_v41"` gate is True.** That selects the V4.1 layer loop (`M:4386`, `forward_hc_pre_from_prev`), not the classic `layer.forward`/`hc_head`.

**Verify width R**
- DSPARK sets `speculative_num_steps=1` and `topk=1` (`S/arg_groups/speculative_hook.py:583-770`).
- gamma = draft config `dspark_block_size` = 5 (`S/speculative/dspark_components/dspark_config.py:171,214`). `num_draft_tokens = gamma+1`.
- So **target-verify R = 6** for batch 1, unless the CLI overrides it. The default gamma is 7 if no draft config exists.
- `SGLANG_RAGGED_VERIFY_MODE="static"` (`ENV:1383`).

**Model overrides** (`S/arg_groups/model_overrides/deepseek_v4.py:18-89`)
- `attention_backend="dsv4"`, `page_size=256`.
- `fp8_gemm_runner_backend="flashinfer_cutedsl"`. Condition: V4.1, SM100, fp8 quant with 32x32 ue8m0 blocks, and flashinfer available.
- `moe_runner_backend="flashinfer_mxfp4"`. Condition: experts are fp4 (`is_fp4_experts`: `SGLANG_DSV4_FP4_EXPERTS=True` plus a safetensors dtype probe, `S/configs/deepseek_v4.py:13-44`), a2a="none", and `SGLANG_DSV4_FP4_DEQUANT` off.
- `kv_cache_dtype` auto becomes fp8_e4m3 (`S/arg_groups/overrides.py:849-868`).

**Parallelism**
- **MoE is TP, not EP.** `ep_size=1` by default (`S/arg_groups/fields/parallel.py:244-251`), and ep is forced only for a2a backends (`overrides.py:1504-1548`). So `moe_tp=4`: each rank holds all 384 experts at intermediate 2304/4 = 576, padded to 640 (§4).
- `enable_dp_attention=False`, so `attn_tp = tp = 4`: 16 local heads and 2 local `o_groups` per rank.
- Embedding and LM head are vocab-parallel.

**Streams.** `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=True` (`ENV:1596`). Streams: 5 `alt_streams` (`M:4220-4236`), plus `moe_routed_quant_stream` (`M:4240`) and `hc_stats_stream` (`M:4249`). Several overlap paths are active only in CUDA-graph *capture* (`get_is_capture_mode()`); eager warmup/first runs take the single-stream variants. See §5.

**Key environment flags (defaults)**

| Flag | Default |
|---|---|
| `SGLANG_OPT_FUSE_WQA_WKV` | True |
| `SGLANG_DSV41_FUSED_WO_A` | True |
| `SGLANG_OPT_FP8_WO_A_GEMM` | True, but effectively off: it needs 128x128 blocks, `M:269-276` |
| `SGLANG_OPT_USE_TILELANG_MHC_PRE` / `_POST` | True, but not reached on the V4.1 path |
| `SGLANG_OPT_USE_FLASHINFER_MHC` | False |
| `SGLANG_OPT_DEEPGEMM_HC_PRENORM` | True, only used at ≥128 / 1024 rows |
| `SGLANG_DSV4_KV_LAYOUT` | "v4" (584 B/token) |
| `SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE` | False |
| `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` | True |
| `SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY` | True, but only acts on the HIP unified-KV path |
| `SGLANG_OPT_USE_TOPK_V2` | True |
| `SGLANG_OPT_USE_JIT_INDEXER_METADATA` | True |

---------------------------------------------------------------------------------------------
## 1. Model forward: ordered op list

### 1.0 Embedding
1. `VocabParallelEmbedding` (`M:4210`, `S/layers/vocab_parallel_embedding.py:511-590`):
   - Triton `fused_vocab_parallel_embedding` does a masked lookup; rows outside this shard are zero.
   - Then `tensor_model_parallel_all_reduce`, which is exact because exactly one rank is nonzero per row.
2. `hidden_states.unsqueeze(1).repeat(1, 4, 1)` gives `[R, 4, 5120]` bf16 (`M:4689`).
3. Engram hashing (once per forward, `M:4398-4422`): `EngramHasher.forward` (`S/layers/engram.py:275-378`).
   - Decode: JIT `engram_hash_ids_and_commit`. It hashes and commits the per-request 3-token history in one kernel; padded rows (`out_cache_loc==0`) do not commit.
   - Verify: `engram_hash_ids(mode=VERIFY, block=R)`. No commit in the forward; history is committed after accept via `commit_after_verify` → `engram_commit_history`.
   - Output: `hash_ids` int64 `[R, 2 layers, 3*8 = 24]`.
   - The hash needs the HF tokenizer's compressed token map, which must match `engram_compressed_vocab_size=99092`.
   - With `image_token_id` set (`vision_n_layers>0`), tokens ≥ `MM_PAD_SHIFT` map to the image token and block the n-gram.

### 1.1 Layer loop (`M:4434-4557`)
Carried state between layers:
- `hidden_states` `[R, 4, 5120]` bf16 (the hc residual stream)
- `prev_pre`: the ffn `pre` mix `[R, 4]` fp32 from the previous layer. It is `None` for layer 0, which means the identity mix `[1,0,0,0]` (REF:1258).
- `precomputed_attn = (normalized_bf16, Mxfp8SwizzledInput)` from the previous layer's fused MoE epilogue (§1.3, step F7)

Steps per layer i:
- (a) If engram layer (1 or 14): `hidden = engram(hidden, hash_ids[:, idx])` (§1.4). Then `torch.where(input_ids==image_token_id, before, after)` (`M:4450-4465`). The precomputed/combined inputs are reset.
- (b) DSPARK capture for i in `dspark_target_layer_ids` (37, 38, 39): `aux.append(hidden_states.mean(dim=1))`. This is the *attention input* of that layer, an hc-mean, bf16 (`M:4466-4471`; REF:1263-1264). The three are concatenated by the draft side.
- (c) `next_norm = layers[i+1].input_layernorm` if all of these hold:
  - 0 < R ≤ 8 and decode or verify
  - layer i+1 has no engram
  - layer i+1's `wqkv_a` accepts MXFP8-swizzled input, which is True with the flashinfer_cutedsl backend (`M:4501-4532`)
  
  So `next_norm` is None for i = 0 and 13 (the next layer is engram) and for i = 39.
- (d) `forward_hc_pre_from_prev` (`M:3505-3747`): §1.2 is the attention half, §1.3 the FFN half.

Semantics (REF `Block.forward` `REF:970-1007`):
- attn stats `(attn_pre, attn_post, attn_comb) = hc_mixes(h_in)`; `x = norm(hc_pre(h_in, prev_pre))`; `h_mid = hc_post(attn(x), h_in, attn_post, attn_comb)`.
- ffn stats `(ffn_pre, ffn_post, ffn_comb) = hc_mixes(h_mid)`; `x = ffn_norm(hc_pre(h_mid, attn_pre))`; `h_out = hc_post(ffn(x), h_mid, ffn_post, ffn_comb)`.
- The function returns `(h_out, ffn_pre)`.
- **So a sublayer's `pre` is consumed by the *next* sublayer.**

### 1.2 Attention half (R ≤ 8, SM100; fused MhcPostFusion path)

**A1. hc combine + `input_layernorm` (attention input)** (`M:3542`; `_hc_combine` `M:3192-3277`)
- Layer 0 (`prev_pre=None`): `RMSNorm(x[:,0,:])`, the generic sgl rmsnorm with eps 1e-20. No MXFP8 output, so wqkv_a quantizes internally.
- Layer after an engram layer (`precomputed` is None): Triton `hc_combine_norm_mxfp8(x_flat [R,20480], prev_pre, w, eps)` (`K/ops/layernorm/hc_combine_norm.py`). It returns the bf16 y plus `Mxfp8SwizzledInput` (e4m3 + 128x4-swizzled ue8m0), since R ≤ 8.
- Otherwise: take `(normalized, mxfp8)` precomputed by the previous layer's MoE epilogue kernel (F7).
- (not verified) SGLang's fused combine+norm vs REF (`hc_pre` → bf16 round → RMSNorm). Whether the intermediate is rounded to bf16 is not checked.

**A2. attn mHC stats** (lazy, on `hc_stats_stream`; materialized before the AR kernel)
- `_hc_mix_stats` (`M:3279-3389`) uses Triton `hc_mix_stats_sinkhorn` (`K/ops/layernorm/mhc.py:~2450`):
  - `_hc_mix_stats_partial_kernel`: split-K, `x_flat` bf16 `[R,20480]` · `hc_attn_fn` fp32 `[24,20480]` plus a sum of squares.
  - `_hc_mix_reduce_sinkhorn_kernel`: rsqrt(mean+eps) → `pre`/`post`/`comb` with `hc_scale`/`hc_base`, sigmoid + eps, `post` × 2.0 (`_MHC_POST_MULT_VALUE`), Sinkhorn 20 iterations.
- Outputs: `pre [R,4]`, `post [R,4]`, `comb [R,4,4]`, all fp32.
- The DeepGEMM tf32 prenorm variant is used only at ≥128 rows.

**A3. `MQALayer.forward` → prepare** (`M:2098-2296`)
- `kernel_num_heads = 64`: `_kernel_num_heads` pads 16 → 64 (`M:961-981`).
- `q_padded`: a zero-initialized `[R,64,512]` bf16, cached on the metadata. `q_out = q_padded[:, :16]`.
- `attn_sink`: a per-rank fp32 `[64]` holding the rank's 16 sinks, zero-padded (`M:983-1006`).
- Prepare variant:
  - Ratio-0 layers (0, 1, 40-42): `_forward_prepare_multi_stream` if in capture and R ≤ 128 (`M:2116-2126`); otherwise `_forward_prepare`.
  - Ratio 1/2 layers: `_forward_prepare_low_ratio_multi_stream` (`M:1474-1536`). This applies on Blackwell for decode, and for verify when `wq_b` is cutedsl MXFP8; with the defaults it is. It does **not** require capture mode.
  - The CUDA ops are the same in all variants; only the stream assignment differs (§5).

| Step | Python call | Kernel / details |
|---|---|---|
| A3.1 | `wqkv_a(x_linear)` | Fused `wq_a‖wkv`: ReplicatedLinear 5120 → 1280+512 = 1792. Fp8 32x32 served as MXFP8: `flashinfer_mxfp8_quantize(x, swizzled, align 32, cute-dsl)` unless x_quant was given, then `flashinfer_mm_mxfp8(backend="cute-dsl")`, bf16 out (`S/layers/quantization/fp8.py:1165-1218`, `fp8_utils.py:1493-1560`). |
| A3.2 | `q_lora = qkv_a[:, :1280]` | Strided view. |
| | `_normalize_q_lora` (`M:1255-1290`) | R ≤ 8: `rmsnorm_mxfp8(q_lora, q_norm.w, eps)` (`K/ops/layernorm/mxfp8_epilogue.py`) returns bf16 `q_lora_n` (indexer input) and an MXFP8 swizzled copy (wq_b input). Otherwise `RMSNorm` then quantize inside wq_b. |
| A3.3 | `wq_b` | ColumnParallel 1280 → 16×512 = 8192 per rank (heads `rank*16 .. +16`). MXFP8 cute-dsl GEMM, bf16 `[R,8192]`. |
| | `_compute_q_b` (`M:1303-1348`) | `q_head_norm=False`, so no per-head norm. R ≤ 8 and `q_out` given: Triton `q_rope_store(q, q_out, freqs_cis, positions)` (`K/ops/attention/dsv4/q_rope_store.py:86`) copies q into `q_padded[:, :16]` and rotates the last 64 dims (non-neox, interleaved complex pairs). Fallback: `fused_rope_inplace` + copy. |
| A3.4 | KV: `kv = qkv_a[:, 1280:]` (`M:1350-1387`) | `pool.set_swa_key_buffer_radix_fused_norm_rope` (`P:1984-2022`) calls JIT `fused_k_norm_rope_flashmla` (`main_norm_rope.cuh`): RMSNorm(kv_norm.w, eps 1e-20) + RoPE on the last 64 dims + fp8 quantization from fp32 registers, written directly into the SWA cache at `swa_loc = full_to_swa_index_mapping[out_cache_loc]`. For verify it writes all R rows *before* attention. |
| A3.5 | Ratio-1/2 layers that own a compressor or indexer | `attn_backend.forward_low_ratio_sources` (`B:2692`), §2. Other ratio-1/2 layers do nothing here. |

RoPE table per layer (`M:916-946`):
- Ratio ≠ 0: `compress_rope_theta=160000` with YaRN (factor 16, original 65536, beta 32/1), `precompute_freqs_cis` in `K/ops/attention/deepseek_v4_rope.py`.
- Ratio 0 (layers 0, 1, 40-42): `rope_theta=10000`, unscaled (original_seq_len=0).
- The same table is used for Q, the SWA K, compressed K, inverse RoPE and the indexer.

**A4. Sparse attention** (`B:3273-3504`; details in §3)
- Decode / verify R ≤ 8 on SM100: `swapab_attention(q[..., :16, :], swa_cache, swa_page_indices, swa_topk_lengths, attn_sink, extra_k_cache, extra_indices, extra_topk_lengths)` (`K/ops/attention/dsv4/decode_attention_sm100.py:19-210`):
  - Gluon split-KV `partial_gluon`: 64-token tiles; SWA ≤128 gives 2 tiles, compressed ≤512 gives 8 tiles.
  - fp32 partials, then Triton `_combine`, which adds the sink once.
  - scale = 512^-0.5. The output is bf16 `[R, 64(pad), 512]`, sliced to `[:, :16]`.
- Ratio-0 layers: `extra = None`, SWA only.
- Fallback (R > 8, or `is_sm100` False) (not verified): `sgl_kernel.flash_mla.flash_mla_with_kvcache(q[T,1,64,512], swa view, indices [T,1,128], is_fp8_kvcache=True, attn_sink, extra_k_cache, extra_indices [T,1,512], extra_topk_length, softmax_scale)`, with the precomputed `tile_scheduler_metadata` (`B:210-248, 3471-3501`).

**A5. Inverse RoPE + wo_a** (`M:2386-2433`)
- wo_a is **bf16**: the checkpoint's fp8 is dequantized at load (§4).
- `use_fused_wo_a = True` when: dsv41, SM major 10, bf16 weight of shape `(2*1024, 4096)`, and `n_local_groups == 2` (`M:1183-1192`).
- R ≤ `MAX_M = 32`: JIT `fused_rope_wo_a_bf16(o.view(R,2,4096), wo_a.view(2,1024,4096), view_as_real(freqs_cis), positions, out_mxfp8=use_flashinfer_mxfp8_wo_b)` (`K/ops/attention/dsv4/wo_a.py:16-40`). It applies inverse RoPE on the last 64 dims of each head and the per-group GEMM `o[t,g,:] @ wo_a[g]^T`.
- With `out_mxfp8=True` (wo_b is MXFP8 cute-dsl), it emits MXFP8 swizzled input for wo_b directly, with no bf16 output.
- Unfused fallback: `fused_rope_inplace(inverse=True)`, then `wo_a_bf16_gemv` (R=1 decode), `wo_a_bf16_small_batch[_mxfp8]` (2–8), or a bmm (`M:454-529`).

**A6. wo_b + all-reduce + attn hc_post + ffn combine + post_attention_layernorm** (`M:2517-2565`)
- wo_b: RowParallelLinear 2048 → 5120, MXFP8 cute-dsl GEMM. It gives a partial sum, with `skip_all_reduce=True` when the MhcPostFusion is active.
- The fused kernel `all_reduce_mhc_norm(o, residual=h_in, post, comb, pre=attn_pre, post_attention_layernorm.w, eps, world_size=4)` (`K/ops/communication/all_reduce_mhc.py:213-241`, JIT `distributed/all_reduce_fusion.cuh`) does:
  - 1-shot Lamport push all-reduce over the 4 ranks, accumulated in fp32 in rank order 0..3 (`K/jit/include/sgl_kernel/vec.cuh:141-161`)
  - `h_mid = post*o + comb·h_in`
  - `x_ffn = RMSNorm(Σ attn_pre·h_mid)`
- Outputs: `(o, h_mid, normalized)`.
- Gate (`M:3557-3604`): V4.1, Blackwell, R ≤ 8, tp = attn_tp = 4, `wo_b.reduce_results`, and `get_registered_comm(4)` not None.
  - The comm is a dedicated push `CustomAllReduceV2` registered lazily by the MoE probe during an eager (non-capture) call (`S/layers/quantization/mxfp4_flashinfer_trtllm_moe.py:528-575`).
  - **The first eager forward(s) may run unfused (not verified).** Unfused path: `tensor_model_parallel_all_reduce` (CustomAllReduceV2 1-shot push, same numerics), then Triton `mhc_post_split_h` (`M:2967-2977`), then Triton `hc_combine_norm` (`M:3249`).

### 1.3 FFN half (MoE; `M:3651-3747`, `V2:976-1202`)

**F1. FFN mHC stats.** `hc_mix_stats_sinkhorn(h_mid, hc_ffn_fn, ...)` on the stats stream gives `ffn_pre`, `ffn_post`, `ffn_comb`.

**F2. FFN input.** `x = normalized` from A6, bf16 `[R,5120]`.

**F3. Router**
- `MoEGate` (`V2:463-557`): weight bf16 (`router_fp32` unset). For M ≤ 16 it uses JIT `tiny_gemm_bf16(out fp32)`; otherwise `linear_bf16_fp32` (cuBLAS). Logits fp32 `[R,384]`.
- `vision_n_layers = 32 > 0`, so `e_score_correction_bias_vl` exists and **`vision_topk`** is used (`S/multimodal/dsv41/vl_routing.py:23-67`). It calls Triton `moe_fused_gate(logits, bias, topk=6, scoring_func="sqrtsoftplus", bias_alt=bias_vl, input_ids, bias_alt_token_id=image_token_id, renormalize=True, eps=_RENORMALIZE_SUM_EPSILON, routed_scaling_factor=1.5, apply_routed_scaling_factor_on_output=True, sqrtsoftplus_log1p=True, packed_out=int32 [R,6])` (`K/ops/moe/moe_fused_gate.py:337-502`).
- What the kernel computes:
  - score = sqrt(softplus(logit)), where softplus uses the log1p form
  - selection on score + bias (bias_vl for image tokens)
  - weights = the unbiased scores of the chosen experts, renormalized by sum + eps, then **× 1.5 in the kernel**
- Outputs: weights fp32 `[R,6]`, ids int32. The scaling factor is applied exactly once; the MoE kernel is called with 1.0.
- `input_ids_global` is passed and needed.

**F4. Routed experts** (on the main stream)
- `Mxfp4FlashinferTrtllmMoEMethod` (`mxfp4_flashinfer_trtllm_moe.py:115`).
- Input quantization: `flashinfer_mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=5120, backend="cute-dsl")` gives e4m3 + linear ue8m0 `[R,160]`.
  - In capture this runs on `moe_routed_quant_stream` after the router and is joined by an event inside apply (`V2:1000-1053`, `mxfp4...:398-440`).
- Kernel: `flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe` (`mxfp4...:442-472`) with:
  - `topk_ids = (ids, weights)` packed, `routing_method_type=TopK`, `n_group=1`, `topk_group=1`, `routed_scaling_factor=1.0`
  - `gemm1_clamp_limit` = per-expert fp32 tensor of 10.0, `intermediate_size=640`
  - bf16 output, `do_finalize=False` (deferred), PDL when tokens ≤ `SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS`
- It returns `gemm2_out`, `expanded_idx_to_permuted_idx` and `expert_weights` for the fused finalize.

**F5. Shared expert** (`alt_stream = alt_streams[0]`, issued after the routed op; main waits on it) (`V2:1097-1107`)
- `DeepseekV2MLP`, TP over 4: intermediate 576 per rank, `reduce_results=False`.
- `gate_up_proj` 5120 → 1152, MXFP8 cute-dsl (quantize x, then GEMM).
- JIT `silu_and_mul_clamp(gate_up, out, 10.0)`, bf16 (`K/ops/moe/dsv4`; `V2:444-456`).
- `down_proj` 576 → 5120, MXFP8 cute-dsl (quantize, then GEMM).
- The deep_gemm fast path at `V2:367-402` is skipped because the weight dtype is `float8_e4m3fn`, not uint8. (not verified)
- Swiglu semantics to check against `REF` MoE: clamp gate at ≤10, up in [-10, 10].

**F6/F7. Fused finalize + shared add + all-reduce + ffn hc_post (+ next layer's combine/norm/quant)** (`V2:1132-1202`)
- Gate: `_fuse_finalize_all_reduce` (DSV4, `hc_pre_from_prev`, Blackwell, tp=4; `V2:620-625`), R ≤ 384, and `should_use_fuse_finalize_all_reduce` (`mxfp4...:597-625`).
- The MhcPostFusion is set (`M:3673-3699`) for R ≤ 8. Which kernel runs:
  - `next_norm` set: `moe_finalize_all_reduce_mhc_quant(gemm2_out, idx, w, top_k, shared_out, h_mid, ffn_post, ffn_comb, ffn_pre, next_input_layernorm.w, eps, world_size=4)`. Output: `h_out`, plus `normalized = RMSNorm(Σ ffn_pre·h_out)` and its MXFP8 swizzled quantization. These become the next layer's `precomputed_attn` (A1).
  - `next_norm` None (layers 0, 13, 39): `moe_finalize_all_reduce_mhc(...)`, which gives `h_out` only.
- The kernel computes `Σ_k w_k·gemm2_out[perm(t,k)] + shared_out` (summed **before** the all-reduce), then the 1-shot push all-reduce (fp32, rank order), then `h_out = post*y + comb·h_mid`.
- The header (`K/jit/csrc/distributed/all_reduce_fusion.cuh:1-10`) claims this is bit-identical to unfused finalize → `shared.add_` → all-reduce.
- Unfused fallback: `finalize_flashinfer_trtllm_deferred_output` / `shared.add_(routed)`, then `post_experts_all_reduce` (`S/layers/moe/utils.py:814-844`), then `hc_post` → Triton `mhc_post_split_h`.

### 1.4 Engram (layers 1 and 14; before that layer's attention half) (`S/layers/engram.py:667-925`)
1. `EngramEmbedding._lookup(hash_ids [R,24])`:
   - The table is fp8 e4m3 `[rows/4, 256]` with e8m0 scales per 32 (`FP8_BLOCK_SIZE`).
   - Rows are sharded over TP: `row_start = N*rank//4`.
   - JIT `engram_gather(..., row_lo, row_hi)` dequantizes the owned rows to bf16 and zeros the rest; then `tensor_model_parallel_all_reduce` gives `[R,24,256]` bf16.
   - Tables: `num_embeddings` 384006168 / 384016682 rows. The host table is opt-in via an env flag.
2. `wkv`: ReplicatedLinear 6144 → 25600 (`(hc+1)*5120`), fp8 32x32 served as MXFP8 cute-dsl.
3. JIT `fused_engram_gate(x [R,4,5120], kv, q_weight [4,5120], k_weight, eps=1e-20, clamp=1e-6)`. Torch reference at `engram.py:842-875`:
   - per-(token, copy) RMSNorm stats of x and key
   - dot·dim^-0.5, then signed sqrt of max(|dot|, 1e-6)
   - sigmoid gate, then `x + gate*value`
4. `torch.where(input_ids == image_token_id, before, after)` (`M:4459-4465`).

### 1.5 Final head (`M:4810-4837`; logits `S/layers/logits_processor.py`)
1. `pre_hc_head = h.flatten(1)`. Triton `hc_combine(pre_hc_head.float(), last_pre=ffn_pre of layer 39, 4, bf16)` (`K/ops/layernorm/mhc.py:2716`). V4.1 has no `hc_head` params.
2. `self.norm` RMSNorm (eps 1e-20), bf16.
3. LM head (`logits_processor.py:955-1017`): `torch.matmul(h.bf16, W_shard.T)` gives bf16 `[R, 129280/4 = 32320]`. There is no fp32 LM head (`enable_fp32_lm_head` defaults False).
   - **REF keeps the head weight in fp32 and computes fp32 logits** (REF:997-1000). SGLang bf16-rounds the logits; this is a known numerics divergence point.
4. All-gather on the last dim:
   - `MultimemAllGatherer`: Triton multimem symmetric-memory when multicast is available. (not verified)
   - Otherwise NCCL `tensor_model_parallel_all_gather`.
   - Then `[:, :vocab]` and `.float()` (`logits_processor.py:463-488, 1140-1159`).
5. DSPARK: the aux hidden states (3× `[R,5120]`) go to the draft model, so `hidden_states_before_norm` is None. Draft-side ops are out of scope.

---------------------------------------------------------------------------------------------
## 2. Layer ownership and shared tensors

`compress_ratios`:
- 0 for layers 0, 1 and 40-42. 40-42 are the MTP/next-n entries, not part of the 40-layer stack.
- 2 for layers 2-19.
- 1 for layers 20-39.

| Role | Layers | Owns |
|---|---|---|
| kv_source | 2, 8, 14 (c2); 20 (c1) | `DeepseekV41Compressor` (`M:1148-1156`); a compressed KV pool and an index-K pool per source layer; compressor state (c2 only) |
| index_source | 2, 8, 14, 20, 24, 28, 32, 36 | `DeepseekV41Indexer` (`M:1157-1164`): own `wq_b` (1280 → 32×128, ReplicatedLinear fp8 → MXFP8), own head-weight projection `n32k5120_gemm_bf16` |
| candidate_source | 20 | Publishes the candidate-block schedule (2048 blocks × 8) for later index layers |
| candidate consumers | 24, 28, 32, 36 (`uses_candidates = layer > 20`) | Sparse-score only inside the published blocks |
| reuse-only | every other ratio-1/2 layer | Nothing; reads the backend's per-ratio selection buffers |

How the shared tensors move (`B:3148`, `P:1631-1658`, `S/layers/attention/dsv4/dsv41_sparse.py:189-193`):
- **Compressed KV and index-K pools.** These exist per source layer only. Any ratio-r layer reads them through `layer_mapping` / `source_layer_of`, which maps to the nearest preceding kv_source layer:
  - 3-7 → 2, 9-13 → 8, 15-19 → 14
  - 21-39 → 20
  
  Index layers 24, 28, 32 and 36 score against layer 20's index-K and attend over layer 20's c1 cache.
- **Top-k selection.** `core.c1_sparse_page_indices` / `c2_sparse_page_indices` are int32 `[rows, 512]` buffers in the forward metadata, shared across layers of that ratio and overwritten by each index_source layer. Non-index layers attend using the last writer's selection:
  - 3-7 use 2's, 9-13 use 8's, 15-19 use 14's
  - 21-23 use 20's, 25-27 use 24's, 29-31 use 28's, 33-35 use 32's, 37-39 use 36's
- **Candidate schedule.** Layer 20 records an event on its private alt stream; consumers wait on it (`S/layers/attention/dsv4/v41_indexer/sparse_table.py:166-302`).
- **Graph variant.** It is chosen by max `seq_len` at capture/replay (`S/layers/attention/graph_variants.py:62-150`):
  - ≤512: `candidate_all` (no indexer; all compressed positions are filled in by Triton `fill_all_compressed_indices`)
  - ≤1024: `candidate_c2_all`
  - ≤16384: `candidate_unfiltered` (full top-k at every index layer, no publish/consume)
  - otherwise: `candidate_filtered`
  - Verify only has unfiltered/filtered. Eager mode always runs filtered.
  
  (not verified) which variant the test sequence length hits. To match bits, our runtime must reproduce the same selection rule.

---------------------------------------------------------------------------------------------
## 3. Attention, indexer, compressor: kernels and the data they need

### 3.1 Forward metadata
Built once per forward; under CUDA graphs a Raw struct is filled outside the graph and expanded inside (`B:2022-2087, 1804, 1892`).
- **Verify per-row causal limit.**
  - Each of the R rows is its own "batch row": `seq_lens_casual[i] = seq_len_before + i + 1` (`B:1833-1842, 3803-3819`).
  - All R rows of KV are written into SWA, c1/c2 and index-K before attention.
- **SWA indices.** Triton `BuildCausalSwaPageIndices`:
  - The last ≤128 tokens up to `seq_lens_casual`, mapped to SWA pool slots via `full_to_swa_index_mapping`.
  - int32, padded to 64 with -1. `swa_topk_lengths = min(len, 128)` (`B:3913-3922`).
- **Low-ratio fields.** Triton `_low_ratio_metadata` (`K/ops/attention/dsv4/metadata_kernel.py:281-345`). L is the causal length.
  - c1: `out_loc = out_cache_loc`, `len = max(L, 1)`.
  - c2: `out_loc = (L even) ? loc >> 1 : -1`, `len = max(L >> 1, 1)`.
  - `c*_sparse_topk_lengths = min(len, 512)`; `c*_sparse_page_indices` are initialized to -1.
- **`swa_out_cache_loc = full_to_swa_index_mapping[out_cache_loc]`.**
- **`small_metadata` path.** Used for ≤384 rows with `low_ratios == (1, 2)` (`B:3821-3845`).

### 3.2 Compressor (kv_source layers; `B:2787-2945`; `use_fused_compress` on SM ≥ 10)

Ratio 1 (layer 20):
- `wkv` bf16 linear 5120 → 512.
- Then JIT `c1_decode_norm_rope_store` (`c1.cuh`, `K/ops/attention/dsv4/low_ratio_compress.py:51-107`):
  - RMSNorm in fp32 with eps 1e-20, then RoPE at the token's own position
  - fp4 fake-quantize, then requantize into the V4 fp8 cache row at `out_loc`
  - One entry per token.

Ratio 2 (layers 2, 8, 14):
- `project_fused` (`wkv_gate` via `linear_bf16_fp32`) gives fp32 `[n, 1024]` = kv(512) | score(512).
- JIT `c2_decode_norm_rope_store` (`c2.cuh`):
  - Pairs the token with its pending partner in the fp32 ring state.
  - Softmax over the 2 scores per channel, then a weighted sum.
  - RMSNorm, then RoPE at `pos - 1` (the pair start).
  - Writes slot `loc // 2` only when L is even; otherwise it only updates the state.
- Static verify with R > 1 uses `_low_ratio_compress_fused(draft_len=R)` (`B:2790-2805`).
- Python reference math: `dsv41_sparse.py:150-153`.

Index-K, written for every kv_source layer as part of the source step (`B:2931-2945`):
- JIT `index_k_norm_rope_pack_store` (`fp4_indexer_rope.cuh`):
  - `wk` via `n128k512_gemm_bf16` on the compressed kv
  - k_norm, RoPE
  - fp4 e2m1 packing with ue8m0 per 32, RNE, **no Hadamard**
- Written into the index pool at `out_loc`. Padding rows are suppressed.
- (not verified) the exact input (pre- or post-norm compressed kv) against REF `Indexer`/`Compressor` (REF:458-527).

### 3.3 Indexer (index_source layers; `S/layers/attention/dsv4/v41_indexer/*`)

Q path (`scoring.py:96-137`):
- `q = indexer.wq_b(q_lora_n)`: fp8 → MXFP8 GEMM, 1280 → 4096 = 32 heads × 128.
- JIT `index_q_rope_pack_weights` (`K/ops/attention/dsv4/fp4_indexer_rope.py:91`):
  - RoPE on the last 64 dims
  - fp4 packing: `q_fp4` `[R,1,32,64]` int8 plus `q_sf`
  - `weights = n32k5120_gemm_bf16(x) * 128^-0.5 * 32^-0.5`, fp32 `[R,32]`. Here x is the layer input `x` (the post-norm attention input), not `q_lora`.

Logits and top-k for non-candidate layers 2, 8 and 14, and for 20 itself (`full_topk.py:89-130`):
- `deep_gemm.fp8_fp4_paged_mqa_logits(q, k_cache [pages,128,1,68], weights, compressed_seq_lens, expanded_page_table, deep_gemm_metadata, max_len, False)` (`K/ops/attention/dsv4/index_logits.py:77-101`).
- Top-512 via JIT `topk_transform_paged_v2` (`topk_v2.cuh`). It writes pool slot ids into `c{r}_sparse_page_indices`.
- Metadata: JIT `get_paged_mqa_logits_metadata` and `plan_topk_v2`, once per forward (`B:1272-1315`, `dsv4/metadata.py:206-280, 393-417`).

Candidate path:
- Layer 20 also builds the 2048-block schedule on its alt stream (`K/ops/attention/dsv4/candidate_blocks.py:120-143`):
  - Triton `candidate_row_lens`
  - JIT `amax8_varlen` (`block_amax.cuh`; block max over 8, newest block forced to +inf)
  - `topk_transform_paged_v2`, picking 2048 blocks
  - `sort_candidate_blocks`, `build_sparse_indexer_schedule` (`candidate_block_table.cuh`)
- Layers 24, 28, 32 and 36 (`sparse_table.py:283-302`):
  - `deep_gemm.fp8_fp4_paged_sparse_mqa_logits(q, k_cache, weights.bf16, schedule, 2048, 8)` gives bf16 `[rows, 16384]`.
  - Then JIT `topk_transform_sparse` (`topk_bf16_small.cuh`; `K/ops/attention/dsv4/topk.py:331-343`).
- Note the weight dtype differs between paths: fp32 for the full path, bf16 for the sparse path.

### 3.4 Cache and state layouts (`SGLANG_DSV4_KV_LAYOUT=v4`)

**SWA cache.** One per layer, for all layers (40, or 43 counting MTP (not verified)). `P:198-289, 1128-1138`; `K/ops/attention/dsv4/kv_layout.py:18-41`.
- 584 B/token:
  - 448 B fp8 e4m3 nope (dims 0..447)
  - 128 B bf16 rope (64 dims)
  - 7 B ue8m0 scales (one per 64 nope dims)
  - 1 B pad
- Page = 256 tokens. All 256 rows of 576 B come first, then 256 × 8 B of scales. The page stride is padded to a multiple of 576, giving 149760 B.
- Stored as a uint8 buffer `[num_pages, page_bytes]`. Attention views it as `(pages, 256, 1, 584)`.
- SWA pool slots come from `full_to_swa_index_mapping`. The SWA pool is smaller than the full pool.

**Compressed KV.**
- c1: 1 layer, `full_size` tokens, page 256.
- c2: 3 layers, `full_size // 2` tokens, page 128.
- Same 584 B layout; slot = full_loc // ratio (`P:1436-1447`).

**Index-K.** Per source layer (`P:493-585, 683-695, 1462-1474`).
- fp4: 68 B/slot = 64 B e2m1 (128 dims) + 4 B ue8m0 (per 32).
- Page 128 (`DEEPGEMM_PAGED_SPARSE_MQA_LOGITS` is required by the candidate indexer): `[page × 64 B payload | page × 4 B scales]`.
- Size `(full_size + 256) // ratio`.

**Compressor state.** c2 sources only.
- fp32 `[num_req_slots * ring, 1024]` = kv | score.
- Indexed by `req * ring + pos % ring`.
- ring = 2 without speculation; `1 << (R+1).bit_length()` with speculation (`P:46-55, 1581-1616`), so 8 for R=6. Verify writes the R draft states, and rejected positions are overwritten later.

**Engram history.** int32 `[num_req_slots + 1, 3]` (`S/layers/engram.py:243-252`).

For bit-exact replay we must reproduce:
- the slot mapping (`out_cache_loc`, `full_to_swa`) only up to equivalence; the content per logical position is what matters
- the exact byte layouts above, because the Gluon/FlashMLA/DeepGEMM kernels read them

---------------------------------------------------------------------------------------------
## 4. Load-time weight post-processing

| Weight | Checkpoint | Load-time processing | Kernel expects |
|---|---|---|---|
| `wq_a` + `wkv` → `wqkv_a` | fp8 32x32, ue8m0 fp32 scales | Rows concatenated q‖kv, scales too (`M:5887`, `load_weights`). Fp8 method with `block_fp8_as_mxfp8`: `block_fp8_scale_to_mxfp8_e8m0` expands to per-row e8m0 `[N, K/32]`, then flashinfer `block_scale_interleave` → `weight_scale_inv_swizzled` (`S/layers/quantization/fp8.py:873-955`, `fp8_utils.py:759-783`). Weight unchanged. | e4m3 `[N,K]` + 128x4-swizzled e8m0 for `mm_mxfp8` cute-dsl |
| `wq_b`, `wo_b`, indexer `wq_b`, engram `wkv`, shared `gate_up` / `down` | fp8 32x32 | Same MXFP8 view. `gate_up` is merged gate‖up (`DEEPSEEK_V4_STACKED_PARAMS_MAPPING`, `M:283-286`); TP shards are columns (`wq_b`, `gate_up`) or rows (`wo_b`, `down`). | Same |
| `wo_a` | fp8 32x32 + scale | **Dequantized to bf16 at load**: `weight.float() * scale.float()` per 32x32 block → bf16 (`_dequant_fp8_wo_a_streaming`, `M:5781-5872`). The fp8 wo_a GEMM path needs 128x128 blocks, so it is off. ColumnParallel shard: groups `rank*2 .. +2`, each `[1024, 4096]`. | bf16 `[2048,4096]` viewed as `[2,1024,4096]` |
| Routed experts | fp4 e2m1 packed + ue8m0 per 32 (fp32 at create) | `Mxfp4FlashinferTrtllmMoEMethod.process_weights_after_loading` (`mxfp4_flashinfer_trtllm_moe.py:210-314`), in order: (1) pad I 576 → 640, separate zero tails for gate/up, scale pad 1.0, w2 K padded; (2) **reorder [gate; up] → [up; gate]**; (3) scales → `float8_e8m0fnu`; (4) per-expert permutes `_maybe_get_cached_w3_w1_permute_indices(epilogue_tile_m=128)` / `get_w2_permute_indices_with_cache`, with scales permuted using `num_elts_per_sf=16` then `block_scale_interleave`; (5) output scale scalars all ones. | TRTLLM-gen fp4 block-scale layout |
| Gate | bf16 `[384,5120]`; `e_score_correction_bias` and `_vl` fp32 | None. Bias loaded from `.gate.bias` (`M:5284`). | |
| mHC | `hc_*_fn` fp32 `[24,20480]`, base `[24]`, scale `[3]` | `refresh_mhc_norm_weight_cache` (`M:2713-2760`): bf16 copies of the norm weights. tf32/bf16 weight splits are made but only used at ≥128 rows. | |
| `attn_sink` | fp32 `[64]` | Sliced per rank and zero-padded to 64 (`M:983-1006`) | |
| Engram table | fp8 + e8m0 / 32 | Row-sharded by TP rank (`S/layers/engram.py:676-733`) | |
| `freqs_cis` | — | Computed (complex64), not loaded (`M:930-946`) | |

The per-rank padded `q_padded` buffer and the sink are runtime state, not weights.

---------------------------------------------------------------------------------------------
## 5. Streams, overlap, and order-dependent results

Every fork is joined with `wait_stream` / `wait_event` before its consumer runs. For a fixed R:
- each kernel's math and inputs are the same on one stream
- the reductions inside kernels are order-fixed (split-K stats kernel, rank-ordered all-reduce)

So **a single-stream runtime should be bit-identical if it keeps the producer→consumer order**.

| Location | Streams | Ordering we must keep |
|---|---|---|
| Ratio-1/2 prepare (`M:1474-1536`) | Compressor and then indexer on `alt_streams[-1]`; SWA store on `alt_streams[0]`; Q on main | Compressor (writes c-KV + index-K for the current rows) **before** indexer (reads them) **before** attention |
| Ratio-0 prepare in capture (`M:1410-1472`) | KV store on `alt[0]`; Q on main | Store before attention |
| Candidate (`sparse_table.py:184-219`) | Layer-20 block selection on a private stream plus an event | Before layer-24's consume |
| mHC stats | `hc_stats_stream`, lazy | Only reads the residual |
| MoE (capture only, `V2:976-1107`) | Routed-input MXFP8 quant on `routed_quant_stream`; shared expert on `alt[0]` | Joined before finalize |
| Under CUDA-graph capture | Multi-stream ratio-0 prepare and MoE dual-stream are on | Eager runs single-stream with the same kernels; (not verified) whether the eager MoE path (`forward_normal`, `V2:1236-1394`) also takes the deferred-finalize fused all-reduce |

Size-dependent (not stream-dependent) choices that change kernels:
- R ≤ 8 gates: `swapab_attention`, `rmsnorm_mxfp8`, `q_rope_store`, the fused MhcPostFusion and the MXFP8 precompute.
- R = 1 decode vs 2-8 verify use different `wo_a` fallback kernels, but the fused `rope_wo_a` covers both up to 32.
- R ≤ 16 uses `tiny_gemm` for the router.
- Custom all-reduce uses 1-shot push for all our sizes (≤ 2.25 MB under graph).
- The PDL toggle in `moe_fused_gate`: off on SM103 for N=384, K=6, M ≤ 8.
- **A runtime that matches bits must use the same R-bucketed kernels.**
