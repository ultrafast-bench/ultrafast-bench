# DSV4.1-Flash prefill (EXTEND, non-speculative) kernel path in SGLang v0.5.21

Scope: TP=4, SM100/SM103, attn_dp=1, MoE TP=4 (ep=1), bs=1, `speculative_algorithm=DSPARK`,
block 5, page 256, fp8 KV, default server args (`mem_fraction_static=0.8`, `cuda_graph_max_bs_decode=1`).
Prompt lengths of interest: N ~ 11, 1K, 8K, 32K, 128K. Source-read only; nothing traced.
Items marked (not verified) were not confirmed against a runtime trace.

Companion notes (decode/verify): `dsv4_kernel_path.md`, `attn_backend.md`,
`moe_head.md`, `dspark_semantics.md`, `draft_accept.md`.
This file covers only what differs for EXTEND. Where a kernel is identical to the decode/verify
call, it says so and points there.

Path prefixes (all under `reference/sglang/python/sglang/`):
`S`=`srt`, `K`=`kernels`, `M`=`S/models/deepseek_v4.py`, `V2`=`S/models/deepseek_v2.py`,
`B`=`S/layers/attention/deepseek_v4_backend.py`, `AK`=`K/ops/attention/dsv4_attn_metadata_kernels.py`,
`SPU`=`S/layers/attention/dsv4/sparse_prefill_utils.py`, `SPK`=`K/ops/attention/dsv4/sparse_prefill_kernels.py`,
`SP`=`S/layers/attention/dsv4/dsv41_sparse.py`, `IX`=`S/layers/attention/dsv4/v41_indexer`,
`P`=`S/mem_cache/deepseek_v4_memory_pool.py`, `CS`=`S/mem_cache/deepseek_v4_compress_state.py`,
`E`=`S/layers/engram.py`, `LP`=`S/layers/logits_processor.py`, `MX`=`S/layers/quantization/mxfp4_flashinfer_trtllm_moe.py`,
`DW`=`S/speculative/dspark_components/dspark_worker_v2.py`, `DI`=`S/speculative/dspark_components/dspark_kv_inject.py`,
`DM`=`S/models/deepseek_v4_dspark.py`, `ENV`=`S/environ.py`.

----------------------------------------------------------------------------------------------
## 0. Global resolution for prefill

### 0.1 Prefill runs EAGER (no prefill CUDA graph)
- The default prefill backend is `breakable` on CUDA (`S/model_executor/cuda_graph_config.py:122-131,160-161`).
- `apply_cuda_graph_compatibility` -> `disable_breakable_cudagraph_if_incompatible` disables it for
  any `is_deepseek_v4(hf_config)` arch (`S/arg_groups/cuda_graph_hook.py:114-175, 275-351`).
  `is_deepseek_v4` matches `DeepseekV4ForCausalLM`, and V4.1 configs are remapped to that arch
  (`S/configs/model_config.py:275-280`, `S/configs/deepseek_v41.py:44-45`).
  Result: `cuda_graph_config.prefill.backend = disabled`. The rule is skipped only if the user
  sets `--cuda-graph-backend-prefill` explicitly.
- So `is_in_breakable_cuda_graph()` is False, `get_is_capture_mode()` is False, and the
  `use_prefill_cuda_graph` / `low_ratio_prefill_graph` / `_bcg_*` / `CapturedPrefillInputs`
  branches are all dead for prefill.
- `validate_deepseek_v41_features` sets `prefill.max_seq_len=16384` only when the prefill graph
  is on (`S/arg_groups/deepseek_v4_hook.py:255-270`). It is off, so this does not apply.
- `_capture_attention_variant` is reset to `None` after decode-graph capture
  (`S/model_executor/runner/decode_cuda_graph_runner.py:1127-1141`). For eager prefill:
  - `skip_low_ratio_indexer()` is False, so the indexer runs at every index layer.
  - The candidate scheme (layer 20 publishes, layers 24..36 consume) is active.

### 0.2 Chunk size
- `chunked_prefill_size` defaults to **16384** on GPUs with at least 160 GiB HBM
  (`S/arg_groups/memory_hook.py:159-168`). No DSV4 or DSPARK hook overrides it.
- `SGLANG_EXACT_CHUNK_FILL` only applies on gfx95 (`S/managers/schedule_policy.py:85-93`).
- Chunk boundaries are page-floored: `extend_len = limit // 256 * 256`, then `end = (prefix+extend)//256*256` (`schedule_policy.py:1518-1541`).
  16384 is page-aligned, so chunk k covers positions `[16384k, 16384(k+1))`.
- `truncation_align_size` is None. The DSA kpool path is for V3.2 only (`S/managers/scheduler.py:1678-1716`).
- The SWA budget could cap a chunk to a smaller page multiple (`S/mem_cache/prefill_budget.py:204-251`).
  It does not at 0.8 on 160+ GiB GPUs (not verified: check the logged chunk sizes).
- Prompts by length:
  - N <= 16384 (11, 1K, 8K): one extend forward.
  - 32K: 2 chunks of 16384.
  - 128K (131072): 8 chunks.
  - In general, every chunk but the last has E=16384 rows. The last has `N - 16384k` rows.
- **Radix cache.** A repeat of a cached prompt turns the prefill into a suffix extend with
  `prefix_len > 0`, which is the chunk-k>0 case in §6. Use a fresh server or `flush_cache` for
  reference dumps.

### 0.3 Decoder SWA bounded replay ("late-layer tail") is OFF
- `enable_decoder_swa_bounded_replay` defaults to False (`S/arg_groups/fields/exec_.py:97-100`).
- So `late_layer_start=None` (`M:4309-4322`), `tail_forward_metadata=None` (`B:2325-2330`), and `hidden_states_token_indices=None`.
- All 40 layers run over all N rows.
- **Correction:** `draft_accept.md` §4.2 and `dspark_semantics.md` §1 say the draft
  injection uses only the last min(P,128) rows. Under defaults it uses **all N rows** (§5).

### 0.4 Environment flags that pick the prefill path (defaults)
| flag | default | effect |
|---|---|---|
| `SGLANG_OPT_FLASHMLA_SPARSE_PREFILL` (`ENV:1578`) | True | Every extend uses `flash_mla_sparse_fwd`, whatever N is (`B:3381-3410`) |
| `SGLANG_DSV4_Q8KV8_PREFILL` / `dsv4_prefill_backend` | unset / "auto" | No q8kv8 (that path is SM90-only, `SPU:60-75`) |
| `SGLANG_ENABLE_PREFILL_WAR_READ_DONE` (`ENV:659`) | False | Sparse-prefill chunk cache is built lazily in layer 0's attention |
| `SGLANG_DSV41_TORCH_PREFILL_INDEXER` (`ENV:1576`) | False | DeepGEMM prefill indexer (`IX/__init__.py:60-72`) |
| `SGLANG_OPT_DEEPGEMM_HC_PRENORM` (`ENV:1560`) | True | Stats GEMM chosen by N (§3.2) |
| `SGLANG_OPT_USE_TILELANG_MHC_POST` (`ENV:1562`) | True | `hc_post` for N > 384 uses the TileLang `mhc_post` |
| `SGLANG_OPT_BF16_FP32_GEMM_ALGO` (`ENV:1594`) | "cublas" | `linear_bf16_fp32` = `torch.mm(out_dtype=fp32)` |
| `SGLANG_OPT_MOE_QUANT_ONCE` (`ENV:1282`) | False | No fp8 pre-quant shared with the MoE |
| `SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS` (`ENV:1080`) | 8192 | MoE PDL on for N <= 8192 (affects overlap only, not math) |
| `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB` (`ENV:1350`) | 16384 | Caps custom all-reduce v2 (CA-v2) pull at 16 MiB (§3.6) |
| `enable_symm_mem`, `enable_torch_symm_mem`, `enable_mscclpp` | False | The all-reduce for large N falls back to NCCL |

----------------------------------------------------------------------------------------------
## 1. Forward-batch and attention metadata for an extend batch

### 1.1 ForwardBatch fields (bs=1, chunk k with prefix P and E rows; first chunk P=0, E=N)
- `forward_mode = EXTEND`, `capture_hidden_mode = FULL` (DSPARK target, `DW:591-595`).
- `input_ids`: [E] int64. In multimodal mode, ids >= `MM_PAD_SHIFT` are first remapped to `image_token_id` (`M:5098-5105`). Text prompts are unchanged.
- `positions = P + arange(E)` int64.
- `seq_lens = [P+E]`, `seq_lens_cpu = [P+E]`, `extend_seq_lens = [E]`, `extend_prefix_lens = [P]`, `extend_start_loc = [0]`.
- `out_cache_loc`: [E] full-pool slots of positions P..P+E-1, page-aligned (`loc[p] = page[p//256]*256 + p%256`).
- `engram_history`: int32 [1,3] supplied by the scheduler (§2.2).

### 1.2 `init_forward_metadata` (`B:2317-2336`) -> `_build_forward_metadata` (`B:2429-2541`), prefill branch (`B:2513-2534`)
`max_seq_len = seq_lens_cpu.max() = P+E`. This is the live length, not `MAX_SEQ_LEN_FOR_CAPTURE` as in decode.

`init_forward_metadata_prefill(..., need_compress=True, use_prefill_cuda_graph=False)` (`B:1334-1470`) runs these in order:
```
# (1) AK:27-75,147-206  Triton _expand_prefill_causally_kernel, grid cdiv(E,256)
seq_lens_casual[t] = P + t + 1          (int32 [E]);   req_rep[t] = r
# (2) make_core_attn_metadata(is_prefill=True) B:3821-3971.  small_metadata=False (is_prefill),
#     so the GENERIC builders run, not the build_page_table_positions_small/_low_ratio_metadata pair:
#   AK:241-339  Triton _page_table_positions_kernel, grid (E,)
seq_lens_casual (copy), positions_casual = len-1, swa_topk_lengths = min(len,128)
page_table[t, p] = req_to_token[r, p*256] // 256   int32 [E, NP], NP = cdiv(P+E, 256)
#   AK:386-...  Triton _causal_swa_page_indices_kernel -> swa_page_indices [E,128] int32,
#   k=0 newest, -1 past position 0.  Unused by the sparse prefill path (built anyway).
# (3) init_compression_metadata(None, None) B:680-737 -> torch ops, _low_ratio_compression_metadata B:313-322
c1_out_loc = raw_out_loc.to(i64)                       # every len % 1 == 0
c1_topk_lengths_clamp1 = max(len, 1)  (int32)
c2_out_loc = where(len % 2 == 0, raw_out_loc.to(i64) // 2, -1)
c2_topk_lengths_clamp1 = max(len // 2, 1) (int32)
# (4) init_flashmla_related(is_prefill=True) B:813-871 / _low_ratio_sparse_buffers B:325-339
c{1,2}_sparse_topk_lengths = min(clamp1, 512)
c{1,2}_sparse_page_indices = full((E,512), -1, int32)
c{1,2}_sparse_raw_indices  = empty_like(...)   # prefill only; written by the indexer (§3.4)
c0/c1/c2_flashmla_metadata = sgl_kernel.flash_mla.get_mla_metadata()[0]   # host objects, unused by sparse_fwd
```
- `DSV4Metadata(core, indexer_metadata=None, c4/c128=None)`. There is no c1/c2 PagedIndexerMetadata, no `get_paged_mqa_logits_metadata`, and no `plan_topk_v2`, because the prefill indexer is ragged (§3.4).
- (5) `init_forward_metadata_in_graph` (`B:2022-2090`), run eagerly:
  - no `fill_all_compressed_indices` (the variant is None)
  - `core.swa_out_cache_loc = full_to_swa[out_cache_loc].int32` [E]
- (6) The late-layer tail and the request window are None.

### 1.3 Sparse-prefill chunk cache (built lazily in layer 0's `_forward_prefill_sparse`, `B:3530-3536` -> `B:2376-2427`)
```
total_swa = min(P+E, E + 127)
swa_gather_lens = min(seq_len, E+127);  swa_first_pos = seq_len - gather_len   (SPU build_swa_token_ids)
SPK _build_swa_token_ids_kernel[(1,128)]: swa_token_ids[i] = full_to_swa[req_to_token[r, first_pos+i]]  int32 [total_swa]
query_start_loc = [0, E];  query_pos = seq_lens_casual - 1  (int32 [E])
c0: SPK _combine_topk_swa_indices_kernel[(1,128)] with topk=0, compressed_base=0, swa_base=0, WINDOW=128
    -> c0_combined_indices int32 [E, 128] (ceil_align(0+128,128)), c0_combined_lens [E]
```
Combined row layout for each query row at absolute position `pos` (`SPK:39-105`):
```
topk_len = min((pos+1)//ratio, top_k)     # computed from POSITION, not from c*_sparse_topk_lengths
swa_len  = min(pos+1, 128)
row[0:topk_len]                = raw_topk[j] >= 0 ? raw_topk[j] + compressed_base : -1
row[topk_len:topk_len+swa_len] = swa_base + (pos - swa_len + 1 - gather_start) + arange(swa_len)
row[rest] = -1 (pre-filled);   lens = topk_len + swa_len
```
- `gather_start = seq_len - gather_len`.
- The SWA block runs oldest to newest (ascending), the reverse of decode's `swa_page_indices`. That ordering is internal to `sparse_fwd`; the set of keys is the same.

----------------------------------------------------------------------------------------------
## 2. Embedding and Engram hashing (extend)

### 2.1 Embedding
- Same kernels as decode (`moe_head.md` §0), on E rows:
  - Triton `vocab_parallel_embedding` (masked shard lookup)
  - `tensor_model_parallel_all_reduce` on 10240·E bytes, which picks its all-reduce kernel by size (§3.6)
  - `.unsqueeze(1).repeat(1,4,1)`
- Multimodal id remap: `M:5098-5105`.

### 2.2 Engram hashing (`E:275-378`), once per forward (`M:4398-4422`, the `else` arm)
Extend branch (`E:306-320`):
```
row    = repeat_interleave(arange(1), [E])         # all zeros
starts = extend_start_loc (=[0]);  num_real = E;  kmode = MODE_EXTEND (=2)
history = forward_batch.engram_history (scheduler rows), hist_via_slots=False
commit_rows = [r] (pad_row if E==0);  commit_last = [E-1]
hash_ids, tokens = K/ops/embeddings/engram_hash.engram_hash_ids(
    input_ids, positions, mode=MODE_EXTEND, history=engram_history [1,3] int32,
    token_map, multipliers, primes, offsets, pad_id, num_real=E, req_slots=None,
    block=1, row=row, starts=starts, image_token_id, mm_pad_shift=MM_PAD_SHIFT_VALUE)
# hash_ids int64 [E, 2, 24];  tokens int32 [E, 4] predecessor table (col s = token at shift s)
# commit (torch index_put, not a kernel; E:368-377):
out_loc_last = out_cache_loc[E-1];  row = pad_row if out_loc_last == 0 else r
self.history[row] = tokens[E-1, :3].flip(-1)       # = raw ids [x_{P+E-3}, x_{P+E-2}, x_{P+E-1}]
```
- **Scheduler-supplied history** (`S/model_executor/model_runner_components/ngram_embedding_manager.py:169-205`):
  - `rows = [0]*(3-len(ids)) + ids`, where `ids = fill_ids[max(0,P-3):P]`, as raw ids.
  - The first chunk gets `[0,0,0]`. Positions below the shift are blocked anyway (`blocked = pos < s`).
- **End state after prefill:** `history[r]` = the last three prompt ids, oldest first.
  - The first DSpark round reads this in MODE_VERIFY, with the anchor at position N.
- The predecessor rule is the same as verify (`moe_head.md` §0), with `offset = t - starts[row]`.

### 2.3 Engram layers 1 and 14
- Same ops as decode on E rows: `engram_gather`, then the all-reduce (12288·E bytes, §3.6), then the `wkv` MXFP8 linear, then `fused_engram_gate`, then the `torch.where(image)`.
- The `wkv` tactic is autotuned when E >= 4096 (§3.7).

----------------------------------------------------------------------------------------------
## 3. Per-layer target forward over E rows

Layer loop: `M:4386-4557`. Layer body: `forward_hc_pre_from_prev`, `M:3505-3747`.

### 3.0 Glue that depends on E (`M:4479-4537`)
- **aux capture.** For i in (37, 38, 39): `aux.append(h.mean(dim=1))` [E,5120] bf16 (`M:4473-4477`). Done on all rows.
- **`next_combined`** is a list only if all of these hold (`M:4487-4502`); otherwise None:
  - `128 <= E <= 384`, or `4096 <= E <= 65536` and extend
  - i+1 < 40, no tail, and layer i+1 has no engram
- **`next_norm = layers[i+1].input_layernorm`** when `next_combined` is set and E >= 4096 (`M:4503-4504`).
  - The MXFP8 `next_norm` branch (`M:4505-4532`) needs decode/verify, so it never fires in prefill.
- **Effect:**
  - 128..384: `_hc_post_with_combine` falls back to plain `hc_post` (its fast arm needs decode/verify), so nothing is handed over.
  - E >= 4096: the previous layer hands over `normalized` (the next attention input).

### 3.1 Which hc kernels run, by E (attention half, then FFN half)

**Attention input `x`** (`_hc_combine`, `M:3192-3277`):
| case | kernel |
|---|---|
| layer 0 (`prev_pre=None`) | `RMSNorm(x[:,0,:].contiguous())` (sgl rmsnorm) |
| E <= 8 | `hc_combine_norm_mxfp8` (also gives `x_quant`) |
| 9 <= E <= 96, or 4096..65536 with nothing handed over (layers 1, 14 after engram, i.e. `prev_pre` given and `normalized=None`) | Triton `hc_combine_norm(x_flat, pre, w, eps)` (`K/ops/layernorm/hc_combine_norm.py`) |
| 97 <= E <= 4095 | Triton `hc_combine(x_flat, pre, 4, bf16)` (`K/ops/layernorm/mhc.py:2716`), then `RMSNorm` (two kernels, bf16 intermediate) |
| E >= 4096, layers other than 0/1/14 | `x = normalized` from the previous layer's `mhc_post_combine_norm_prefill` (§3.1 hc_post); no kernel here |

`x_quant` is None for E > 8, so `wqkv_a` quantizes internally.

**mHC stats** (`_hc_mix_stats`, `M:3279-3389`), for both attention and FFN:
| E | kernels |
|---|---|
| < 128 | Triton `hc_mix_stats_sinkhorn`: `_hc_mix_stats_partial_kernel` split-K, then `_hc_mix_reduce_sinkhorn_kernel` (`mhc.py:2441-2535`). Same as decode. |
| 128..4095 | `hc_mix_stats_sinkhorn_deepgemm`: 2x `deep_gemm.tf32_hc_prenorm_gemm(x, hi/lo, mix, sq, 16 slices)`, then `_hc_mix_reduce_sinkhorn_kernel(part_mix_residual_ptr=lo)` (`mhc.py:2662-2713`) |
| 4096..65536 | `hc_mix_stats_sinkhorn_bf16x3`: Triton `_hc_mix_stats_bf16x3_kernel` (3 bf16 weight splits, 16 slices, BLOCK_M 128), then reduce-sinkhorn (`mhc.py:2601-2659`) |

- The weight splits are built at load in `refresh_mhc_norm_weight_cache` (`M:2713-2760`).
- They exist only if `deep_gemm.tf32_hc_prenorm_gemm` is callable. Otherwise every E uses the Triton path (not verified: check that `_hc_attn_tf32_parts` is not None).
- **Stream.** For extend with 4096 <= E <= 65536, stats run on `hc_stats_stream` (`M:3414-3430`) under `MhcPostFusion(overlap_only=True)` (`M:3609-3620, 3711-3721`). They start right before the sublayer's all-reduce (`S/layers/moe/mhc_post_fusion.py:30-34`). Single-stream order: compute, then stats, then all-reduce.
- For E < 4096 in extend, `stats_stream=None`. Stats run on the main stream, after the sublayer, before `hc_post`.

**hc_post** (`_hc_post_with_combine` `M:3446-3502`; `hc_post` `M:2922-2990`), attention side then FFN side:
| E | kernel |
|---|---|
| <= 384 | `mhc_post_split_h(x, residual, post, comb)` (`K/ops/layernorm/mhc_post_split_h.py`) |
| 385..4095 | TileLang `mhc_post` (`mhc.py:1311-1384`) |
| 4096..65536, with norm (attention side: `post_attention_layernorm`; FFN side: `next_norm`, when layer i+1 has no engram) | `mhc_post_combine_norm_prefill(x, residual, post, comb, pre, w, eps)`, giving `(h, normalized)` (`K/ops/layernorm/mhc_post_combine_norm_prefill.py:33`) |
| 4096..65536, FFN side of layers 0, 13, 39 (`next_combined` None) | TileLang `mhc_post` |

**FFN input**
| E | source |
|---|---|
| <= 96 | `hc_combine_norm` |
| 97..4095 | `hc_combine` + `RMSNorm` |
| >= 4096 | the `normalized` from the attention-side `mhc_post_combine_norm_prefill` |

**E <= 8 (not one of our N).** The attention all-reduce is the fused `all_reduce_mhc_norm`, as in decode. The MoE takes `forward_normal`, with the unfused all-reduce and `mhc_post_split_h`.

### 3.2 Attention prepare (eager single-stream `_forward_prepare`, `M:1751-2097`)
- `enable_multi_stream` needs capture mode, so it is False. `low_ratio_multi_stream` needs decode/verify, so it is False (`M:2115-2147`).
- `q_padded = x.new_zeros(E, 64, 512)`, cached on `forward_metadata.q_pad_buffer`; `q_out = q_padded[:, :16]` (`M:2232-2257`).
- `attn_sink = _local_attn_sink(64)` (`M:983-1006`).

Steps, in order:
| step | call | E-dependent kernel |
|---|---|---|
| P1 | `wqkv_a(x)` (`M:1764-1766`) | MXFP8: `flashinfer_mxfp8_quantize(swizzled, align 32)` then `mm_mxfp8(cute-dsl)`. Tactic: pinned for E < 4096, autotuned for E >= 4096 (§3.7). |
| P2 | `_normalize_q_lora(qkv_a[:, :1280])` (`M:1255-1290`) | E <= 8: `rmsnorm_mxfp8`. E > 8: `self.q_norm(q)` (sgl RMSNorm) gives `q_lora`, which feeds both `wq_b` and the indexer. |
| P3 | `_compute_q_b` (`M:1303-1348`) | `wq_b` MXFP8 (quantize, then GEMM) [E,8192]. Then RoPE: if `E <= 8 or 4096 <= E <= 65536`, `q_rope_store(q, q_out, freqs_cis, positions)`; else `fused_rope_inplace(q[..., -64:], None, freqs_cis, positions)` then `q_out.copy_(q)`. |
| P4 | `_compute_kv_to_cache` (`M:2029-2032` -> `M:1350-1387`) | `pool.set_swa_key_buffer_radix_fused_norm_rope(swa_loc=core.swa_out_cache_loc, kv=qkv_a[:,1280:], kv_norm.w, eps, freqs_cis, positions)` -> JIT `fused_k_norm_rope_flashmla` (`P:1984-2022`). Same kernel as decode, E rows. All E rows are written before attention. |
| P5 | ratio 1/2 layers with a compressor or indexer: `attn_backend.forward_low_ratio_sources(layer, x, q_lora, positions, fb)` (`M:2035-2051` -> `B:2692-2749`) | `req = repeat_interleave(r, E)` (`SP:61-74`), `pos = positions`. Compressor first (§3.3), then the indexer (§3.4). |

Ratio-0 layers (0, 1) do nothing after P4.

### 3.3 Compressor in extend: `_low_ratio_compress` -> `_low_ratio_compress_torch` (`B:2787-2816, 2947-2982`)
Neither the decode (fused) nor the static-verify branch applies. Always the torch path, with `fuse_index_store=False`.
```
# ratio 1 (layer 20)
kv = compressor.wkv(x)                         # nn.Linear bf16 5120->512 (cuBLAS), bf16 [E,512]
_low_ratio_write_group(layer, kv, slots=c1_out_loc[:E] (=out_cache_loc), group_pos=pos)
# ratio 2 (layers 2, 8, 14)
kvs = linear_bf16_fp32(x, wkv_gate.weight)     # cuBLAS mm out fp32 [E,1024]; kv=kvs[:, :512], score=kvs[:, 512:] (strided views)
# _low_ratio_pair_partners (B:2984-3017), torch ops:
st = pool.get_attention_compress_states(L)     # ring 8 (spec R=6), kv_score fp32 [rows, 1024], cleared kv=0 score=-inf
read_pos = (pos-1) masked -1 where out_cache_loc==0
carried  = st.kv_score_buffer[r*8 + read_pos%8]  (row -1 = cleared row for read_pos<0)
in_batch[t] = t>0 & pos[t]==pos[t-1]+1          # true for all t>0 in one request
partner_kv/score = in_batch ? roll(kv/score,1) : carried
keep = only the request's LAST 8 rows (E>8);  write_pos = keep ? pos : -1
st.kv_score_buffer[r*8 + write_pos%8] = cat(kv, score)   # fp32; then row -1 re-cleared
pooled = (stack([partner_kv, kv],1) * stack([partner_score, score],1).softmax(dim=1)).sum(1)   # fp32 [E,512]
group_pos = where(pos odd, pos-1, pos)
slots = where(c2_out_loc >= 0, c2_out_loc, 0)   # NOTE: non-completing (even-pos) rows WRITE TO SLOT 0
_low_ratio_write_group(layer, pooled, slots, group_pos)
```
`_low_ratio_write_group` (`B:3019-3071`):
```
latent = compressor.norm(pooled.to(bf16))       # Triton _rmsnorm_fp32_kernel (K/ops/layernorm/rmsnorm_fp32.py:19), bf16 out
freqs  = layer.freqs_cis[group_pos]             # complex [E,32]
# index K (the four kv_source layers own k):
k = indexer.k_norm(indexer.forward_wk(latent))  # E<=32: JIT n128k512_gemm_bf16; else nn.Linear (cuBLAS); then rmsnorm_fp32
k = rope_tail_fake_quant_fp4(k, freqs, 64)      # Triton (K/ops/attention/dsv4/fp4_rope_fake_quant.py:117), per-32 ue8m0 fp4 round trip
store_fp4_index_k_cache(k, cache=index_k_buf, loc=slots, page_size=128, rne=True)   # (P:663-679, P:1546)
    # = quantize_fp4_indexer_tensor(rne): rows<4096 -> _quantize_fp4_indexer_kernel[(rows,)]
    #                                     rows>=4096 (Blackwell) -> _quantize_fp4_indexer_rows[(cdiv(rows,8),)]
    #   then Triton _store_fp4_index_k_cache_kernel[(E,)]   (K/ops/attention/dsv4/fp4_indexer.py:210-297)
# compressed KV (V4 layout, fp8):
latent_r = rope_tail_fake_quant_fp4(latent, freqs, 64, compressed_kv=True)   # per-16 e4m3 fp4 round trip
pool.set_extra_key_buffer_fused(L, slots, latent_r)  -> K/ops/attention/dsv4/attn.py:77 fused_store_cache(type="flashmla", layout=V4)  (JIT)
```

**State at the end of the prompt (needed by decode)**
- c1/c2 KV at every completed group.
- index-K at the same slots.
- c2 ring rows `r*8 + p%8` hold the fp32 `kv|score` of positions `max(P+E-8,0) .. P+E-1`, in the same `[kv(512) | score(512)]` layout that `c2_decode_norm_rope_store` reads.
- Rows for positions before that are stale.
- **Slot 0 of the c2 KV pool and of the c2 index-K pool receives garbage** for every even position, because there is no -1 filter. Page 0 must stay a dummy.
- **c1 rows always write a real slot.**

**Numerics note.** SGLang's c1/c2 decode/verify kernels (`c1/c2_decode_norm_rope_store` + `index_k_norm_rope_pack_store`) differ from this prefill path:
- different kernels
- RoPE on bf16-rounded data
- Triton fp4 fake quant, then a separate store

To match bits, our prefill must use these torch/Triton/JIT ops, not the decode kernels.

### 3.4 Indexer in extend (`_low_ratio_index_topk`, prefill arm, `B:3105-3121`)
- `inputs = PrefillInputs(x, q_lora, positions, req_rows, kv_page_table=core.page_table, seq_lens_cpu=[P+E], rows_per_request=[E])` (`B:3176-3211`).
- `out = Selection(page_indices=core.c{r}_sparse_page_indices, raw_indices=core.c{r}_sparse_raw_indices)` (`B:3148-3153`). These are shared across layers of the same ratio, as in decode.

**Common data** (`IX/scoring.py:140-189`, `get_deep_gemm_prefill_data`):
```
lc = (P+E) // ratio
k_slots = req_to_token[r, arange(lc)*ratio] // ratio                       # int64 [lc]
q = indexer.queries(q_lora, freqs_cis[pos])   # wq_b MXFP8 1280->4096 [E,32,128]; rope_tail_fake_quant_fp4 (per-32 ue8m0)  (SP:241-244)
q_fp4, q_sf = quantize_fp4_indexer_tensor(q.flatten(0,1), rne=True)          # rows = 32E; >=4096 rows (E>=128) uses the _rows kernel
weights = (head_weights_raw(x) * (128**-0.5 * 32**-0.5)).float()            # E<=32: n32k5120_gemm_bf16; else weights_proj F.linear (cuBLAS) bf16
compress_lens = (pos+1)//ratio  (int32 [E]);  request_starts = [0]*E
```
Note: decode uses the fused `index_q_rope_pack_weights`. Prefill uses a separate fake-quant pass followed by a quantize pass.

**Full top-k: layers 2, 8, 14** (`IX/full_topk.py:67-76`)
```
out.reset()                                               # fill -1
kv = pool.get_low_ratio_index_k_fp4(L, k_slots)           # torch gather: payload int8 [lc,64], scales int32 [lc]  (P:680-695)
for tile, logits in flat_index_logits_tiles(...):          # K/ops/attention/dsv4/index_logits.py:36-74, budget 2 GiB fp32
    logits = deep_gemm.fp8_fp4_mqa_logits((q_fp4[tile], q_sf[tile]), kv, weights[tile],
                                          starts[tile], starts[tile]+compress_lens[tile], False, width=ceil_align(lc,4))
    topk_transform_ragged_v2(logits, compress_lens[tile], out_offsets=starts[tile], out_indices=selected[tile])  # JIT topk_v2.cuh, k=512
write_selection (IX/scoring.py:59-70): sort ascending (-1 -> INT_MAX); page_indices = k_slots[sel]; raw_indices = sel - start
```
- Row tiling depends on the budget: `rows_per_tile` = budget / (4·width), rounded to a multiple of 4. This only matters for 128K, where width=131072/r. Each row is independent.
- **When lc <= 512 the top-k is trivial:** `seq_len <= topk` takes the trivial path (`K/jit/csrc/deepseek_v4/topk_v2.cuh:203-216, 372-376`), so the selection is all positions in ascending order.
  - c2 (index layers 2, 8, 14): trivial for N <= 1025.
  - c1 (index layers 20..36): trivial for N <= 512.
  - So for N=11 and N=1K (c2), the selection does not depend on the logits; the logits kernel still runs.

**Candidate source: layer 20** (`IX/sparse_table.py:121-146, 376-428`), `prefill_candidates = SparseTableBackend`:
- Builds the same data, then for each tile:
  - `fp8_fp4_mqa_logits(width_align=8)`
  - its own `topk_transform_ragged_v2`
  - `amax8_varlen(logits, lens)` into block keys
  - `topk_transform_ragged_v2(keys, nblocks, zero offsets)` into `blocks [E,2048]`
- `nblocks, valid_lens = candidate_row_lens(compress_lens, 2048)` (`K/ops/attention/dsv4/candidate_blocks.py:52-79`).
- Then `_build_prefill_table`: `sort_candidate_blocks` and `build_sparse_indexer_schedule` on `expand_index_page_table(page_table[:E], 256, r=1, 128)`, plus a CUDA event.
- Published to `forward_metadata.candidate_metadata`.

**Candidate consumers: layers 24, 28, 32, 36** (`IX/sparse_table.py:148-172, 431-449`):
```
logits = deep_gemm.fp8_fp4_paged_sparse_mqa_logits((q_fp4.view(E,1,32,64), q_sf.view(E,1,32)),
            k_cache=index_k_buf.view(pages,128,1,68), weights.bf16, table.schedule, 2048, 8)   # bf16 [E,16384]
topk_transform_sparse(logits, table.valid_lens, table.blocks, selected)    # JIT topk_bf16_small
selected += request_starts;  write_selection(...)
```
- These consumer layers read layer 20's index-K (`layer_mapping`).
- **Unlike decode/verify, the candidate scheme is active in eager prefill even below 16384 positions.** The verify graph (`candidate_unfiltered`) instead runs a full top-k at 24..36.
- Selections are identical whenever the row length is <= 512 (trivial). Above that, consumer layers score bf16 logits over the published blocks.

### 3.5 Sparse attention in extend: `flash_mla_sparse_fwd` (`B:3381-3410` -> `_forward_prefill_sparse`, `B:3508-3585`)
- The gate is `forward_mode.is_extend_without_speculative() and not sm120 and tail None and request_window None and (E > 11673 or SGLANG_OPT_FLASHMLA_SPARSE_PREFILL)`. With the defaults it holds for **every E**.
- `swapab_attention` is never used in prefill.
```
q_flat = q_padded                                  # bf16 [E,64,512], heads 16..63 zero
ratio 0 (layers 0,1):
  ws = workspace.get(total_swa)                     # bf16 [total_swa,1,512] scratch, reused across layers
  idx, lens = cache.c0_combined_indices, cache.c0_combined_lens
ratio r in (1,2):
  flat_ids, idx, lens = cache.layer_inputs(r, core, extra_page_size)      # SPU:418-445
     ensure_compressed (first layer of that ratio; cached): c_max = max((P+E)//r, 1)
        flat_ids[k] = page_table[0, k // cps] * cps + k % cps   (cps = 256 for c1, 128 for c2; == compressed slot of position k)
        compressed_base = 0;  swa_base = c_max (bs=1)
     combine_compressed (EVERY layer): SPK _combine_topk_swa_indices_kernel with topk_indices = core.c{r}_sparse_raw_indices[:E] (width 512),
        COMPRESS_RATIO=r, WINDOW=128 -> idx int32 [E,640] (ceil_align(512+128,128)), lens [E]   (buffers reused)
  ws = workspace.get(c_max + total_swa);  compressed = ws[:c_max];  swa = ws[c_max:]
  dequantize_k_cache_paged(extra_k_cache (c1/c2 pool of the source layer), flat_ids, page_size=cps, out=compressed, layout=V4)
dequantize_k_cache_paged(swa_k_cache[L], cache.swa_token_ids, page_size=256, out=swa_slice, layout=V4)
     # Triton _dequantize_k_cache_paged_kernel[(n,)]: fp8 nope * ue8m0 scale (per 64) -> bf16, rope bf16 copied (K/ops/attention/dsv4/dequant_k_cache.py:27-95)
o, _, _ = sgl_kernel.flash_mla.flash_mla_sparse_fwd(q=q_flat, kv=ws, indices=idx.unsqueeze(1) [E,1,W],
              sm_scale=512**-0.5, d_v=512, attn_sink=attn_sink[64] fp32, topk_length=lens)
o = o[:, :16]                                       # M:2367
```
- **Compressed workspace.** Every compressed position `0..c_max-1` is dequantized every layer, whether selected or not. Selected ones are addressed by raw position.
- **KV written this forward is visible.** The compressor and SWA store run before attention, so a query at pos p sees:
  - compressed groups `< (p+1)//r`, including any group that completes at p
  - SWA positions `max(0,p-127)..p`
- `topk_len` is taken from the position (`(pos+1)//r`, capped at 512), not from `c*_sparse_topk_lengths`.

### 3.6 Output projection and all-reduce
**wo_a** (`M:2385-2500`):
| E | path |
|---|---|
| <= 32 (`wo_a.MAX_M`) | JIT `fused_rope_wo_a_bf16(o.view(E,2,4096), wo_a.view(2,1024,4096), view_as_real(freqs).flatten(1), positions, out_mxfp8=True)`, giving an `Mxfp8SwizzledInput` for wo_b. Same as decode. |
| 33..4095 | `fused_rope_inplace(o[..., -64:], inverse=True)` on the strided `[E,16,512]` view of the sparse_fwd output, then `torch.einsum("tgd,grd->tgr")` (`M:454-528` fallthrough, cuBLAS batched bf16) |
| 4096..65536 | `fused_rope_inplace(inverse)`, then `torch.bmm(o.transpose(0,1), wo_a.transpose(1,2), out=result.transpose(0,1))` (`M:497-506`) |

**wo_b** (`M:2523-2565`): RowParallel 2048 -> 5120, MXFP8 (pinned below 4096 rows, autotuned at 4096 and above).

All-reduce choice (bytes B = 10240·E bf16):
| E | all-reduce path |
|---|---|
| 9..4095 (`attn_mhc=None`) | Inside `RowParallelLinear.forward`: `tensor_model_parallel_all_reduce` (`S/layers/linear.py:1666-1690`) |
| >= 4096 (`overlap_only`) | `wo_b(skip_all_reduce=True)`, then attention stats, then `attn_tp_all_reduce(o)` (attn_tp group == tp group, `S/distributed/parallel_state.py:2780-2781`) |

`GroupCoordinator.all_reduce` (`parallel_state.py:688-797`), eager, SM100 world 4. Eager thresholds, clipped to the 16 MiB max size, are push 3 MiB, pull 3 MiB, two-shot 16 MiB, no multicast (`S/distributed/device_communicators/configs/custom_all_reduce_v2.py:117-145`; `custom_all_reduce_v2.py:335-361`).

| bytes | method | E for 10240·E (wo_b, MoE, embedding) | E for 12288·E (engram) |
|---|---|---|---|
| <= 3 MiB | CA-v2 `1shot_push`, outplace | <= 307 | <= 256 |
| <= 16 MiB | CA-v2 `2shot_pull`, `use_graph=False`, outplace | 308..1638 | 257..1365 |
| > 16 MiB | `inplace_all_reduce`, then `torch.distributed.all_reduce` (NCCL; pynccl is disabled outside capture, `pynccl.py:137`) | >= 1639 (1K: 10.0 MiB pull; 8K/16K chunk: NCCL) | >= 1366 |

N=11 is 112 KiB, so push.

**NCCL reduction order differs from CA's fp32 rank-order sum.** Bit-matching at 8K+ needs a real NCCL call with the same NCCL version and environment (not verified: `NCCL_ALGO`/`PROTO` chosen).

### 3.7 MoE in extend: `DeepseekV2MoE.forward_normal` (`V2:1236-1394`)
`forward_normal_dual_stream` needs capture mode, so it is not used. There is no fused finalize all-reduce. `MhcPostFusion` is only used to start stats before the all-reduce, when E >= 4096.
```
pre_quant_input = None                                   # MOE_QUANT_ONCE off
router_logits = gate(x): E<=16 -> tiny_gemm_bf16(out fp32, max_m=16); else linear_bf16_fp32 (cuBLAS) [E,384] fp32  (V2:518-556)
topk = vision_topk -> Triton moe_fused_gate(..., packed_out=int32 [E,6]) (S/multimodal/dsv41/vl_routing.py:23-71)
     # row-local; BLOCK_M=1; PDL on for E>8 (only overlap)
experts(x, topk): Mxfp4FlashinferTrtllmMoEMethod.apply (MX:346-479), defer_finalize False:
   x_q, x_sf = flashinfer_mxfp8_quantize(x, False, alignment=5120, backend=cute-dsl)   (MX:328-344)
   out = flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe(... same args as decode ...,
          do_finalize=True, tune_max_num_tokens=next_power_of_2(E), output=bf16 [E,5120], enable_pdl=E<=8192)[0]
shared = shared_experts(x)    # gate_up MXFP8 -> silu_and_mul_clamp(10.0) -> down MXFP8 (V2:308-462); before or after routed (no numeric effect)
y = shared.add_(routed, alpha=1.0)     # maybe_fuse_routed_scaling_factor... (MX:481-517); x1.5 already in moe_fused_gate
[E>=4096: ffn stats here]   y = post_experts_all_reduce(y) -> moe_tp group (== tp, parallel_state.py:2905) -> all-reduce table §3.6
```
**Numerics differ from decode.**
- **Decode:** the fused kernel sums `Σ w·gemm2` in fp32, adds shared, then all-reduces.
- **Prefill:** finalize happens inside the trtllm kernel (rounded to bf16), then a bf16 `add_` with shared, then a bf16 all-reduce.

**GEMM tactics (risk).**
- **MXFP8 dense linears** (`wqkv_a`, `wq_b`, indexer `wq_b`, `wo_b`, shared `gate_up`/`down`, engram `wkv`) go through `flashinfer_mxfp8_blockscaled_linear(pin_tactic=True)` (`S/layers/quantization/fp8_utils.py:751-761`).
  - `autotune_prefill_kernels` (`M:4925-4975`, called from `S/model_executor/runner/flashinfer_autotune.py:343-377` at startup with M = 16384) sets `mxfp8_prefill_autotune_min_tokens = 4096`.
  - So for E >= 4096 the call passes `pin_tactic=False` (`S/layers/quantization/fp8.py:1181-1195`), and the tactic comes from flashinfer's autotune cache for that M bucket.
  - For E < 4096 the tactic is pinned (the default tactic).
- **Routed MoE.** `maybe_flashinfer_autotune_extend` returns after the MXFP8 prefill autotune (`flashinfer_autotune.py:376-377`), so the trtllm MoE is never tuned at prefill sizes. Large E runs on whatever the autotuner returns for `tune_max_num_tokens=next_pow2(E)`: a cache hit, or the default tactic (not verified).

### 3.8 Per-layer op list (E = 11, layer i in 3..12, 15..38; single stream)
1. `hc_combine_norm`
2. attention stats (Triton)
3. `wqkv_a` (quantize + GEMM)
4. `q_norm` (sgl rmsnorm)
5. `wq_b` (quantize + GEMM)
6. `fused_rope_inplace` + copy into `q_padded`
7. `fused_k_norm_rope_flashmla`
8. [source layers 2, 8, 14, 20: compressor + index-K store, §3.3]
9. [index layers: indexer, §3.4]
10. combine kernel + 1-2 dequant kernels
11. `flash_mla_sparse_fwd`
12. `fused_rope_wo_a_bf16` (MXFP8 out)
13. `wo_b` GEMM
14. CA push all-reduce
15. `mhc_post_split_h`
16. `hc_combine_norm`
17. `tiny_gemm` router
18. `moe_fused_gate`
19. MXFP8 quantize
20. trtllm MoE (finalize)
21. shared `gate_up` / `silu_clamp` / `down`
22. `add_`
23. CA push all-reduce
24. FFN stats (Triton)
25. `mhc_post_split_h`

----------------------------------------------------------------------------------------------
## 4. Final norm, logits, first token
1. `hc_combine(h.flatten(1).float(), last_pre, 4, bf16)` then `self.norm` on **all E rows** (`M:4810-4822`). Both are row-local.
2. `LP._get_pruned_states`, extend without logprob: `last_index = cumsum(extend_seq_lens)-1 = [E-1]`, then `pruned = hidden[last_index]` (`LP:672-688`).
3. `aux` is kept FULL ([E,15360]), because the capture mode is FULL (`LP:821-827`).
4. `_get_logits`: one row. Same as decode R=1 (`moe_head.md` §5):
   - bf16 matmul against the lm_head shard, giving [1,32320]
   - all-gather to [1,129280]
   - `.float()`
5. Sampling (`S/layers/sampler.py:185-193`): all greedy, so `torch.argmax(logits, -1)` (first index on ties). Then `SpecTpSync.sync(DSPARK_TARGET)` broadcasts from rank 0 (`DW:606`).
6. For a non-final chunk the sampled token is discarded by the scheduler: the request is still chunked (not verified).

----------------------------------------------------------------------------------------------
## 5. DSpark draft side during prefill (`DW._forward_prefill`, `DW:580-684`)
- **No draft forward runs at prefill.** The target extend runs with `CaptureHiddenMode.FULL`, then:
```
positions = compute_position(backend, prefix_lens=[P], extend_lens=[E])   # P..P+E-1
cache_loc = batch.out_cache_loc                       # all E rows (token_indices None, §0.3)
_inject_mla (DI:105-162), else-branch: swa_loc = draft_pool.translate_loc_from_full_to_swa(cache_loc).int32   # no commit gating
DeepseekV4ForCausalLMDSpark.write_target_hidden_kv(main_hidden=aux [E,15360], swa_loc, positions, pool) (DM:932-976):
   main_x = stages[0].main_norm(stages[0].main_proj(aux)[0])   # ReplicatedLinear 15360->5120 MXFP8 (pinned: the draft model
                                                              # never gets min_tokens), then sgl RMSNorm
   kv_all = wkv0.quant_method.w8a8_mxfp8_linear(main_x, W_stacked[1536,5120], S_stacked)  # one stacked GEMM, pinned
   for s in 0..2: pool.set_swa_key_buffer_radix_fused_norm_rope(layer_id=s, swa_loc, kv=kv_all[:, 512s:512(s+1)],
                  stages[s].kv_norm.w, eps, stages[s].freqs_cis, positions)   # fused_k_norm_rope_flashmla
next_draft_input = (bonus = next_token, new_seq_lens = P+E)
```
- The math is the same as the per-round commit (`draft_accept.md` §3.1), but over E rows with no `-1` rows.
- `target_hidden_is_projected` is False for a DSV4 draft (`DW:113-127`).
- The draft keeps nothing else (no window state, no hidden carry). Only the last 128 written positions are ever read.
- Writing all E rows costs E-proportional GEMMs. Outputs that are never read do not affect bits.
- **Which positions to write if we skip work:** only positions `>= P+E-128` (of the final chunk) are ever read by the draft. Writing them alone is bit-equivalent for draft KV contents if the stacked GEMM is row-invariant across M. It is not guaranteed to be: the MXFP8 GEMM tile choice depends on M. **To match bits, issue the GEMM with the same M=E rows**, then store whichever rows you like.
- Open question carried over: is the draft pool's `full_to_swa` the target's mapping or an identity? (`attn_backend.md` open question 3)

----------------------------------------------------------------------------------------------
## 6. Chunked prefill (N > 16384): what changes in chunk k (P = 16384k, E rows)

| item | first chunk (P=0) | chunk k>0 |
|---|---|---|
| metadata `seq_lens_casual` | 1..E | P+1..P+E; page_table width cdiv(P+E,256) |
| engram history (scheduler) | [0,0,0] | raw ids at positions P-3..P-1; hasher re-commits the last 3 after the chunk |
| SWA attention | gather [0,E) | gather [P-127, P+E): the 127 tail positions of chunk k-1 come from the SWA cache. Requires the SWA allocator to keep >= 127 trailing tokens mapped (not verified) |
| compressed attention workspace | c_max = E//r | c_max = (P+E)//r: every earlier chunk's compressed KV is dequantized each layer (c1 at 128K: 131072 x 512 bf16 = 128 MiB) |
| indexer | lc = E//r, width ceil_align(lc,4) | lc = (P+E)//r over every previous chunk's index-K; real top-k once lc > 512 |
| candidate (20 / 24..36) | as §3.4 | same; `nblocks` up to 2048 blocks (16384 compressed positions) per row, so filtering happens for rows with c1 length > 16384, i.e. from chunk 1 on |
| c2 compressor | pairs in-batch | P is even (page-aligned), so pos P starts a new pair; the in-batch partner is always available; carried ring state is read only for pos P (discarded, out_loc=-1). After the chunk the ring holds positions P+E-8..P+E-1 |
| E-dependent kernels | per §3 with E=min(N,16384) | full chunks E=16384: bf16x3 stats, `mhc_post_combine_norm_prefill`, q_rope_store, bmm wo_a, NCCL all-reduces, autotuned MXFP8; the last chunk uses its own E bucket |
| draft injection | rows 0..E-1 | rows P..P+E-1 (every chunk) |
| logits / sample | last row of the chunk (discarded unless this is the final chunk) | same |

- The torch indexer path chunks rows by budget, not relevant here (the DeepGEMM path is used).
- DeepGEMM logits tiles: at 128K, width = 131072 (c1) gives 0.5 MiB per row, so a 2 GiB budget allows about 4096 rows per tile. A 16384-row chunk then gets 4 tiles. Tiling does not change per-row math.

----------------------------------------------------------------------------------------------
## 7. Wrapper/kernel summary: prefill arguments vs the decode/verify call in `engine/blocks.py`

| wrapper (module : function) | decode/verify use | prefill difference |
|---|---|---|
| `K.ops.embeddings.vocab_parallel_embedding` + all-reduce | R rows, CA push | E rows; all-reduce method by bytes (§3.6) |
| `K.ops.embeddings.engram_hash : engram_hash_ids` | MODE_VERIFY (`block=R`, `req_slots`) / `..._and_commit` | `mode=MODE_EXTEND`, `history`=scheduler rows [1,3], `req_slots=None`, `row`=zeros[E], `starts`=[0]; commit by torch index_put of `tokens[E-1,:3].flip` |
| `K.ops.layernorm.hc_combine_norm : hc_combine_norm[_mxfp8]` | `_mxfp8` (R<=8) | non-mxfp8, for E<=96 or layers 1/14 at E>=4096; else `mhc.hc_combine` + rmsnorm (97..4095) or no kernel (E>=4096) |
| `K.ops.layernorm.mhc : hc_mix_stats_sinkhorn` | always | E<128 only; `hc_mix_stats_sinkhorn_deepgemm` (128..4095), `hc_mix_stats_sinkhorn_bf16x3` (4096..65536) |
| `K.ops.layernorm.mhc_post_split_h` / `all_reduce_mhc_norm` / `moe_finalize_all_reduce_mhc[_quant]` | fused AR+hc_post | unfused: all-reduce, then `mhc_post_split_h` (E<=384) / TileLang `mhc.mhc_post` (385..4095) / `mhc_post_combine_norm_prefill` (>=4096, with norm) |
| `K.ops.layernorm.mxfp8_epilogue : rmsnorm_mxfp8` | q_lora norm | not used (E>8); sgl `rmsnorm` for q_norm, then MXFP8 quantize inside wq_b |
| `flashinfer mm_mxfp8` (via `kern.mxfp8_linear`) | pinned tactic | pinned for E<4096; **autotuned tactic for E>=4096** (target model only) |
| `K.ops.attention.dsv4.q_rope_store` | R<=8 | only for 4096..65536; else `fused_rope_inplace` on the wq_b output, then `q_out.copy_` |
| `K.ops.attention.dsv4.elementwise : fused_k_norm_rope_flashmla` | R rows | same kernel, E rows, `out_loc=f2s[out_cache_loc]` |
| `K.ops.attention.dsv4.low_ratio_compress : c1/c2_decode_norm_rope_store` | fused | **not used.** c1: `wkv` nn.Linear; c2: `linear_bf16_fp32`, then torch pair/softmax/ring write; then `rmsnorm_fp32`, `rope_tail_fake_quant_fp4(compressed_kv=True)`, `attn.fused_store_cache(flashmla,V4)` |
| `K.ops.attention.dsv4.fp4_indexer_rope : index_k_norm_rope_pack_store` | fused | **not used.** `forward_wk` (n128k512 if E<=32 else cuBLAS), `rmsnorm_fp32`, `rope_tail_fake_quant_fp4`, `fp4_indexer.store_fp4_index_k_cache(rne=True)`; c2 non-completing rows write slot 0 |
| `K.ops.attention.dsv4.fp4_indexer_rope : index_q_rope_pack_weights` | fused | **not used.** `indexer.wq_b`, `rope_tail_fake_quant_fp4`, `quantize_fp4_indexer_tensor(rne)`; weights = `(head_weights_raw*scale).float()` (n32k5120 if E<=32 else cuBLAS) |
| `deep_gemm.fp8_fp4_paged_mqa_logits` + `topk_transform_paged_v2` + metadata | verify | **not used.** `deep_gemm.fp8_fp4_mqa_logits` on gathered K (`get_index_k_fp4`), then `topk_transform_ragged_v2`; no metadata kernels |
| candidate publish/consume | decode graph variants only | **active in eager prefill**: layer 20 publish (`amax8_varlen`, `candidate_row_lens`, sort/schedule), layers 24..36 `fp8_fp4_paged_sparse_mqa_logits` + `topk_transform_sparse` |
| `K.ops.attention.dsv4.decode_attention_sm100 : swapab_attention` | R<=8 | **not used.** `sgl_kernel.flash_mla.flash_mla_sparse_fwd` over a bf16 workspace from `dequantize_k_cache_paged` + `_combine_topk_swa_indices_kernel` indices; uses raw (position) top-k, not pool slots |
| `K.ops.attention.dsv4.wo_a : fused_rope_wo_a_bf16` | R<=32 | same for E<=32; else `fused_rope_inplace(inverse)` + einsum (33..4095) / bmm (>=4096) |
| `tiny_gemm_bf16` router | R<=16 | E<=16 only; else `linear_bf16_fp32` |
| `trtllm_fp4_block_scale_routed_moe` | `do_finalize=False` + fused finalize/all-reduce | `do_finalize=True`, `output` bf16 [E,5120], `tune_max_num_tokens=next_pow2(E)`, `enable_pdl=E<=8192`; then `shared.add_(routed)` + plain all-reduce |
| `moe_fused_gate` | PDL off for M<=8 on SM103 | PDL on (overlap only) |
| logits / argmax | R rows, `row_argmax` | one row (E-1) through lm_head + all-gather; `torch.argmax` |
| DSpark commit (`write_target_hidden_kv`) | 6 rows, `committed_swa_locations` gating | E rows, `f2s[cache_loc]`, no gating, no draft forward |

----------------------------------------------------------------------------------------------
## 8. Riskiest points and how to resolve them
1. **All-reduce implementation by size.** At E >= 1639 the wo_b and MoE all-reduces go to NCCL (`torch.distributed.all_reduce`). Bit-matching needs the same NCCL algorithm/protocol and version.
   - Also, 2-shot pull for 308..1638 rows (the 1K case) is a different kernel family from the push plane used in decode.
   - Trace: NCCL_DEBUG=INFO plus the `_resolve_outplace_all_reduce_method` return value.
2. **GEMM tactics.**
   - MXFP8 linears for E >= 4096 use autotuned tactics.
   - The trtllm MoE tactic for large E is unknown.
   - Every cuBLAS call (`linear_bf16_fp32`, einsum/bmm wo_a, `weights_proj`, `wk`) picks its algorithm by M.
   - Resolution: run with the same flashinfer autotune cache file and record the tactics (flashinfer autotuner logging), or dump GEMM outputs per layer and compare.
3. **The prefill compressor/indexer path is not the decode kernel path** (torch + Triton fake-quant + store), and the c2 garbage writes to slot 0 remain. Reproduce it op for op.
4. **Candidate scheme at layers 24..36 in prefill** vs full top-k in verify. Above 512 c1 positions (N > 512) the selections depend on bf16 sparse logits.
   - Trace: dump `c1_sparse_raw_indices` after layers 20/24/28/32/36 for N=1K and 8K.
5. **hc stats kernels change at 128 and 4096 rows**, and the deepgemm/bf16x3 paths exist only if `deep_gemm.tf32_hc_prenorm_gemm` exists. Trace: check `layer._hc_attn_tf32_parts is not None`.
6. **Chunk sizing (16384) and SWA retention across chunks.** Check the scheduler log `#new-token` per chunk, and that `full_to_swa[req_to_token[r, P-127:P]] >= 0` at chunk k.
7. **Radix-cache prefix hits** change P. Disable them, or flush between reference runs.
