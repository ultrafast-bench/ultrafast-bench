# DSV4.1 attention backend: notes (SGLang v0.5.21, TARGET_VERIFY R=6 / DECODE R=1)

Scope: bs=1, TP=4, SM100/SM103, CUDA graph, default env, L < 512. Source only (no trace).
Prefixes: `B`=`srt/layers/attention/deepseek_v4_backend.py`, `GV`=`srt/layers/attention/graph_variants.py`,
`P`=`srt/mem_cache/deepseek_v4_memory_pool.py`, `MK`=`kernels/ops/attention/dsv4/metadata_kernel.py`,
`AK`=`kernels/ops/attention/dsv4_attn_metadata_kernels.py`, `DM`=`srt/layers/attention/dsv4/metadata.py`,
`IX`=`srt/layers/attention/dsv4/v41_indexer/`, `SP`=`srt/layers/attention/dsv4/dsv41_sparse.py`,
`M`=`srt/models/deepseek_v4.py`, `J`=`kernels/jit/csrc/deepseek_v4/`. All paths under `python/sglang/`.

Notation: `L` = committed length before the round (verify: `forward_batch.seq_lens`; the 6 verify
tokens are at positions `L..L+5`). Decode: `Ld` = `forward_batch.seq_lens` *including* the current
token (position `Ld-1`). Row `i` of verify: `pos_i = L+i`, `len_i = L+i+1` ("seq_lens_casual").
`loc[p] = req_to_token[req, p]` = full-pool slot of position p. `PS=256`. `r` = req_pool_idx.

## 0. Corrections to earlier notes
- c2 compressor-state ring with spec R=6 is **8**, not 16: `1 << (6+1).bit_length()` (`P:46-55`). dspark_semantics.md §2 is wrong; dsv4_kernel_path.md §3.4 is right.
- `swapab_attention` returns `[R,16,512]` bf16 (`decode_attention_sm100.py:126,197`), not a 64-head pad; the
  model then does `o[:, tp_slice]` with `tp_slice=slice(0,16)` (`M:2368`).
- Verify **does** run the indexer (variant `candidate_unfiltered`); decode at L≤512 does not (`candidate_all`). §2.
- For every compressed length ≤ 512 the indexer top-k is the **trivial path**: output = all positions in
  ascending order, logits ignored (`J/topk_v2.cuh:143-156, 314-315, 375-376`). So verify selection ==
  decode's `fill_all_compressed_indices`, bit-for-bit. Logits kernels still run (and must, if we mirror launches).

## 1. Metadata: host Raw struct -> in-graph expansion

### 1.1 Host side (`init_forward_metadata_out_graph`, `B:2122-2315`)
Graph bucket keyed by bs (=1). Host fills a Raw struct and `copy_`s it into the captured one (`B:2646-2663`):
```
# DECODE (B:2201-2219, 1317-1332): DSV4RawDecodeMetadata
raw.req_pool_indices[:1] <- [r];  raw.seq_lens[:1] <- [Ld];  raw.out_cache_loc[:1] <- [loc[Ld-1]]
# TARGET_VERIFY (B:2247-2284, 1715-1764; ragged_layout=None since mode=static): DSV4RawVerifyMetadata
raw.req_pool_indices <- [r]; raw.seq_lens <- [L]; raw.out_cache_loc[:6] <- loc[L:L+6]
raw.extend_seq_lens = extend_seq_lens_buffer[:1] (=6, filled host-side B:1734); c128 meta None
```
Captured buffers are the *capture-time* tensors: verify `out_cache_loc` is int32 `zeros(6)` (`B:2140`),
decode `zeros_like(seq_lens)`; `copy_` casts (`B:1018-1032, 1040-1043`). No other host work for us.

### 1.2 In-graph (`init_forward_metadata_in_graph`, `B:2022-2111`), recorded in the captured graph
```
md = make_forward_metadata_from_raw_verify(raw)   # B:1804-1890  (decode: ..._raw_decode B:1892-1944)
for ratio in (1,2):  if skip_low_ratio_indexer(ratio):          # decode/candidate_all only
    fill_all_compressed_indices(core.page_table, core.sparse_topk_lengths(ratio),
        core.sparse_page_indices(ratio), compress_ratio=ratio, page_size=256, raw_indices=None)   # MK:44
core.swa_out_cache_loc = full_to_swa_index_mapping[forward_batch.out_cache_loc].to(int32)        # B:2075-2079
if decode: md.low_ratio_req_indices = req_pool_indices.to(int64); md.low_ratio_pos_i64 = positions.to(int64)  # B:2082-2087
```
`make_forward_metadata_from_raw_verify` (static branch, `B:1834-1890`):
```
seq_lens = raw.seq_lens + 6                                                 # [1] -> L+6
seq_lens_casual = seq_lens[:,None] + arange(-5, 1, int32)   -> flatten      # [6] = L+1..L+6  (B:3803-3819)
req_rep = req_pool_indices[arange(1).repeat_interleave(6)]                 # [6] = r
core = make_core_attn_metadata(req_to_token, req_rep, seq_lens_casual,
         max_seq_len=MAX_SEQ_LEN_FOR_CAPTURE (= req_to_token.shape[1], B:1137), out_loc=raw.out_cache_loc,
         need_compress=True, num_groups=1)
c1_indexer_metadata = init_forward_metadata_indexer(core, compress_ratio=1)  # B:1272-1315
c2_indexer_metadata = init_forward_metadata_indexer(core, compress_ratio=2)
# has_c4/has_c128 False -> indexer_metadata=None, c4/c128 compress metadata None
```
Decode: identical with `seq_lens_casual = raw.seq_lens` ([Ld]) and `req_rep = req_pool_indices`.

### 1.3 `make_core_attn_metadata` (`B:3821-3971`) — `small_metadata` path is taken
Gate (`B:3835-3844`): not prefill, cuda, rows ≤384, `out_loc.numel()==rows`, `low_ratios==(1,2)`,
`present_ratios=={1,2}`, cp=1, `request_window is None` (encoder/decoder bounded replay default False,
`srt/arg_groups/fields/exec_.py:92-100`). All hold.
```
# (a) AK:613 build_page_table_positions_small -> Triton _small_page_table, grid (rows, cdiv(NP,256))
NP = cdiv(MAX_SEQ_LEN_FOR_CAPTURE, 256)
seq_lens_casual[i] = len_i (int32);  positions_casual[i] = len_i-1
swa_topk_lengths[i] = min(len_i, 128)
page_table[i, p]   = req_to_token[r, p*256] // 256      # int32 [rows, NP]; pages past L read whatever is there
# (b) AK:544 BuildCausalSwaPageIndices (Triton _causal_swa_page_indices_kernel AK:509), width 128 (already %64)
swa_page_indices[i, k] = full_to_swa[ loc[pos_i - k] ]  if 0 <= pos_i-k  (k<128)  else -1     # int32 [rows,128]
#   NOTE order: k=0 is the NEWEST position (descending). _pad_last_dim is a no-op (128).
# (c) MK:324 build_low_ratio_metadata(seq_lens_casual, out_loc, index_topk=512) -> Triton _low_ratio_metadata MK:281
c1_out_loc[i]  = int64(out_loc[i])                                  # i.e. loc[pos_i]
c2_out_loc[i]  = (len_i even) ? out_loc[i] >> 1 : -1                # int64
c1_len[i]      = max(len_i, 1);          c2_len[i] = max(len_i >> 1, 1)          # *_topk_lengths_clamp1, int32
c1_sparse_len[i] = min(c1_len[i], 512);  c2_sparse_len[i] = min(c2_len[i], 512) # *_sparse_topk_lengths
c1_sparse_page_indices = c2_sparse_page_indices = full((rows, 512), -1, int32)  # PADDED = cdiv(512,64)*64
# (d) init_compression_metadata(..., low_ratio_buffers) B:680-737: just binds (c) [no c4/c128 kernel]
# (e) init_flashmla_related B:813-871: binds sparse buffers; creates FlashMLASchedMeta objects (unused by swapab)
```
Torch equivalent for our runtime (device-resident `L`, page-aligned slots):
```
len = L + arange(1,7)                         # verify; decode: tensor([Ld])
pos = len - 1
k   = arange(128); off = pos[:,None] - k
swa_idx = where(off>=0, f2s[loc_tab[off.clamp_min(0)]], -1).int()   # loc_tab = req_to_token[r]
swa_len = len.clamp_max(128).int()
c1_out = loc_tab[pos].long();  c2_out = where(len%2==0, loc_tab[pos]>>1, -1)
c1_len = len.clamp_min(1);  c2_len = (len>>1).clamp_min(1)
j = arange(512)
c1_idx = where(j < c1_len.clamp_max(512)[:,None], loc_tab[j], -1)          # == pt[j>>8]*256 + (j&255)
c2_idx = where(j < c2_len.clamp_max(512)[:,None], loc_tab[2*j]>>1, -1)     # == pt[j>>7]*128 + (j&127)
```
The two `c*_idx` identities require page-aligned allocation: `loc[p] = page[p//256]*256 + p%256`
(the kernels derive slots from `page_table`, not from `req_to_token` element-wise). Never use slot 0
(page 0 is the dummy: `out_loc==0` = padded row in c1/c2/index-K kernels, `J/c1.cuh:167,191`, `J/c2.cuh:100`).

### 1.4 Low-ratio indexer metadata (`init_forward_metadata_indexer`, `B:1272-1315`; `DM:178-295`)
```
index_page_size = pool.get_index_k_page_size(r) = 128     # DSV41_INDEX_PAGE_SIZE, P:493-503 (DeepGEMM paged sparse on SM100)
pt_idx = expand_index_page_table(core.page_table, full_page_size=256, compress_ratio=r, index_page_size=128)  # DM:393
#   r=1: blocks_per_page=2 -> pt_idx[b, 2p+q] = pt[b,p]*2+q   (torch ops, int32 [rows, 2*NP])
#   r=2: blocks_per_page=1 -> pt_idx = pt (same tensor)
PagedIndexerMetadata(page_size=256, compressed_page_size=128, page_table=pt_idx,
    compressed_seq_lens = c{r}_len (clamp1, NOT clamped to 512), use_topk_v2=True (sgl-kernel + SGLANG_OPT_USE_TOPK_V2),
    force_deep_gemm_metadata=False, use_prefill_cuda_graph=False, compress_ratio=r)
__post_init__ (DM:206-295):
  deep_gemm_metadata = sglang.kernels.ops.attention.dsv4.get_paged_mqa_logits_metadata(   # JIT (OPT_USE_JIT_INDEXER_METADATA)
        c{r}_len.int().unsqueeze(-1) [rows,1], 128, deep_gemm.get_num_sms())             # -> int32 [num_sms+1, 2]
  rows_per_chunk = None    (budget None under capture, DM:297-319)
  topk_metadata = sglang.kernels.ops.attention.dsv4.plan_topk_v2(c{r}_len)               # [rows+1, PLAN_INTS] int32
max_compressed_seq_len = pt_idx.shape[1] * 128     # = NP*256 for r=1, NP*128 for r=2 (DM:325)
```
Built in **both** decode and verify graphs (decode never consumes them at L≤512).

### 1.5 Not used in this config
c4/c128 metadata, `_init_compression_metadata_triton`, flashmla tile-sched metadata (only the
`flash_mla_with_kvcache` fallback reads it), DSpark draft window gather (`ComputeDsparkWindowGather`,
`BuildDsparkSwaPageIndices`: draft backend only, `B:2091-2111, 3973-4000`), request window, late-layer tail.

## 2. Graph variants (`GV:62-146`; `srt/model_executor/runner_utils/capture_mode.py:73-90`)
- Built per capture mode. limits: `candidate_all = index_topk*min(ratios) = 512`, `candidate_c2_all = 1024`,
  `candidate_unfiltered = span = candidate_topk_blocks*candidate_block_size = 2048*8 = 16384`, else `candidate_filtered`.
- **DSPARK target verify** (`capture_forward_mode=TARGET_VERIFY`, `GV:117-130`): `candidate_all/c2_all` are
  NOT created ("verify needs per-query causal top-k"). `select`: `max(seq_lens_cpu)` (=L) or
  `spec_info.candidate_max_seq_len_upper_bound` (`dspark_verify.py:333-336`), plus `verify_extra_tokens=6`
  -> ≤16384 -> **`candidate_unfiltered`**.
- **Plain decode** (non-spec run, capture mode DECODE): `max(seq_lens_cpu)=Ld ≤ 512` -> **`candidate_all`**.
- Semantics: `skip_low_ratio_indexer(r)` = variant=="candidate_all" or (=="candidate_c2_all" and r==2);
  `skip_candidate_filtering()` = variant in {all, c2_all, unfiltered}. Variant is a capture-time global, baked in.

| | decode `candidate_all` | verify `candidate_unfiltered` |
|---|---|---|
| in-graph `fill_all_compressed_indices` (r=1,2) | yes (`B:2041-2052`) | no |
| compressor + index-K store (layers 2,8,14,20) | yes | yes |
| indexer (`wq_b`, `index_q_rope_pack_weights`, `fp8_fp4_paged_mqa_logits`, `topk_transform_paged_v2`) at 2,8,14,20,24,28,32,36 | **no** (`B:3096-3097` returns) | **yes**, full top-k at every index layer (`B:3098-3109` -> `FullTopKIndexer.topk_decode`) |
| layer-20 candidate publish / 24..36 consume | no | no (`is_source=is_consumer=False`); the 2048-block schedule is never built |

`fill_all_compressed_indices` (`MK:9-62`, grid=(rows,), BLOCK=512):
`spp=256//r; out[i,j] = j<min(len,512) ? page_table[i, j//spp]*spp + j%spp : -1` (writes cols <512).

## 3. `forward_low_ratio_sources` (`B:2692-2749`), called from `_forward_prepare_low_ratio_multi_stream` (`M:1474-1536`)
Taken for ratio 1/2 layers on Blackwell for decode, and for verify since `wq_b` is cutedsl MXFP8 (`M:2136-2147`).
Order on streams: main `wqkv_a` -> [sources stream] compressor (`run_indexer=False`, only if `layer.compressor`)
-> main `q_lora`, `q_b`(q_rope_store into q_padded) -> [sources] indexer (`run_compressor=False`, only if
`layer.indexer`) -> [kv stream] SWA store -> join -> attention. `x` = post-norm bf16 attention input `[R,5120]`
(not the MXFP8 copy); `q_lora` = normalized bf16 `[R,1280]`.
`req, pos`: decode -> hoisted `md.low_ratio_req_indices / low_ratio_pos_i64` (int64 `[1]`); verify ->
`token_req_indices(fb)` = `repeat_interleave(req_pool_indices.long(), 6)` and `pos = forward_batch.positions` (`SP:61-74`).
Compressor dispatch (`B:2787-2816`): decode -> `_low_ratio_compress_decode` -> fused (draft_len=1);
verify -> static fused branch `_low_ratio_compress_fused(..., draft_len=6)` (rows == bs*6, mode static).

### 3.1 `_low_ratio_compress_fused` (`B:2875-2945`)
```
freqs = torch.view_as_real(layer.freqs_cis).flatten(-2)       # fp32 [max_pos, 64] (YaRN, theta 160000)
kv_cache = pool.get_extra_key_buffer(L_id)   # uint8 [pages, page_bytes] (see §5); page_size = pool.get_extra_key_page_size
layout = KVLayout.V4
# ratio 1 (layer 20):
kvp = layer.compressor.wkv(x)                                  # nn.Linear bf16 5120->512 (F.linear/cuBLAS), bf16 [R,512]
latent = sglang.kernels.ops.attention.dsv4.low_ratio_compress.c1_decode_norm_rope_store(
    kvp, compressor.norm.weight.data, pos, core.raw_out_loc, compressor.norm.eps, freqs, kv_cache,
    page_size=256, layout=V4)             # RMSNorm fp32, RoPE at pos, fp4 fake-quant, V4 fp8 store at slot out_loc; skip out_loc<=0
out_loc = core.c1_out_loc                                       # int64
# ratio 2 (layers 2, 8, 14):
st = pool.get_attention_compress_states(L_id)                  # CompressStatePool, ring_size 8 (spec) / 2 (no spec)
kvs = layer.compressor.project_fused(x) = sglang.kernels.ops.gemm.bf16_fp32.linear_bf16_fp32(x, wkv_gate.weight)  # fp32 [R,1024] kv|score
latent = c2_decode_norm_rope_store(kvs, st.kv_score_buffer.kv_score, compressor.norm.weight.data, pos, req,
    core.raw_out_loc, compressor.norm.eps, freqs, kv_cache, page_size=128, ring_size=st.ring_size,
    draft_len=6 (verify) | 1 (decode), layout=V4)
out_loc = core.c2_out_loc
# index-K (all four kv sources have indexer.owns_k):
k = layer.indexer.forward_wk(latent)       # small_gemm_bf16.n128k512_gemm_bf16(latent, wk.weight) for 1<=R<=32 -> bf16 [R,128]
sglang.kernels.ops.attention.dsv4.fp4_indexer_rope.index_k_norm_rope_pack_store(
    k, indexer.k_norm.weight.data, indexer.k_norm.eps, freqs, pos, out_loc,
    pool.get_index_k_with_scale_buffer(L_id), ratio=r)   # uint8 [pages, 128*68]; skips loc 0 and -1; RoPE at pos & ~(r-1)
```
c2 kernel semantics (`J/c2.cuh:48-130,185-232`), per row (verify grid = (6 rows, bs)):
```
if raw_out_loc == 0: inert
ring_row(p) = r*ring + p % ring
partner = (verify and blockIdx.x>0) ? kvs[row-1] : state[ring_row(pos-1)]
if pos even: state[ring_row(pos)] = kvs[row]; return      # latent NOT written (garbage), index-K skipped via out_loc=-1
else: pooled = softmax-over-2(score) weighted kv (partner, self) -> RMSNorm -> rope at pos-1 (bf16 round)
      -> fp4 fake-quant -> V4 store at slot raw_out_loc >> 1; latent (pre-RoPE, post-norm bf16) returned
```
So verify writes state rows for every even position in L..L+5 (rejected ones too) and reads the ring only
for row 0. Rows ≥ new L are rewritten next round; ring 8 > 6 keeps committed rows intact.

### 3.2 Indexer (verify only; `B:3073-3109` -> `IX/full_topk.py:93-129` -> `IX/scoring.py:96-137`)
```
md_r = c1_indexer_metadata if r==1 else c2_indexer_metadata
q, _ = layer.indexer.wq_b(q_lora)                     # ReplicatedLinear fp8 (MXFP8 cutedsl), 1280->32*128, bf16 [6,4096]
q = q.view(6, 32, 128)
w_raw = indexer.head_weights_raw(x)                   # n32k5120_gemm_bf16(x, weights_proj.weight) bf16 [6,32] (R<=32)
q_fp4, q_sf, w = fp4_indexer_rope.index_q_rope_pack_weights(q, view_as_real(layer.freqs_cis).flatten(-2), pos,
                                                            w_raw, 128**-0.5 * 32**-0.5)
q_fp4 = q_fp4.view(6,1,32,64) int8;  q_sf = q_sf.view(6,1,32) int32;  w fp32 [6,32]
k_cache = pool.get_index_k_with_scale_buffer(L_id).view(pages, 128, 1, 68)      # source layer's pool (layer_mapping)
logits = index_logits.deep_gemm_fp4_paged_mqa_logits((q_fp4,q_sf), k_cache, w, md_r.compressed_seq_lens,
           md_r.page_table, md_r.deep_gemm_metadata, md_r.max_compressed_seq_len)
         # = deep_gemm.fp8_fp4_paged_mqa_logits(q, k_cache, w, sl.int()[:,None], pt_idx, sched, max_len, False)
topk_transform_paged_v2(logits, md_r.compressed_seq_lens, md_r.page_table,
    core.c{r}_sparse_page_indices [6,512] (out), 128, md_r.topk_metadata, None)   # IX: dsv4/indexer.py:446-485
```
Layers 24/28/32/36 read layer 20's index-K pool (`source_layer_of`, `P:1631-1658`). Each index layer
overwrites the shared `c{r}_sparse_page_indices`; for len ≤512 every writer produces the same trivial
result `[slot(0), ..., slot(len-1), -1...]` (see §1.3 `c*_idx`).

## 4. Attention core
### 4.1 SWA write (`M:1350-1387` -> `P:1984-2022`), all R rows before attention, on `alt_streams[0]`
```
swa_loc = backend.get_swa_out_cache_loc(fb)  = core.swa_out_cache_loc   # int32 [R] = f2s[out_cache_loc] (B:3227-3250)
kv = qkv_a[:, 1280:]                                                     # bf16 [R,512] strided view of wqkv_a output
sglang.kernels.ops.attention.dsv4.elementwise.fused_k_norm_rope_flashmla(
    kv=kv, kv_weight=kv_norm.weight.data, eps=self.eps, freqs_cis=self.freqs_cis (complex; viewed real inside),
    positions=positions, out_loc=swa_loc, kvcache=pool.get_swa_raw_buffer(L_id) (uint8 [pages,149760]),
    page_size=256, layout=V4)                 # J/main_norm_rope.cuh: skips out_loc<0 only (slot 0 is written!)
```
Backend `store_cache` is not used (`save_kv_cache=False`, `M:2339-2352`).

### 4.2 `swapab_attention` (`B:3383-3409`; `kernels/ops/attention/dsv4/decode_attention_sm100.py:107-210`)
```
q4      = q_padded.unsqueeze(1)                    # bf16 [R,1,64,512]; heads 16..63 zero (md.q_pad_buffer)
swa     = pool.get_swa_key_buffer_radix(L_id)      # [pages,149760] viewed float8_e4m3fn (store uint8 != dtype)
swa     = swa[:, :256*584].view(pages, 256, 1, 584)
if r in (1,2):
  ext   = pool.get_extra_key_buffer(L_id)          # c1 pool (layers 20-39) / c2 pool layer slot of source (2-19)
  ext   = ext[:, :ps*584].view(pages_e, ps, 1, 584)            # ps = 256 (c1) / 128 (c2)
  eidx  = core.c{r}_sparse_page_indices.unsqueeze(1)          # int32 [R,1,512]
  elen  = core.c{r}_sparse_topk_lengths                        # int32 [R]
else: ext = eidx = elen = None                                 # layers 0, 1
o = swapab_attention(q4[..., :16, :],                         # [R,1,16,512] (non-contiguous view, stride(-1)=1)
        swa, core.swa_page_indices.unsqueeze(1) [R,1,128], core.swa_topk_lengths [R],
        attn_sink = layer._local_attn_sink(64) fp32 [64] (16 real, rest 0),
        ext, eidx, elen)                                       # -> bf16 [R,16,512]
```
Inside: `partial_gluon[(R, nt)]` with BT=64, `nk=128 -> kt=2`, `ne=512 -> +8` (nt=10; ratio 0: nt=2, extra=kv
aliases), SCALE=512^-0.5, COMPENSATE/SWAP_AB True, V4 data 576/scale 8/tile 64; fp32 partial `[R,nt,16,512]`,
max/sum `[R,nt,16]`; then Triton `_combine[(R,16,512//bd)]` (bd=64 if ne else 512) adds the sink once,
no inverse rope (`inv_rope=None`). Index arrays are flat slots into `pages*page_size` rows (KTOKENS/ETOKENS bounds).
Gate: `is_dsv41 and is_sm100 and can_use_swapab_attention` (R≤8, 16 heads, bf16, 512, kv last dim 584).

## 5. Pool tensors (target `DeepSeekV4TokenToKVPool`, `P:873-1172`; constructed `kv_cache_configurator.py:1340-1400`)
Inputs: `full_size` (=full_max_total_num_tokens), `swa_size`, `num_req_slots` (=req_to_token.shape[0]),
`kv_layout=V4` (`SGLANG_DSV4_KV_LAYOUT="v4"`, compressed layout -> V4, `P:135-158`), dtype fp8_e4m3 (store uint8).
`V4.page_bytes(ps) = ceil(ps*584/576)*576`: ps=256 -> 149760; ps=128 -> 74880 (`kv_layout.py:18-60`).
Physical pages of a KV pool: `ceil((size + 256) / ps)` (`P:127-132`).

| tensor | count | shape / dtype | notes |
|---|---|---|---|
| SWA `swa_kv_pool.kv_buffer[l]` | 1 per layer of the stage (40 (not verified: 43 if compress_ratios lists MTP)) | uint8 `[ceil((swa_size+256)/256), 149760]` | addressed by swa slot = `f2s[full_loc]` |
| `full_to_swa_index_mapping` | 1 | int64 `[full_size + 256 + 1]`, last = -1 (`allocator/swa.py:99-107`) | allocator writes `f2s[full]=swa` |
| c1 KV `kv_pools[1].kv_buffer[0]` | 1 (layer 20) | uint8 `[ceil((full_size+256)/256), 149760]`, page 256 | slot = full_loc |
| c2 KV `kv_pools[2].kv_buffer[k]` | 3 (layers 2,8,14) | uint8 `[ceil((full_size//2+256)/128), 74880]`, page 128 | slot = full_loc>>1 |
| index-K c1 `index_pools[1]` | 1 | uint8 `[((full_size+256)+129)//128, 128*68=8704]` | page 128: `[128*64 B e2m1 | 128*4 B ue8m0]`, rne=True (`P:1462-1474, 548-585`) |
| index-K c2 `index_pools[2]` | 3 | uint8 `[((full_size+256)//2+129)//128, 8704]` | slot = full_loc>>1 |
| c2 state `compress_state_pools[l]` | 3 (2,8,14) | fp32 `[roundup2(num_req_slots*ring + ring + 1), 1024]`, zero-init | ring=8 spec / 2 plain; row `r*ring + pos%ring` (`P:1581-1596`, `deepseek_v4_compress_state.py:169-188`) |

No c4/c128 pools, no indexer compress-state, no c1 state. `layer_mapping` (`P:1639-1658`): layers 3-7->c2[0],
9-13->c2[1], 15-19->c2[2], 21-39->c1[0]. `present_ratios=(1,2)`.

Draft (DSpark) pool: same class, `compression_ratios=[0]*3`, `kv_source_layers=[]` (`kv_cache_configurator.py:1351-1358`):
only 3 SWA buffers `[ceil((swa_size+256)/256),149760]` uint8 V4; no compressed/index/state pools.
SWA mapping: the target allocator's `full_to_swa_index_mapping` is registered on the draft pool unless
`draft_swa_full_capacity` (identity) (`kv_cache_configurator.py:2139-2176`) (not verified: which branch for DSpark).

Minimal runtime allocation (one request, slots we choose): reserve page 0 (slot 0 = dummy);
give the request full pages 1..k with `loc[p] = (1 + p//256)*256 + p%256`; use `f2s = identity` on
`[0, (k+1)*256)` (swa_size = full_size = (k+1)*256 works: kernels only see swa slot ids); `req_to_token[r]`
width `W` -> `NP = cdiv(W,256)` columns of page_table. k=1 suffices for L<200; k=2 for <512.

## 6. Per-step device recompute from L (verify, bs=1), summary
```
pos6 = L + arange(6); len6 = pos6+1; loc6 = loc_tab[pos6]
out_cache_loc = loc6 (int64); swa_out = f2s[loc6].int()
swa_idx/swa_len, c1/c2 out_loc, c*_len, c*_sparse_len, c*_idx       # §1.3 formulas
pt = loc_tab[0::256][:NP] // 256 (int32, broadcast to 6 rows); pt_idx1 = expand(pt, r=1); pt_idx2 = pt
dg_meta_r = get_paged_mqa_logits_metadata(c{r}_len.int()[:,None], 128, num_sms); topk_meta_r = plan_topk_v2(c{r}_len)
req6 = full(6, r, int64)
```
Decode: same with `len=[Ld]`, ring 2 (no spec), c*_idx via `fill_all_compressed_indices`.

## Open questions
1. Exact page_table width `NP` (= cdiv(req_to_token.shape[1],256)) only changes `max_compressed_seq_len`
   (logits width) and the deep_gemm schedule; selection is trivial for len≤512 so bits should not depend on
   it, but `fp8_fp4_paged_mqa_logits` reads `pt_idx` columns up to the width -> keep them valid page ids.
2. SWA layer count (40 vs 43) and whether `positions`/`seq_lens` graph buffers are int32 or int64 (not verified).
3. DSpark draft SWA mapping branch (shared target mapping vs identity) (not verified).
4. `latent` rows for even-position c2 tokens are uninitialized (`new_empty`); harmless (index-K store
   skipped) but `n128k512_gemm_bf16` still reads them — NaN-safe only because results are discarded.
