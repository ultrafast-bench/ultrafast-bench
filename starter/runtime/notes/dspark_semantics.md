# DSpark round semantics (SGLang v0.5.21, DeepSeek-V4.1-Flash, bs=1, greedy, TP=4, block_size=5)

Paths below are relative to `reference/sglang/python/sglang/`
(`srt/...`, `kernels/...`). `ds_inference` = `<ckpt>/inference/model.py`, DeepSeek's reference code shipped with the checkpoint.
Notation: `L` = committed sequence length at the start of a round (= `batch.seq_lens`, number of tokens
whose target KV is committed). The anchor ("bonus") token from the previous step sits at position `L`
and has NOT yet been run through the target.

## 0. Resolved configuration (which branches are taken)

| knob | value | where decided |
|---|---|---|
| gamma (draft tokens / round) | 5 (`--speculative-dspark-block-size 5`; ckpt `dspark_block_size`=5 agrees) | `srt/arg_groups/speculative_hook.py:709-741` |
| `speculative_num_draft_tokens` = verify window | gamma+1 = **6** | `speculative_hook.py:727,739`; `dspark_config.py:130-134` |
| `speculative_num_steps`, `eagle_topk` | forced 1, 1 | `speculative_hook.py:660-691` |
| noise/mask token | 128799 (`dspark_noise_token_id`) | `dspark_config.py:271-283`, config.json |
| target capture layers | [37, 38, 39] (`dspark_target_layer_ids`) | `dspark_config.py:293-303`; `srt/model_executor/model_runner_components/spec_aux_hidden_state.py:189-207` |
| markov | rank 256, head type None -> `DSparkV4MarkovHead` ("vanilla") | `dspark_config.py:233-269`; `srt/models/deepseek_v4_dspark.py:884-888` |
| draft stages | 3 (= len(target_layer_ids)); MoE 128 routed experts, top-3 (+1 shared) | `deepseek_v4_dspark.py:827-830,593-606` |
| `sample_from_anchor` | **True** (key absent from config -> default True) | `dspark_config.py:29-31`; `deepseek_v4_dspark.py:825` |
| query rows in draft block | `query_token_num = gamma = 5` (anchor + 4 noise) | `dspark_worker_v2.py:218-219`; `dspark_draft.py:218-219` |
| ragged-verify mode | `SGLANG_RAGGED_VERIFY_MODE` default **"static"** | `srt/environ.py:1383`; `srt/speculative/ragged_verify.py:13-27` |
| confidence head | **None** (not built under STATIC) | `deepseek_v4_dspark.py:566-570,889-891` |
| planner / budget / SPS / STS | all inert: `_budget_planner=None`, `schedule_layout()` returns None, `is_verify_all=True` | `dspark_planner.py:133-139,246-249,358-369,419-420` |
| model_type | flattened to `deepseek_v41` (text_config merged), `hc_pre_from_prev_sublayer=True` | `srt/configs/deepseek_v41.py:23-47` |
| draft attention backend | "dsv4" (MoE draft) | `dspark_worker_v2.py:158,184-187`; `dspark_config.py:26` |
| `SGLANG_SIMULATE_ACC_LEN` | -1 (off) | `environ.py:521` |
| unified_kv | off on CUDA (HIP-only) | `kernels/ops/attention/dsv4/unified_kv_kernels/env_gate.py:12-15` |

Every round verifies all 6 rows. Nothing adaptive. Accept counts are fully determined by greedy argmax.

## 1. One speculative round (decode step) — `DSparkWorkerV2._forward_decode` (`dspark_worker_v2.py:734-984`)

### 1a. Inputs carried from the previous step
`draft_input: DFlashDraftInputV2` with `bonus_tokens [1]` (int64) and `new_seq_lens [1]` = L
(`dspark_draft.py:111-116`, `draft_worker_common.py:111-124`). No hidden states are carried in it
(hidden width 0): all target information reaches the draft only via its KV cache (section 3).

### 1b. Verify window (`dspark_planner.py:822-848`)
```
positions_2d   = L + [0,1,2,3,4,5]                  # [1,6]
verify_cache_loc = req_to_token[req, L : L+6]        # [6] full-pool slot ids (already allocated)
```
The same full-pool slot ids are used by the draft block (first 5) and the target verify (all 6);
draft and target have **separate** KV buffers but share `req_to_token` and the allocator.

### 1c. Draft forward (`DraftBlockProposer._run_forward`, `dspark_draft.py:369-473`)
```
draft_block_ids = [bonus, 128799, 128799, 128799, 128799]      # [1,5] int64  (dspark_draft.py:387-398)
positions       = L + [0..4]                                    # [5]
out_cache_loc   = verify_cache_loc[:5]
ForwardBatch(mode=TARGET_VERIFY, seq_lens=L, spec_info.draft_token_num=5)   (dspark_draft.py:420-438)
```
Model (`DeepseekV4ForCausalLMDSpark.forward`, `deepseek_v4_dspark.py:988-1009`):
```
x = embed_tokens(ids)            # target's VocabParallelEmbedding (TP-sharded, all-reduced) -> [5,5120]
x = x.unsqueeze(1).repeat(1,4,1) # hc_mult=4 -> [5,4,5120]           (forward_embed, :978-986)
pre = None
for s in stages[0..2]:           # DSparkV4Stage = DeepseekV4DecoderLayer(is_nextn=True), V4.1 hc path
    x, pre = s(positions, x, fb, pre)                                  (:730-770)
      # attn:  x_in = hc_combine(x, pre, input_layernorm)  -> DSparkAttention   (no main_x added here!)
      # ffn:   MoE(128 experts, top-3, +shared) with hc_post / hc mix stats
x = hc_combine(x.flatten(1).float(), pre, 4, dtype)  # collapse -> [5,5120]  (:1004-1007)
```
Note stage-0 `main_proj`/`main_norm` are NOT applied in the block forward; they are only used when
writing target-hidden KV (`project_target_hidden`, :932-935). Same in ds_inference: `main_x` only
feeds `DSparkAttention`'s window KV (`model.py` DSparkAttention.forward).

DSparkAttention per stage (`deepseek_v4_dspark.py:252-367`), TP=4 shapes (n_heads 64 -> 16 local,
head_dim 512, rope 64, q_lora 1280, o_groups 8 -> 2 local, o_lora 1024, compress_ratio 0):
```
kv  = wkv(x)                         # [5,512]  -> kv_norm + RoPE(pos) fused into the SWA store
store kv at swa(out_cache_loc)       # draft block KV written into the draft SWA pool (:297-304)
q   = wq_b(q_norm(wq_a(x)))          # [5,16,512]; per-head RMSnorm if q_head_norm (:211-250) + RoPE on last 64 dims; padded to 64 heads
o   = sparse attn over: window = draft-SWA KV of positions [max(0,L-128), L-1] (<=128 rows)
                       + the 5 block rows (ALL 5 visible to every query: non-causal inside block)
      with attn_sink, softmax_scale
o   = inverse RoPE on last 64 dims; grouped wo_a (bf16) -> wo_b (all-reduce) -> [5,5120]
```
Window/visibility: `compute_dspark_window_gather` (prefix = seq_lens_casual[first]-1 = L, context =
min(L,128) offsets L-128..L-1) and `swa_topk_lengths = context + block_size` for every query row
(`kernels/ops/speculative/dspark/dspark_attn_metadata.py:126-162,231-287,450-458`;
`srt/layers/attention/deepseek_v4_backend.py:2089-2111,3890-3909,3973-4000`; SWA_WINDOW=128 at :138).
Matches ds_inference `get_dspark_topk_idxs` (window `min(win,start_pos+1)` + all block entries).

### 1d. Draft head (greedy) — folded path for V4.1
`compute_base_logits` (`deepseek_v4_dspark.py:1025-1044`):
```
h      = stages[-1].norm(x)                     # RMSNorm, eps=1e-20 (cfg rms_norm_eps)
base   = h.bf16 @ lm_head_local.T               # target lm_head shard, [5, 32320] bf16 (models/dspark.py:41-48)
         # SGLANG_DSPARK_FP32_LM_HEAD=0, MARKOV_W2_TP_SHARD=1 -> stays vocab-local, no gather
```
Sequential Markov sampling, 5 steps (`DSparkV4MarkovHead.sample_block_greedy_fused`, :517-540, used
because `supports_sharded_greedy` = dsv41 & tp_shard & bf16 w2, :511-515; folded via
`DsparkDraftSampler.__call__`, `dspark_draft_sampler.py:110-176`; folded_sampling forced False for
this head, :198-200):
```
prev = bonus
for k in 0..4:
    lat  = markov_w1[prev]                         # [1,256]  (replicated embedding, enable_tp=False)
    bias = F.linear(lat.bf16, markov_w2[v0:v1])    # [1,32320] bf16 (w2 bf16: OPT_MARKOV_W2_BF16=1)
    val  = float32(base[k]) + float32(bias)        # per rank shard
    prev = global argmax over 4 shards; ties -> LOWEST global index  (sharded_greedy.py:8-109)
    d[k] = prev
draft_tokens = [d0..d4]                            # [1,5]
```
Eager fallback (no draft graph) is numerically the same: `apply_step_logits` -> `BuildStepLocal`
(fp32 base + fp32(bias)) -> vocab all-gather -> `torch.argmax` (`deepseek_v4_dspark.py:482-509`,
`dspark_draft.py:130-200`). Reference ds_inference uses fp32 lm_head/markov head — SGLang rounds
base logits and markov bias to bf16 first; reproduce SGLang's rounding.
Confidence: not computed (`compute_confidence_tensor` returns None, `dspark_planner.py:251-260`).

### 1e. Target verify (R = 6 rows, `TargetVerifyExecutor.run_non_compact`, `dspark_verify.py:277-323`)
```
verify_ids = [bonus, d0, d1, d2, d3, d4]       # [1,6]  (dspark_worker_v2.py:823-826)
positions  = L + [0..5];  out_cache_loc = verify_cache_loc
forward_mode = TARGET_VERIFY, causal chain (custom_mask None), CaptureHiddenMode.FULL
outputs: next_token_logits [6, 129280] ; hidden_states = aux [6, 3*5120]
```
Target writes KV/SWA/compressor/indexer state for all 6 positions (rejected ones included).
Aux hidden = for layers i in (37,38,39): residual stream **entering** layer i (after any engram,
before attention), mean over the 4 hc copies, concatenated in layer order -> [T, 15360]
(`srt/models/deepseek_v4.py:4472-4477`, `layers/aux_hidden_states.py:69-74`). Same as
ds_inference `main_hiddens.append(h.mean(dim=2))` before `layer(...)`.

## 2. Greedy accept rule, bonus, commit

`accept_greedy_triton` / `compute_dflash_correct_drafts_and_bonus`
(`kernels/ops/speculative/dspark/dspark_accept.py:669-713`, `srt/speculative/dflash_utils.py:869-946`):
```
t[j]        = argmax(target_logits[row j])     j=0..5; ties -> lowest index (row_argmax.py:7)
correct_len = #leading k in 0..4 with d[k] == t[k]          # 0..5
bonus       = t[correct_len]
commit_len  = correct_len + 1                                # (dspark_accept.py:758-771)
new_seq_len = L + commit_len
out_tokens  = [d0..d4, 0];  out_tokens[correct_len] = bonus  # [1,6] (dspark_verify_window.py:846-863)
emitted     = out_tokens[:commit_len] = d[0:correct_len] + [bonus]
```
No cap (`cutoff_verify_lens=None` in static path; `cap_trim_lens=0`). Path taken: with decode cuda
graph on (default), `DsparkVerifyEpilogue` exists (`static_epilogue_supported`: dsv41 & static &
MoE draft & no DP & pp=1, `dspark_worker_v2.py:317-355`) and accept runs inside the verify graph
(`dspark_verify.py:576-589,620-652,743-775`); otherwise eager `accept_and_finalize` (:138-206).
Same math either way.

Commit of draft-side KV (target hidden -> draft SWA), `_static_epilogue` (folded) or
`commit_hidden` (eager) (`dspark_verify.py:354-396,620-652`; `dspark_kv_inject.py:35-160`):
```
for row j in 0..commit_len-1  (positions L..L+commit_len-1, i.e. old anchor + accepted drafts):
    main_x = main_norm(main_proj(aux_hidden[j]))            # [5120]  (ReplicatedLinear 15360->5120, RMSNorm)
    for stage s in 0..2:
        kv_s = s.self_attn.wkv(main_x)                      # [512]  (CommitKvProj, deepseek_v4_dspark.py:937-976)
        draft_SWA[s][swa(loc_j)] = rope(kv_norm_s(kv_s), pos=L+j)  # set_swa_key_buffer_radix_fused_norm_rope
rows j >= commit_len: swa_loc = -1 -> skipped (committed_swa_locations / BuildCommitInjectLayout)
```
The new bonus (position L+commit_len) is not injected; it becomes next round's anchor.

Rollback: there is **no explicit rollback** anywhere in the DSpark path. Correctness relies on
position-addressed overwrite:
- Draft SWA: block rows L..L+4 got noise-input KV in 1c; rows < commit_len are overwritten by the
  commit; rows >= commit_len are stale but lie at positions >= new L, never read (next window ends at
  new L-1) and get rewritten by the next block.
- Target KV / SWA / compressor-state / indexer for rejected positions: also overwritten next round
  (next verify starts at new L). Compressor state rings are position-indexed and widened for spec
  (ratio-2 ring = pow2 >= 2+drafts = 16; SWA ring = 128 + 5) so speculative writes do not clobber
  committed partial state (`srt/mem_cache/deepseek_v4_memory_pool.py:46-66,111-114`). A from-scratch
  runtime must give the same guarantee (only positions < new_seq_len are trusted).
- Engram n-gram history: `ngram_embedding_manager.update_after_verify(verify_ids_2d, commit_lens)`
  commits only the first `commit_len` verify ids (`dspark_worker_v2.py:905-909`).
- `_commit_target_mamba_states_after_verify` is a no-op (not mamba) (`dspark_worker_v2.py:986-998`).

Next-round input: `make_next_draft_input(bonus_tokens=bonus, new_seq_lens=L+commit_len)`
(`dspark_worker_v2.py:968-971`).

### First round after prefill (`_forward_prefill`, `dspark_worker_v2.py:580-684`)
- Target extend over prompt (positions 0..P-1) with aux capture; `next_token = argmax(last row)`.
- Inject target-hidden KV into the draft SWA for prompt positions (all rows given by
  `hidden_states_token_indices`; V4.1 late-layer tail (`late_layer_start = max(kv_source)+1 = 21`,
  `deepseek_v4.py:4316`) may restrict rows to the tail; only the last 128 matter for the draft
  window). No commit gating (`commit_lens=None`).
- No draft forward during prefill (unlike ds_inference, where start_pos==0 forward_spec only seeds
  the window — equivalent effect).
- `draft_input = {bonus = first generated token, new_seq_lens = P}`. Round 1 then uses L = P.

## 3. Draft KV caches / state across rounds
- One draft SWA KV pool (`DeepSeekV4TokenToKVPool`, draft model runner), 3 layers (stage ids 0,1,2),
  MQA head_dim 512 (fp8 nope + bf16 rope layout as the target SWA). No compressor/indexer (ratio 0).
- Contents for committed positions p < L: `rope_p(kv_norm_s(wkv_s(main_norm(main_proj(aux(p))))))`.
  Written at prefill and at every commit. Contents at positions >= L: transient block KV.
- Block KV from the noise block is written every round (1c) before attention reads it.
- Only the last 128 committed positions are ever read. No other draft state crosses rounds
  (no RNN/hidden carry; `DFlashDraftInputV2.hidden_states` is empty; markov head is stateless —
  its first `prev` is the anchor/bonus token).

## 4. Accept counting / output (`managers/scheduler_components/batch_result_processor.py:745-819`)
- `GenerationBatchResult.accept_lens = commit_lens` (= correct_len+1), `next_token_ids` = out_tokens
  flattened with stride 6 (`dspark_worker_v2.py:972-984`).
- Per round: `req.output_ids += out_tokens[:commit_len]`; `req.spec_verify_ct += 1`;
  `num_correct_drafts = accept_len - 1` (`num_non_draft_tokens_per_req = 1`, `managers/utils.py:84`).
- Prefill does not increment `spec_verify_ct`; its first token counts in `completion_tokens`.
- meta_info (`managers/tokenizer_manager.py:2955-2985`): `spec_verify_ct` = #decode rounds;
  `spec_accept_length = completion_tokens / spec_verify_ct`;
  `spec_accept_rate = spec_num_correct_drafts / (spec_verify_ct * 5)`;
  `spec_num_correct_drafts = Σ correct_len`.
- Output tokens per round = `commit_len` in [1, 6]. Finish handling (`schedule_batch.py:1919-1959`):
  stop-string > EOS/stop-token > max_new_tokens; a round crossing EOS/max_new_tokens is trimmed
  (`finished_len`), so completion_tokens may be < Σ commit_len; the last round still counts in
  `spec_verify_ct`.
  Expected identity for a run with no truncation: `completion_tokens = 1 + Σ_rounds commit_len`.

## 5. Pseudo-code of one round (bs=1, TP=4, per rank)
```
# state: L, a (=bonus), draft_swa[3], target caches
loc  = req_to_token[r, L:L+6]                                   # [6]
# --- draft ---
ids  = [a, M, M, M, M]   (M=128799) ; pos = L+[0..4]            # [5]
x    = embed(ids).repeat_hc(4)                                  # [5,4,5120]
for s in 0..2:   x = stage_s(x, pos)  # attn: KV(block)->draft_swa[s][loc[:5]]; Q[5,16,512];
                 # keys = draft_swa[s][pos L-128..L-1] ∪ block(5), non-causal in block, sink
h    = norm_final(hc_collapse(x))                               # [5,5120]
base = bf16(h @ W_lm[shard].T)                                  # [5,32320] per rank
p = a; for k in 0..4: p = argmax_global(fp32(base[k]) + fp32(bf16(W2[shard] @ W1[p]))); d[k]=p
# --- verify ---
ids6 = [a, d0..d4]; pos6 = L+[0..5]
logits[6,129280], aux[6,15360] = target(ids6, pos6, loc)        # causal; writes caches for all 6
t = argmax(logits, -1)                                          # [6], lowest-index ties
c = leading_matches(d[0:5], t[0:5])                             # 0..5
bonus = t[c]; n = c + 1
emit d[0:c] + [bonus]
for j < n: main_x = main_norm(main_proj(aux[j]))
           for s: draft_swa[s][loc[j]] = rope_{L+j}(kv_norm_s(wkv_s(main_x)))
ngram_history.commit(ids6[:n])
L += n ; a = bonus ; verify_ct += 1
```

## 6. Nondeterminism / config-dependent discrete decisions
- **None adaptive under defaults**: static mode => fixed R=6, no confidence head, no SPS/STS
  budget, no `align_verify_tokens_to_graph_tier`. These activate only with
  `SGLANG_RAGGED_VERIFY_MODE=cap-accept|compact` (which also *require* a confidence head — the
  ckpt flag `enable_confidence_head` is absent; `build_dspark_v4_confidence_head` would warn and
  enable it) (`dspark_planner.py:139-150`, `deepseek_v4_dspark.py:566-590`).
- `SGLANG_SIMULATE_ACC_LEN>0` would override correct_len (off: -1).
- Greedy draft: deterministic given logits; draft and verify argmax ties -> lowest index. Possible
  divergence sources are only numerical: bf16 rounding of draft base logits & markov bias, MoE
  kernel/all-reduce order, fp8 KV quantization of draft SWA, cuda-graph vs eager kernels (folded vs
  eager accept compute the same function; target argmax `row_argmax` used if logits are fp32 —
  `dspark_accept.py:669-688`).
- cuda graph availability changes which code runs (folded draft sampler, verify epilogue) but not
  the discrete rule. Draft graph is disabled if <1 GB free after target init
  (`dspark_worker_v2.py:476-483`) -> eager path (same rule).
- Overlap scheduling (default on): an extra speculative round may run after finish; its tokens are
  discarded and it does not change emitted tokens.

## Open ambiguities
1. Whether the target `lm_head` has a quant_method (fp8 ckpt) — affects the draft base-logit
   kernel (`models/dspark.py:44-46`); assumed unquantized bf16.
2. Target verify logits dtype (fp32 vs bf16) — only changes argmax kernel choice, not tie rule.
3. Exact V4.1 late-layer tail row selection at prefill (which prompt rows get injected) — irrelevant
   if >=128 last positions are injected, which the "Decode reaches back at most SWA_WINDOW" comment
   (`deepseek_v4.py:4440`) implies; not verified in the tail builder.
4. `hc_combine` with `prev_pre=None` at stage 0 (identity pre-mix?) — all 4 hc copies are equal
   after `forward_embed`, so any convex mix gives the same input; not traced into the mhc kernel.
