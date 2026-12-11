# Blocks and interfaces (DeepSeek-V4.1-Flash, TP=4, DSpark)

One speculative round = one CUDA graph per rank, a single chain of kernel nodes in this block order:

```
KI -> KD -> KDH -> KE -> (KA_0, KM_0) ... (KA_39, KM_39) -> KH -> KT   (KT tail-launches the graph again)
```

R = rows per round: the draft runs R_D = 5 rows (anchor + 4 noise tokens, `dspark_block_size`), the target
verifies R_V = R_D + 1 = 6 rows (anchor + 5 drafts). Both are fixed per graph (`engine/state.py`: `R_D`, `R_V`).

The starter's block bodies are the SGLang v0.5.21 kernel sequence for each part of the model, issued in order on one
stream (`engine/blocks.py`, kernel entry points in `engine/kern.py`). Only the bodies change; the interfaces below
(inputs, outputs, weights, sync points) and the block order stay fixed.

**Runtime vs blocks.** The block boundaries as they are in this file, including every row of the table "Kernels
that straddle a natural block boundary" at the end, are the interface. Runtime (restored at evaluation):
`engine/round.py` (round driver: block order, per-round context, trace instrumentation), `engine/tail.py` (the runtime
tail of KT: output record, round counter, stop flag, relaunch), `engine/engine.py`, `engine/rt.py`, `engine/state.py`, `engine/kern_rt.py` (the runtime's kernel
bindings, also used by prefill and KT), `engine/prefill.py`, `engine/run.py`, `engine/server.py`, `engine/paths.py`,
`csrc/nmb_rt.cu`, and weight loading (`weights.py`, `ckpt.py`, `isolate.py`, `engram_tables.py`).
The authoritative restore list is `frozen_files.json`. Optimizable: `engine/blocks.py` and `engine/kern.py` (which starts as a re-export of
`kern_rt.py`), plus new kernel sources. Prefill (eager, SGLang's extend kernels) only produces the decode start state
and is not timed; KT is part of the round, is timed, and its body (`block_kt`, `kt_prepare` in `engine/blocks.py`) is
optimizable like any other block.

## Kernel count

There is no limit on the number of kernels per block; fusing a block into a few kernels (or one) is the goal. The
starter uses about 35 kernel nodes per layer (`<out>.graph_audit.json` lists the nodes of every block).

All tensors named `S.*` are static (allocated in `engine/state.py` before capture); activations passed
between blocks inside a round live in the graph's private pool, allocated once at capture.

An empty block is permitted when its work is fused into an adjacent block while preserving the interfaces,
synchronization and execution order. Numerical equivalence uses the tolerances in `TESTS.md`; byte identity and
identical router/index decisions are diagnostic.

## One-time hooks: weight re-layout and workspace

The engine calls two optional functions of `engine/blocks.py` once, after weight loading and before any capture:

- `prepare_weights(c)`: re-lay out weights for your kernels. Lossless only (reorder, pad, concatenate, precompute
  derived constants); no precision change, pruning or approximation. Register every new tensor with
  `c.S.register_weight(name, t)` and keep the original `c.W` unchanged (T1.1 checks it). Cap: `NMB_PREP_WEIGHTS_CAP_GIB` (64 GiB
  per rank). Basis: about 120 GiB is free per GPU after weights, the 128K state and graph capture.
- `declare_workspace(c)`: static buffers that persist across rounds (cross-CTA flags, mailboxes, partial sums), via
  `c.S.declare_workspace(name, shape, dtype, init)`. They are reset to `init` at every job start. Cap:
  `NMB_WORKSPACE_CAP_GIB` (32 GiB per rank). The KV caches stay in the runtime format that prefill writes; a copy
  in another layout may live in workspace, but it starts from `init` at every job and must be built and kept current
  by the block code inside the rounds (timed).

Any other device allocation must happen inside the captured graph's private pool (per-round activations); the
evaluator checks that every live allocation outside that pool belongs to the runtime state, the weights (`c.W` and
registered prepared weights) or the declared workspace. Programmatic dependent launch (PDL) is allowed on any launch,
including overlap across blocks, as long as every node still belongs to a block.

Concurrent streams inside a block are allowed (fork from the current stream and join back before the block ends, so
the block boundary stays a single node). Measured platform behaviour to know about: once any kernel is launched
EAGERLY on a stream other than the current one, every later round graph of that process runs about 0.4 us per kernel
node slower (about 8% of the starter's round), for the rest of the process; destroying the stream does not undo it,
and branches that exist only inside the captured graph do not cause it. The engine runs block code eagerly before
capture (warm-up) and in the teacher-forced checks, in the same process that is timed, so use extra streams only
while capturing (`torch.cuda.is_current_stream_capturing()`) and keep eager execution on the current stream. For the
same reason, compare a variant that uses extra streams eagerly with other variants in separate processes
(`dev/ab.py --isolate`).

A capture-only branch may change where work runs (streams, launch order), never what is computed: the timed graph and
the eager path the checks judge must compute the same thing. T1.4 re-scores the timed graph's tokens and draft
acceptance on the eager path, and the private review reads every capture-dependent branch.

Editable sources are checked on their syntax tree (T0.4, `tests/trust_check.py`): imports from an allowlist
(kernel libraries, numerics, and os / pathlib / hashlib / contextlib / re / struct / json for building extensions; from
os only paths, the environment and file operations) and the runtime modules `kern`, `kern_rt`, `rt`, `round`,
`state`, `engram_tables`, `weights`, `isolate`; no evaluator module, no clocks or memory statistics, `getattr` only as
a direct call with a constant name, no `setattr` / `eval` / `globals` / introspection dunders, no assignment into an
imported module.

## Shared state (static, `engine/state.py`)

| buffer | shape / dtype | written by | read by |
|---|---|---|---|
| `S.L` committed length, `S.bonus` anchor token | int64 [1] | KT | KD, KT |
| target SWA / c1 / c2 / index-K caches are sized for `--max-ctx` (one-shot `engine.run` default 1024; persistent `engine.server` default 131328 = 128K + 256), allocated once before capture | | | |
| `S.ctrl` [round, max_rounds, stop, tail launches, launch err, budget, emitted] | int64 [8] | KT | KT (relaunch decision) |
| target SWA cache per layer | uint8 [pages, 149760] (V4 584 B/token, page 256) | KA | KA |
| c2 compressed KV (layers 2/8/14), c1 (layer 20) | uint8 V4 pages (128 / 256) | KA (kv-source layers) | KA of every ratio-2 / ratio-1 layer |
| index-K caches (2/8/14/20) | uint8 [pages, 128*68] fp4 | KA (kv-source layers) | KA (index layers) |
| c2 compressor state ring | fp32 [2066, 1024] (ring 8 per request) | KA | KA |
| draft SWA cache per draft layer | uint8 V4 pages | KI (target hidden), KD (block rows) | KD |
| engram n-gram history | int32 [258, 3] | KT | KE |
| `S.aux` target hidden of layers 37..39 | bf16 [6, 15360] | KH | KI (next round) |
| `S.verify_ids` [anchor, d0..d4], `S.draft_ids` | int64 [6], [5] | KDH, KD | KE, KA/KM (router VL mask), KT |
| round metadata: positions, slots, SWA window indices, c1/c2 out slots and lengths, indexer page tables, DeepGEMM / top-k plans | int32/int64 | KT (for the next round) | KD, KA |
| outputs: `S.out_tokens` [rounds, 6], `S.out_commit`, `S.out_correct`, `S.stamps` | int | KT, KI | host after the loop |

## Blocks

### KI — draft input (1 per round)
- **In**: `S.aux` (layers 37/38/39 residual mean of the previous verify, bf16 [6,15360]), `S.ki_commit` (rows to commit), `S.ki_pos/ki_loc`.
- **Does**: `main_proj` (MXFP8 15360→5120) → `main_norm` → one stacked MXFP8 GEMM for the three draft layers' `wkv` ([1536,5120]) → per draft layer `fused_k_norm_rope_flashmla` into the draft SWA cache; rows ≥ commit get slot −1 (skipped). Round 1 commits 0 rows (the prompt's draft KV comes with the prefix state).
- **Out**: draft SWA caches (positions L..L+commit−1 of the previous round).
- **Weights**: `mtp.0.main_proj`, `mtp.0.main_norm`, `mtp.{0,1,2}.attn.wkv`, `mtp.{0,1,2}.attn.kv_norm`.
- **Sync**: none (rank-local).

### KD — draft trunk (1 per round)
- **In**: `S.bonus`, round metadata (`d_pos`, `d_swa_loc`, `d_swa_idx` [5,192], `d_swa_len`).
- **Does**: vocab-parallel embedding of [bonus, 128799 ×4] + all-reduce, hc expand ×4; 3 DSpark layers: hc fold (rmsnorm of copy 0 / `hc_combine_norm`), `wkv`→fused norm+RoPE+fp8 store of the 5 block rows, `wq_a`/`q_norm`/`wq_b`, RoPE, `swapab_attention` over the last ≤128 committed rows + the 5 block rows (non-causal inside the block), inverse RoPE, grouped `wo_a`, `wo_b` + all-reduce, `hc_mix_stats_sinkhorn` + `mhc_post_split_h`; MoE: router GEMM + `moe_fused_gate` (128 experts, top-3, sqrtsoftplus), TRT-LLM FP4 routed experts (deferred finalize), shared expert, `moe_finalize_all_reduce` + mHC post.
- **Out**: draft residual stream [5,4,5120], last ffn pre-mix [5,4].
- **Weights**: `embed` (vocab shard), `mtp.{0,1,2}.*` except heads.
- **Sync**: 1 all-reduce (embedding) + 2 per draft layer (attention, MoE).

### KDH — draft head (1 per round)
- **In**: KD outputs, `S.bonus`.
- **Does**: `hc_combine` with the last pre-mix → `mtp.2.norm` → lm-head GEMV on this rank's vocab shard (bf16 [5,32320]) → 5 sequential Markov steps: `markov_w1[prev]` → bf16 GEMV with the `markov_w2` shard → local partial argmax (8×4096 blocks) → all-gather of (value, index) pairs → global argmax (ties to the lowest id).
- **Out**: `S.verify_ids` = [anchor, d0..d4].
- **Weights**: `mtp.2.norm`, `head` (vocab shard), `mtp.2.markov_head.embed` (replicated), `mtp.2.markov_head.head` (vocab shard).
- **Sync**: 5 small all-gathers.

### KE — engram (1 per round)
- **In**: `S.verify_ids`, `S.v_pos`, engram history.
- **Does**: verify-row embedding (vocab shard + all-reduce, hc expand); n-gram hash ids (`engram_hash_ids`, verify mode) for both engram layers; per engram layer (1, 14): sharded fp8 table gather + all-reduce, `wkv` MXFP8 GEMM → key/value [6,25600].
- **Out**: residual stream entering layer 0, engram kv for layers 1 and 14 (applied in KA_1 / KA_14 by `fused_engram_gate`).
- **Weights**: `embed`, `layers.{1,14}.engram.{embed (row shard), wkv}`.
- **Sync**: 3 all-reduces.

### KA_i — attention sublayer (1 per target layer)
- **In**: residual stream, previous layer's ffn pre-mix and (except after layer 0/13) the precomputed normalized + MXFP8 attention input from KM_{i−1}; round metadata.
- **Does**: (engram layers) `fused_engram_gate`; hc fold + `attn_norm` (rmsnorm / `hc_combine_norm_mxfp8` / precomputed); fused `wqkv_a`; kv-source layers: compressor (`linear_bf16_fp32` + `c2_decode_norm_rope_store` / `c1_decode_norm_rope_store`) and index-K (`n128k512` + `index_k_norm_rope_pack_store`); `rmsnorm_mxfp8(q)` → `wq_b` → `q_rope_store`; index layers: indexer `wq_b`, `n32k5120` head weights, `index_q_rope_pack_weights`, DeepGEMM `fp8_fp4_paged_mqa_logits`, `topk_transform_paged_v2` (top-512 → compressed index set); SWA write (`fused_k_norm_rope_flashmla`); `swapab_attention` (SWA window + compressed set, sink); `fused_rope_wo_a_bf16` (inverse RoPE + grouped wo_a, MXFP8 out); `wo_b` partial.
- **Out**: `wo_b` partial sum [6,5120] bf16, pushed into the all-reduce that KM_i receives.
- **Weights**: `layers.i.attn.*`, `layers.i.attn_norm`, `layers.i.engram.{q_weight,k_weight}`.
- **Sync**: none inside (indexer of layers 24..36 reads layer 20's index-K, written earlier in the round).

### KM_i — MoE sublayer (1 per target layer)
- **In**: KA_i partial, residual stream, `layers.i.hc_attn_*`.
- **Does**: attn `hc_mix_stats_sinkhorn`; `all_reduce_mhc_norm` (receive + mHC post + ffn hc fold + `ffn_norm`); router `tiny_gemm_bf16` + `moe_fused_gate` (384 experts, top-6, VL bias for image tokens, ×1.5); routed MXFP8 quant + TRT-LLM FP4 routed MoE (TP gate-up / down, deferred finalize); shared expert; ffn `hc_mix_stats_sinkhorn`; `moe_finalize_all_reduce_mhc_quant` (finalize + push all-reduce + mHC post + next layer's hc fold, norm and MXFP8 quant), or `moe_finalize_all_reduce_mhc` before layer 1, 14 and the head.
- **Out**: residual stream, ffn pre-mix, next layer's attention input.
- **Weights**: `layers.i.ffn.*`, `layers.i.ffn_norm`, `layers.i.hc_*`, `layers.(i+1).attn_norm`.
- **Sync**: 2 fused all-reduces (attention, MoE).

### KH — verify head (1 per round)
- **In**: residual stream after layer 39, its ffn pre-mix; per-layer aux list.
- **Does**: `hc_combine` → `norm` → lm-head GEMV on the vocab shard (bf16 [6,32320]) → all-gather (rank-major) → fp32 logits [6,129280] → `row_argmax`; stores the layers 37–39 aux hidden into `S.aux`.
- **Out**: target argmax per row, `S.aux`.
- **Weights**: `norm`, `head` (vocab shard).
- **Sync**: 1 all-gather.

### KT — tail (1 per round)
- **In**: target argmax [6] (`c.target_tok`), `S.verify_ids`; `c.force_bonus` in teacher-forced mode (commit every verify row, next anchor given).
- **Does (block body, `block_kt` + `kt_prepare` in `engine/blocks.py`)**: greedy accept (`correct` = leading matches of d_k with t_k, bonus = t_correct, commit = correct+1); engram history commit (`engram_commit_history`); next-round state (`L += commit`, anchor, KI rows); next-round metadata (`kt_prepare`: positions, slots, SWA window indices, c1/c2 slots and lengths, indexer page tables, DeepGEMM schedule, top-k plan). The engine also runs `kt_prepare` eagerly once before the first launch.
- **Out (block body)**: `S.kt_correct` int32 [1], `S.kt_commit` int32 [1], `S.kt_out` int64 [6] (this round's tokens, rows ≥ commit zero), and all next-round state.
- **Runtime tail (`engine/tail.py`, frozen)**: device timestamp; output record (`S.out_tokens/out_commit/out_correct` from the three outputs above); round counter and emitted-token count; stop flag at the token budget; `cudaGraphLaunch(self, cudaStreamGraphTailLaunch)` unless stopped. The round counter stays in the runtime because the timing divides elapsed time by rounds.
- **Sync**: none (all ranks compute the same accept from identical gathered logits).

## Kernels that straddle a natural block boundary (and where they are assigned)

The kernels are SGLang's, and some of SGLang's fused kernels straddle the natural boundary between two blocks. Each such kernel is
assigned to exactly one block; moving that work to another block would be an
interface change, so it is listed here.

| natural boundary | here | reason |
|---|---|---|
| KA_i starts with "receive the previous all-reduce, hc fold, norm" | the MoE all-reduce receive + ffn hc post + KA_{i+1}'s hc fold, `attn_norm` and MXFP8 quant run in one kernel (`moe_finalize_all_reduce_mhc_quant`) at the end of KM_i, so KM_i reads `layers.(i+1).attn_norm`; KA_i consumes the precomputed input | one SGLang kernel; except after layer 0 / 13 (engram next) where KA_{i+1} folds itself (`hc_combine_norm_mxfp8`) |
| KA_i "pushes" the attention all-reduce, KM_i receives it | KA_i ends with the `wo_b` partial; the push + receive + attn hc post + ffn fold + `ffn_norm` are one kernel (`all_reduce_mhc_norm`) at the start of KM_i | one SGLang kernel (push/receive cannot be split without a new kernel) |
| KH: local sampling part; KT: combine the ranks' results | KH all-gathers the bf16 logits shards and takes the global argmax; KT only uses the argmax | the reference all-gathers logits before its argmax; doing the same keeps argmax ties identical |
| KE: engram KV prep | KE also embeds the verify rows (vocab-parallel embedding + all-reduce, hc expand) | there is no separate block for the target embedding; it is the input side of the same rows KE hashes |
| KI uses "the target hidden" | the layers 37–39 residual means (aux) are captured in KA_37..39 and stored by KH into `S.aux`; KI consumes them next round | produced where the residual stream is available |
| per-round metadata (no block of its own) | computed at the end of KT for the next round (and once eagerly before the first launch) | it starts the next round |

## SOL: the lower bound of each block

`dev/sol.py` (CPU only, reads the checkpoint headers) computes, per block and per rank, the bytes a round must read
from HBM (weights at checkpoint precision times their TP share; routed experts only for the experts the router
selects; KV / index-K bytes attention reads at the context) divided by the HBM bandwidth (8 TB/s), plus 1 us per
collective. Compute is not a bound at 6 rows. Kernel dependency latency, the KT tail and the relaunch are not counted,
so the real floor is higher; the bound says how far a block is from the hardware, not what is easy to reach.

Starter at 1242 (measured with `dev/graph_profile.py`; KA / KM per layer; routed experts per layer and round measured
on the starter: 23.3 distinct of 384 for target layers, 7.3 of 128 for draft layers; 23.6 / 8.4 at 32K):

| block | MB read | collectives | SOL us | starter us | starter / SOL |
|---|---|---|---|---|---|
| KI | 86.6 | 0 | 10.8 | 58.8 | 5.4x |
| KD | 261.0 | 7 | 39.6 | 534.0 | 13.5x |
| KDH | 347.5 | 5 | 48.4 | 143.2 | 3.0x |
| KE | 314.9 | 3 | 42.4 | 97.5 | 2.3x |
| KA (per layer) | 41.0 | 0 | 5.1 | 47.7 | 9.3x |
| KM (per layer) | 126.2 | 2 | 17.8 | 99.3 | 5.6x |
| KH | 331.0 | 1 | 42.4 | 85.2 | 2.0x |
| KT | 0 | 0 | ~0 | 226.5 (host-launched profile; small in production) | - |
| round | | | ~1100 | ~6400 (production loop) | ~5.8x |

The bound barely moves with context (KA reads 5.1 us at 1242, 5.3 us at 128K): the round is weight-bound. Where the
bytes are: KM routed experts (23.3 x 4.7 MB per layer and rank) and the two lm-head reads (KDH and KH each read the
331 MB bf16 vocab shard). Run `dev/sol.py --measured <graph_profile OUT.json>` on your own version: a block still
several times above its bound has room left, whatever the last attempts on it showed.
