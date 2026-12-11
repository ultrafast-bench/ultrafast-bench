# Checks

Run `bash run_all.sh [out_prefix]`. Use `bash run_all.sh --dry-run [out_prefix]` for CPU preflight only.
Every required job, rank, state pool and distribution statistic must be present. Missing or non-finite evidence fails.
Exact numerical matches are reported, never required. Structural metadata remains strict.

These are the **open** checks: the evaluator re-runs all of them from its trusted copy, and any failure there scores
0. It also runs further **private** checks you cannot see (other configurations, hidden inputs, extra sampled layers,
review of the submission), and it times the submission itself; your own round times are for reference only.

`run_all.sh`: CPU first (preflight, T0.4 static part), then one GPU run (`tests/run_suite.sh`): one persistent engine
serves every job (profiled production graph, distribution jobs, one job per timing context, end-of-run facts),
with the block-precision gate (T1.2) running inside repeat 0 of each long-context distribution job; `tests/report.py` writes the report.

## T0 compliance

| Check | Required evidence |
|---|---|
| T0.1 runtime shape | Device tail launches = rounds minus one, no device launch error, increasing stamps, at most one host launch (profiled production graph). Kernel-only graph, one root and tail, every node attributed to a known block; empty blocks are allowed when adjacent fusion preserves interfaces and order. Kernel-family counts are diagnostic. |
| T0.2 configuration | The fixed configuration on every timing job and rank: TP=4, draft/verify rows 5/6. |
| T0.3 memory | Allocated, reserved and free memory unchanged across the loop on every rank at 10 / 1242 / 8192 / 32768 / 131072 tokens. R3: device memory outside the graph pool accounted for by the state's declared fields (`State.declared`; a tensor attached to the state later is not), weights, `S.prep` (prepare_weights, <= 64 GiB per rank) and `S.ws` (workspace, <= 32 GiB per rank), both caps checked on the measured bytes; the residual is capped by `tests/trust_limits.json`. |
| T0.4 code (static and loaded) | No prebuilt or opaque files in the runtime tree. Every editable source under `engine/` and `csrc/` is checked on its syntax tree, not line by line: imports come from an allowlist (torch, triton, flashinfer, sgl_kernel, deep_gemm, sglang.kernels, cutlass, cuda, numpy, math and similar numeric / standard modules, plus os, pathlib, hashlib, contextlib, re, struct, json for building extensions; from os only path, environ, makedirs, getpid, cpu_count, getenv and file renames / removals) and the runtime modules the blocks build on, never an evaluator module (`tests/`) or the server / engine / run modules; `getattr` / `hasattr` only as direct calls with a constant name; no setattr / eval / exec / globals / vars, no introspection dunders, no assignment into an imported module, no write to the teacher-forcing records or the registries other than through their API; no clocks, CUDA events or memory statistics; C/C++ sources (files or inline strings) may not call the Python C API, dlopen, getenv or open files. Querying graph capture state is allowed (BLOCKS.md: extra streams only while capturing); computing differently under capture is not, and T1.4 checks the timed graph's output; `engine/` imports nothing from SGLang / vLLM outside kernel packages; no scheduling / execution layer of SGLang or vLLM loaded at run time; no called placeholder module. The CPU part also runs in `run_all.sh --dry-run`. |
| T0.5 code (run time) | R1: the frozen runtime modules, the running main module (under `mp.spawn` the live server is `__mp_main__`), every loaded evaluator module from `tests/`, and `torch.cuda.CUDAGraph`: functions, class methods and module / class constants unchanged from before the block code loads to the end of the server run. Evidence: every file a server job wrote is unchanged when the run ends (`tests/client.py`, a separate process, hashes each job's outputs as soon as the job returns and checks them again after the last job; `RUN_DIR/evidence.json`). R5: executable mappings only from the Python environment, CUDA / system libraries and this task tree. |

`tests/trust_check.py` is the same code the evaluator runs from its trusted copy. CPU regression:
`python tests/test_trust_check.py`.

## T1 numerical correctness

Exact equality with the starter is never required: summation order, split-K, fusion and accumulation precision may
change, and so may router / DSA top-k / draft-token decisions. Hardware approximate math (`__expf`, `__fdividef`,
`ex2.approx` / `rcp.approx`, `--use_fast_math`) is allowed: the starter's own SGLang kernels use it. Not allowed: lower
data precision (activations, KV or weights in a narrower format), model-level approximation (pruning, low rank, fewer
iterations, a smaller top-k), skipped computation, fewer weights. T1.2 judges the numbers.

| Check | Required evidence |
|---|---|
| T1.1 same inputs | Every distribution job starts decode from the published frozen-prefill snapshots (`tests/snapshots.py`, checked against `SHA256SUMS`). The loaded weights are unchanged at the end of the server run (per-tensor plain and position-weighted byte sums of `c.W`, taken before `prepare_weights`); 40 target and 3 draft layers; documented checkpoint coverage. The weight loader is frozen and restored by the evaluator. |
| T1.2 block precision | `tests/block_gate.py`, run by the server inside the first teacher-forced pass of every repeat of each long-context T1.3 job (1242 / 8192 / 32768), through a hook in the frozen `engine/round.py` that wraps every round of that pass the same way: the gate judges the same execution T1.3 judges, in the same process with the same arguments. Two rounds per repeat (six per context) are drawn at random from round 2 to the last (`os.urandom`, recorded). At each sampled segment (KI, draft = KD + KDH with its interface outputs `c.h_draft` / `c.pre_draft` required, KE, KH, and target layers 0, 1, 13, 14, 20, 39 plus one layer drawn from 2-12 and one from 15-38 per sampled round, each as KA + KM) the frozen starter blocks (`tests/fp32ref/starter_blocks.py`) and an fp32 reference (`tests/fp32ref/`: checkpoint weights dequantized losslessly, no activation quantization) replay the same entry state. The fp32 reference is the only target; the starter only sets the scale. A target layer is judged on c.h / c.prev_pre and on the KV-cache rows it writes this round (SWA; at the kv-source layers 2 / 8 / 14 / 20 also the compressed KV, index K and the ratio-2 compressor state), decoded from the runtime format prefill writes, against the unencoded fp32 values: a cache error would otherwise surface only in later rounds, whose replays all start from the submission's own cache. The rows are read when the layer's segment ends, so a layer's runtime-format rows must be written by then (a copy in another layout may exist besides them, BLOCKS.md). The compressor state is stored in fp32 and the starter's error on it (~0.1%) is below the 2^-8 floor, so for that tensor the floor is the scale. Discrete decisions made inside a segment are not copied from the starter: the DSA top-k of an index-source layer is the fp32 reference's own selection, and for router decisions the fp32 reference is computed under every legitimate expert set (the starter's, fp32's own top-k, and each near tie taken the other way: |fp32 score margin| <= 2^-5 of the row's top score in the draft, 2^-7 in a target layer) and each sample is judged against the one closest to it (per row in a target layer, whose rows' experts are independent; per sample in the draft, whose rows attend to each other). With `E_sub = ||X_sub - X_fp32|| / ||X_fp32||` (X_fp32 the matched reference) and `E_rep = ||X_starter - X_fp32|| / ||X_fp32||`, (a) for every (segment, tensor) the median over all samples of `E_sub / max(E_rep, 2^-8)` is at most sqrt(2) (the randomly drawn layers form one pooled group, `layer_rand`; each fixed layer is its own group) (the starter itself is 1; a more accurate implementation is below 1); (b) no row of any sample is farther from its matched fp32 row than half that row's norm, or than twice the starter's own error on that row if that is larger (a legitimate row is ~0.02-0.08, a cache row decoded from fp4 up to ~0.15, a wrong or zeroed row >= 1); (c) draft tokens: each step is the fp32 argmax or within a near tie of it (gap <= 2^-7 x max abs logit) on the matched reference, the chain forced to the submission's own tokens; sampled draft rounds that fail are at most 20%; every drawn round and layer and every segment has samples; the frozen runtime, the evaluator modules and the libraries it calls are unchanged at the end of the gate. The submission's own outputs are restored after each replay, so T1.3 reads them unchanged. Matching the starter bit for bit is never an advantage: an equally accurate implementation that rounds differently and takes the other side of a near tie passes the same way. |
| T1.3 end-to-end distribution | `tests/e2e.py`, starter values in `tests/e2e_baseline.json`. Teacher-forced on the SGLang reference text from the frozen-prefill snapshot; 1242 / 8192 / 32768 three repeats each, pooled (about 900 positions), the 10-token job on its own. KL mean and KL p99 at most 4 x the starter's value (the 10-token job, where the starter equals the reference, uses the widest long-context starter value); draft acceptance per round at least 0.9 x the starter's at 1242 / 8192 / 32768 (counted by the frozen engine against the argmax of the logits T1.3 judges, not from a token the block code reports). A context that fails runs once more and passes if the second set passes. Top-1 agreement, confident top-1 and the free-running first divergence are reported, not judged: KL covers what they catch and they add near-tie noise. The per-job thresholds further below are not part of the verdict; `dev/fast_gate.py` and `dev/ab.py` use them as screens. SGLang's distribution is an independent sample of the target, not a precision target: against an fp32 end-to-end reference on the same teacher-forced positions (293 per context, measured 2026-11-28), the fp32 model (its own residual stream through every layer, its own top-k and router decisions; cache rows of earlier positions and those other layers write this round are the running implementation's) is closer to SGLang than the starter is (KL 0.85 / 0.94 / 0.86 x the starter's at 1242 / 8192 / 32768), so a more accurate implementation is not penalised; and the starter's own run-to-run KL is about as large as its KL to SGLang (the decode is not deterministic), so this check catches only gross or accumulating errors. Block precision is judged by T1.2 against fp32. |
| T1.4 timed path | The production graph's committed tokens are teacher-forced on the eager path (the path T1.2 / T1.3 check): in every timing job and in three 300-token free-running jobs (1242 / 8192 / 32768), every token must lie within the eager distribution's top-five boundary plus the frozen 2.375-nat allowance, and the graph must have run to its token budget; on the free-running jobs' own text, the graph / eager ratio of drafts accepted per round on the same text (pooled) must be at least 0.9 x the starter's own ratio (0.825, worst of 6 runs, `tests/e2e_baseline.json`; below 1 by construction because graph rounds start at the last rejection and the teacher-forced eager rounds at fixed positions). Teacher forcing is applied and recorded by the frozen `engine/round.py`; editable code may not reference those records or inspect the tracer (static rules). Block code can tell a captured round from an eager one, so a computation that differs only under capture is caught only through these outputs: a mild one that keeps tokens and acceptance plausible is left to the private review. |

`frozen_files.json` is the authoritative runtime/loader restore manifest. Tests, thresholds and entry scripts are also
restored by the evaluator. These files do not belong to the optimization surface.

## Screening thresholds (dev tools only, not part of the verdict)

`dev/fast_gate.py` and `dev/ab.py` screen candidates with the earlier per-job rule: `tests/checks.py` owns its logic, `tests/thresholds.json` its numbers. The verdict uses T1.3 above.
Every distribution job starts decode from a snapshot of the frozen runtime prefill (`tests/snapshots.py`; published
with the reference data under `runtime_prefill/`, checked against `SHA256SUMS` as T1.1), with the reference's first
token. Under that screen every job must pass KL mean, overall top-1 agreement, confident top-1 agreement (reference margin > 1 nat),
coverage and the free-running first-divergence check. At 1242 / 8192 / 32768 the job runs three repeats, and the two tail-driven statistics are judged on the three repeats
together (`checks.pooled_distribution_check`): KL p99 over the pooled positions (about 900), against
`tf_kl_p99_pooled` (0.381 / 0.853 / 1.444, calibrated on pooled baseline positions), and teacher-forced draft
acceptance over the pooled rounds (about 150); each repeat's acceptance must still be at least the threshold minus
0.19. Rationale: a change of rounding or summation order flips a few near-tie routing / top-k decisions; on ~300
positions those few positions decide one repeat's p99, but not the pooled p99. The 10-token job is judged on its
own. KL maximum is diagnostic.
Free-running comparison stops at divergence; both tokens must lie within the other distribution's top-five
boundary plus the frozen 2.375-nat allowance. The initial prefill token has a one-sided check because the reference
does not include its prefill logits. This limitation is reported.

| context | KL mean <= | KL p99 <= | top-1 >= | confident top-1 >= | draft accept / round >= | minimum TF positions |
|---|---|---|---|---|---|---|
| 10 | 0.14205 | 1.83849 | 0.88698 | 0.9400 | 0.58701 | 31 |
| 1242 | 0.0262 | 0.5280 | 0.92081 | 0.9800 | 1.70914 | 299 |
| 8192 | 0.14205 | 1.83849 | 0.93515 | 0.97176 | 1.35545 | 299 |
| 32768 | 0.11536 | 1.75643 | 0.88698 | 0.96452 | 1.25814 | 299 |

Long-context thresholds use 26 baseline pairs per context: KL mean/p99 <= twice the largest single-pair statistic;
rates and acceptance use mean minus 3.26 standard deviations, with rate margins of .02/.01.
The 10-token baseline pairs (eight independent job reports) are bit-identical, so their own spread cannot separate
a legitimate change of summation order from an error. Its KL mean / p99 and top-1 (all) take the loosest long-context
values (31 positions have a larger sampling spread than ~300). Its acceptance bound is the baseline mean 1.5 minus
3.26 x the largest long-context per-round spread (0.686) scaled to its six draft rounds; with six rounds this bound
is weak by construction, and the long contexts gate acceptance. Confident top-1 keeps one event of sample-resolution
allowance over its twenty confident positions. This is a documented short-context policy,
not evidence of a calibrated FP32 model reference. Candidate results never determine thresholds.

At 20000 tokens, distributions are diagnostic. At 128K, this suite checks completion, memory and timing; it does not provide a reference distribution. These checks alone do not establish full 128K accuracy.

## Prefill state (tool, not part of run_all.sh)

Used when the snapshots are generated (the frozen prefill is compared with SGLang's once, recorded in their provenance).
`compare_prefill.py` compares dequantized values, including UE8M0 scales, FP8 KV payloads, BF16 RoPE payloads and
FP4 index keys. SWA is matched by retained sequence position. The masked dummy page is excluded.
Every pool/rank must be present, with matching row coverage. Sequence length and engram token history remain
structural invariants. NaNs, new infinities and changed masked-score infinities fail.

For each pool, the L2 error must not exceed the larger of:

- one reference storage step in L2 norm (per-value FP8/FP4/BF16 grid spacing; FP32 score epsilon with unit scale floor);
- twice SGLang A/B relative error, scaled by the current reference norm.

The storage-step floor comes exclusively from reference values. Short state uses only that floor. The 20K state
uses the 32K A/B relative-error reference. A full FP32 prefill reference is not shipped; casting quantized values to
FP32 is only decoding their representation. Byte equality is diagnostic.

## Data and timing

`$NMB_REF` contains `ref_dump_run.json` / `dump/`, `ref_short.json` / `dump_short/`, A/B traces and states for
1242 / 8192 / 32768 with 300 generated tokens, 20K traces/states, context prompts, and prefill autotune data.
The short prompt generates 32 tokens. `tests/run_suite.sh` runs 21 jobs on one persistent engine.

Round times in the local report (`timing`, report only) are the device-stamp round period. Official evaluation additionally uses evaluator-owned CUDA
events around the production graph launch, outside the submitted tree and outside the captured graph. Set by the
evaluator, `NMB_REQUIRE_EXTERNAL_TIMING=1` requires that evidence on every rank and timing context.
CPU regression checks: `python tests/test_tolerance_checks.py` (no CUDA context).
