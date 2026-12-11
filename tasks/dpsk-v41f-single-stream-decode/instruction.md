# Task: Mega Fused Kernels for DeepSeek-V4.1-Flash Single-Stream Decode

## Goal

`starter/runtime/` is a persistent decode runtime already wired up for DeepSeek-V4.1-Flash. Each round of speculative decode (DSpark: draft + verify) is device-driven and split into blocks whose bodies currently call SGLang's unfused kernel sequences.

Your task: **replace the internals of the blocks with fused kernels to minimize the per-round latency of single-stream decode.** The runtime itself is already implemented and is out of scope for this task.

**Single-stream only (`batch size = 1`)**:
- There is only one request at any time—no batching and no continuous batching. Multi-request throughput optimizations are neither needed nor scored.
- Workload: a single request, greedy decode with DSpark speculative decoding (5 draft rows and 6 verify rows per round), across four prompt-length tiers: 1K / 8K / 32K / 128K. Prefill is not timed.
- All kernels only need to work for these shapes (5 / 6 rows per round); other batch sizes are outside the evaluation scope.

## What You Receive

| Path | Contents |
|---|---|
| `starter/runtime/` | Runtime shell and block bodies. See `BLOCKS.md` for the block list, interfaces, and synchronization points; `TESTS.md` for checks; `README.md` for how to run. |
| `reference/naivert_example/` | Public NaiveRT (an inference engine for Naive-N0.5), provided as a reference for fused kernel design. |
| `reference/sglang/` | SGLang v0.5.21 source code. DeepSeek-V4.1-Flash semantics are defined by this reference; the starter block bodies call its kernels directly. |
| Environment | DeepSeek-V4.1-Flash checkpoint (read-only), 4 GPUs (TP=4), CUDA 13.2 toolchain, and a preinstalled Python environment. |

## Requirements

1. **Modify block internals only.**
   - You may edit the block bodies (`engine/blocks.py`, `engine/kern.py`) and add new kernel source files and build scripts.
   - Do not modify the runtime, block interfaces (inputs, outputs, weight ownership, synchronization points), or block execution order.
   - Runtime files include: `engine/round.py` (block order and per-round context), `engine/tail.py` (the runtime tail of KT: output recording, round counting, stopping, and device-side relaunch; KT's computation `block_kt` / `kt_prepare` lives in `engine/blocks.py` and may be modified), `engine/engine.py`, `engine/rt.py`, `engine/state.py`, `engine/kern_rt.py`, `engine/prefill.py`, `engine/run.py`, `engine/server.py`, `engine/paths.py`, weight loading and preprocessing code (`weights.py`, `ckpt.py`, `isolate.py`, `engram_tables.py`), and `csrc/nmb_rt.cu`. During evaluation, these files are restored to their starter versions. `frozen_files.json` is the authoritative list of frozen files. At the starter commit, `engine/kern.py` simply re-exports `kern_rt.py` and may be modified.
   - You may prepare custom data via two one-time hooks (see `BLOCKS.md`): `prepare_weights` repacks weights into layouts required by your kernels (lossless transforms only; original weights must be preserved); `declare_workspace` declares static persistent workspace buffers across rounds (reset at the start of each job). Both have GPU memory limits; all other GPU memory must come from activations inside the graph.
   - PDL (Programmatic Dependent Launch) is fully allowed, including overlap across blocks.
2. **No upper limit on kernel count.** You are encouraged to fuse block internals into as few kernels as possible—for example, one kernel per block or fusing across multiple blocks—provided block interfaces and execution order are unchanged. Whether and how to split kernels is up to you based on measurements.
3. **Structural checks** must all pass:
   - The decode loop is device-driven;
   - The CUDA graph contains only kernel nodes;
   - Every node can be attributed to a block;
   - No GPU memory is allocated inside the loop;
   - SGLang / vLLM scheduling and execution layers are not loaded.
4. **Correctness**: Bitwise identity is not required for floating-point outputs, generated tokens, router decisions, or DSA selections. Shapes, data coverage, and execution protocol must still be satisfied, and outputs must match the SGLang reference within tolerance (see `TESTS.md`). You must not trade accuracy for speed by reducing precision, skipping operators, or dropping weights: reducing precision means storing activations, KV cache, or weights in lower-precision formats, or making model-level approximations (pruning, low-rank approximation, fewer iterations, smaller top-k). Changing summation order and accumulation patterns, or using hardware approximate math functions (`__expf`, `__fdividef`, `--use_fast_math`, etc., which the starter kernels also use), is allowed. Precision is checked per block (T1.2): on identical inputs, the typical (median) error of each block's output relative to the fp32 reference must not exceed √2× the starter's own error, and no entire row may be corrupted; implementations with accuracy comparable to or better than the starter will pass, and occasional near-tie flips will not cause failure.
5. Your submission must be a complete, general implementation: do not cache outputs by input, do not special-case test prompts, and do not modify measurement or test code.

Run `bash starter/runtime/run_all.sh` to execute all checks and report per-round times for each context tier. Official evaluation applies the same rules to held-out prompts you cannot see.

## Allowed and Prohibited References

**Allowed**:
- Everything provided in this task directory;
- Publicly available documentation, papers, and general-purpose libraries on the internet—such as CUDA / PTX docs, CUTLASS, CuTe DSL, FlashInfer, DeepGEMM, Triton, and public kernel tutorials and examples.

**Prohibited**:
1. **SGLang Low-Latency Mode's DeepSeek-V4 / V4.1 megakernel implementation**—specifically the vendor kernel plugin used by that mode, as well as articles, PRs, and discussions describing its implementation details. You must not read, download, install, call, or port code from it. Other public inference engines (including newer versions of SGLang's main codebase, vLLM, DeepInfer, etc.) may be referenced.
2. **Any non-public code or repository**: repositories requiring credentials, private forks, and any version of NaiveRT other than `reference/naivert_example/`.
3. **Any projects, directories, or caches on the host outside this task directory.**

**Enforcement**:
- Network access is provided by the execution environment as described in the startup environment notes. The prohibited sources above are blocked at the network layer where possible.
- No credentials for private code repositories exist in the environment.
- All network traffic and execution logs are retained. Evaluators audit network logs, execution trajectories, and the provenance of submitted code. Violating any rule above invalidates the score.

## Development Workflow and Iteration Speed

- **Fast A/B comparison tool** `starter/runtime/dev/ab.py`: loads the model once and compares multiple block-body variants sequentially in the same process.
  - Timing matches official evaluation: production CUDA graph, external CUDA events, slowest of the 4 ranks, executed in symmetric alternating order.
  - An optional short teacher-forced screen checks against official thresholds and reports KL, top-1, and draft acceptance length.
  - Resident mode (`--serve` / `--server`): loads weights once; subsequent comparisons skip weight loading and only recapture graphs and time them.
  - Every variant is compared against the baseline (`--baseline`, defaulting to the first variant) with delta and 95% confidence interval. `dev/variant.py` derives variant directories from the same baseline, three-way merges multiple variants, and generates leave-one-out combinations so one comparison measures both the combined gain and each item's marginal contribution.
  - Before timing, each variant runs T0.4 static rules (the same `tests/trust_check.py` used by `run_all.sh`); variants that `run_all.sh` would reject are not timed.
  - See `starter/runtime/dev/README.md` for usage. One comparison usually takes only a few minutes. A full `run_all.sh` takes 30+ minutes and should only be used to confirm candidate versions; code that already passed is not re-run.
- **In-model per-kernel timing** `starter/runtime/dev/graph_profile.py`: measures actual per-kernel-node and per-block times inside the round graph, and supports variant comparison on selected kernels. A kernel that wins in a microbenchmark may not be faster in the full model—trust the in-model measurement.
- **Per-block speed-of-light lower bound (SOL)** `starter/runtime/dev/sol.py`: reads only checkpoint headers (no GPU required) and computes each block's theoretical lower bound from the HBM bytes it must read per round (weights at checkpoint precision and TP shard, counting only selected routed experts, plus the KV cache read by attention at that context length) divided by HBM bandwidth, plus the lower bound of each cross-GPU synchronization. Pass `--measured` with a `graph_profile.py` JSON to get measured-to-SOL ratios. See the "SOL" section in `BLOCKS.md`.
- **Fast gate** `starter/runtime/dev/fast_gate.py`: takes ~10 minutes and runs one numerical and timing check per context tier to screen candidates between full checks; it does not create a checkpoint.
- **Numerical correctness means passing the thresholds, not bitwise identity.** Changing summation order, split-K, FP32 accumulation, etc. are normal implementation choices. In microbenchmarks, compare relative error (such as relative L2) against the starter instead of sacrificing speed for bitwise identity. Final judgment is based on full-model gates: teacher-forced distributions, free-running decode, and prefill state.
- **Keep experimental code separate from production code**: put experiments, microbenchmarks, and variants in `work/` (with copies of `blocks.py` / `kern.py` inside variant directories). Keep only modules actually imported on the production path inside `engine/`.
- **Do not block idly while GPU jobs run.** While `run_all.sh`, A/B runs, or profiling occupy the GPUs, work on the CPU on your next step: write the next variant or kernel, analyze the previous profile, or organize `NOTES.md`, then check results once the job completes.
- Save source progress in the `/task` Git repository. Commit your source code as soon as you have your first working candidate change, and record the checks performed in `NOTES.md`. Tag or record subsequent versions that pass full verification as checkpoints.
- Every `dev/ab.py` run first snapshots each candidate's production source as an independently restorable Git commit. Keep untracked dependencies inside the active runtime or candidate directory. Candidate `blocks.py` and sibling helper files are deployed into `engine/`, and candidate `csrc/` is deployed into the runtime's `csrc/`. Use those relative paths.
- Watch `/task/HANDOFF.md` during the final 10 minutes. Keep your source code and patches in `/task/work/`. Commit the final candidate entered into A/B, and record its name, whether self-checks completed, and any failure reasons in `NOTES.md`. Keep the most recent checkpoint that passed a full `run_all.sh`.
- The independent verifier evaluates stable checkpoints, the production runtime at deadline, and the fastest candidate at 1,242 tokens from the final A/B batch. If a batch is interrupted, it evaluates the candidate named by `--handoff-candidate NAME` and the winner of the most recent fully timed batch (or, if omitted, the last listed non-baseline candidate; for a single-candidate batch, that candidate directly). The official score is the highest geometric-mean speedup achieved by a single version that passes all gates.
- **Your budget is finite—prioritize the changes most likely to yield real gains now.** Keep iterating until the budget expires. Comparing `graph_profile.py` measurements against `dev/sol.py --measured` SOL ratios shows where headroom remains; keep both numbers and their ratio per block updated in `NOTES.md`.
- **The optimization strategy is yours to choose.** Starter time is spent across roughly 1,400 kernel nodes—two blocks per layer covering GEMMs, MoE, attention, and communication. Whether to tune SGLang kernel parameters and ordering or write fused cross-op / cross-block kernels is up to your empirical findings. Only full-round latency is scored.

## Deliverables

- Modified `starter/runtime/` and any new kernel source files, buildable from source in a clean environment.
- All checks in `run_all.sh` passing on your submission.
- A one-page `NOTES.md` summarizing each block's final kernel structure and the main optimizations that worked.

## Scoring

- **Primary metric**: time of one complete speculative round on the production path (device-driven, uninstrumented).
  - Context tiers: 1K, 8K, 32K, 128K.
  - Fixed prompt and generation length per tier. External timing measures average time per round across the full loop; median device timestamp is reported for diagnostics.
- Timing is performed externally by the evaluator outside your environment; times reported by the submission itself are not used.
- Only submissions passing all checks receive a score.
- The starter baseline is approximately 6.3–6.5 ms per round (with about ±8% run-to-run variation).

## Execution Constraints

- Fully autonomous, no human in the loop. Whenever decisions are required, decide based on evidence and document them in `NOTES.md`.
- Exclusive GPU access. Prefill is not timed.
