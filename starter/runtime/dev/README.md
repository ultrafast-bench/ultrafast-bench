# Development tools

Not part of the runtime or the checks. You may change or extend them; evaluation does not use them.

## `ab.py`: compare block-body variants in one process

Before any GPU work it runs T0.4's static rules (`tests/trust_check.py`, the same code as `run_all.sh`) on every
variant's `blocks.py` / `kern.py` and the shared helpers under `engine/` and `csrc/`, and stops with the findings if
`run_all.sh` would reject any of them. `--allow-static-findings` times them anyway, for a measurement-only experiment; the
summary then starts with NOT SUBMITTABLE.

Loads the weights once (about a minute with the warm weight cache), then for every context and variant:

1. Optional short teacher-forced screen (`--tf N`): KL mean / p99, top-1, confident top-1 and draft acceptance
   against the reference, printed next to the official thresholds. It is only a filter: with fewer positions than
   the official gate (~300), p99 and top-1 are noisy. Confirm candidates with `run_all.sh`.
2. Production timing: capture the round graph, `--repeats` full device-driven loops per visit, external CUDA events
   around the single host launch, ms/round = elapsed / rounds of the slowest rank. Variants are visited in
   symmetric order (v1..vk, vk..v1, `--cycles` times), so drift between captures cancels.

```bash
cd starter/runtime && source env.sh          # NMB_PY, NMB_REF, cache directories
mkdir -p ../../work/cand1 && cp engine/blocks.py engine/kern.py ../../work/cand1/   # then edit the copies
$NMB_GPU_WRAPPER bash -lc "cd $PWD && $NMB_PY dev/ab.py --out ../../runs/dev/ab1 \
    --variants base=engine,cand1=../../work/cand1 --contexts 10,1242 --tf 120 --repeats 5"
```

A variant `name=DIR` loads `DIR/blocks.py` and `DIR/kern.py` (if present; otherwise the current `engine/kern.py`) as
modules of the `engine` package: a relative import such as `from . import fused_x` inside them resolves to
`engine/fused_x.py`. `name=engine` is the current production code. Each variant's `prepare_weights` / `declare_workspace` hooks run once
after the model loads, each variant in its own namespace (`S.prep` / `S.ws` are switched with the variant), so a copy
of `engine/blocks.py` may register the same names.

Contexts 10 / 1242 / 8192 / 32768 start from the reference post-prefill state (no prefill); 131072 runs one own
prefill (a few minutes) and snapshots it under the output prefix. Outputs: `OUT.md` (summary table), `OUT.json`
(every sample of every rank), `OUT.manifest.json` (hashes of the sources used).

Rough cost per visit: capture plus `--repeats` loops of 32 tokens, a few seconds; the TF screen with `--tf 120`
takes about 20 rounds of eager decode per variant.

Every variant is also compared with a baseline (`--baseline NAME`, default the first variant): the summary adds the
median ms/round difference, the percentage and a 95% bootstrap interval, with the verdict `faster` / `slower` only
when the interval excludes zero (otherwise `within noise`). `OUT.manifest.json` records a batch id, the baseline and
where each variant comes from.

### `variant.py`: derive candidates from one baseline, combine the winners

```bash
python dev/variant.py new cand1                 # ../../work/cand1: copy of engine/ blocks.py + kern.py, base recorded
python dev/variant.py new cand2 --base cand1    # or derive from another variant
python dev/variant.py status                    # each variant's base, whether the base moved, lines changed
python dev/variant.py combine c12 cand1 cand2 cand3 --leave-one-out
#   ../../work/c12/all (all three changes, 3-way merged onto their common base) and minus_<each>; prints the ab.py
#   command that measures the combination and every change's marginal contribution in one job
```

`new` stores the base files in `.base/` and their hashes in `BASE.json`; `combine` refuses variants from different
bases and leaves conflict markers (exit 1) when two changes touch the same lines. `ab.py` reads `BASE.json` and notes
variants that do not come from the job's baseline, since their difference then mixes in another change. Gains of
separate changes rarely add up exactly, so a combination is measured as a whole and each part by leaving it out.

### Process state and `--isolate`

A variant that launches kernels on extra streams eagerly (outside graph capture) slows every later round graph of
the process by about 0.4 us per kernel node (see `BLOCKS.md`); in one A/B process the variants visited after it are
measured slow. The summary warns when one variant's visits disagree by more than 2%. `--isolate` runs every visit
in its own process (one model load per visit, about 4 minutes each), the right mode for such variants; the better
fix is to keep eager execution on the current stream and use extra streams only while capturing.

### Harbor handoff

Harbor snapshots the runnable sources before each A/B. Use relative source paths and put required build settings
in the candidate. Its optional `csrc/` overlays runtime's `csrc/`. A missing `kern.py` uses the captured production
copy. A/B reads the snapshot, so editing files in `work/` after launch is safe.

Use `--handoff-candidate NAME` to choose which unfinished variant to verify if time expires.
Completed batches use the lowest 1,242-token median across rank-max samples. Keep source under `work/` for the
end-of-run archive. Independent verification rebuilds candidates from their recorded Git commits.

### Resident mode: load the weights once for many A/B jobs

A plain `ab.py` run loads the weights every time (about 4 minutes of a 6-minute job). The resident server keeps one
engine loaded; each job then costs only its captures, TF screens and timing loops:

With Harbor handoff enabled, jobs retain the warm engine when their base commit matches and their sources
are compatible. Changes to shared helpers or native build inputs can require isolated visits and extra model loads.

```bash
$NMB_GPU_WRAPPER bash -lc "cd $PWD && $NMB_PY dev/ab.py --serve ../../runs/abd --max-ctx 33280" &   # once
$NMB_PY dev/ab.py --server ../../runs/abd --out ../../runs/dev/ab2 \
    --variants base=engine,cand2=../../work/cand2 --contexts 10,1242 --tf 120     # CPU client, as often as needed
echo '{"kind":"shutdown","id":"stop"}' > ../../runs/abd/inbox/stop.json       # stop it
```

- Every job re-reads its variant directories; if any non-frozen module of `engine/` changed, every imported
  non-frozen engine module is reloaded (helpers first, then `kern`, then `blocks`); what earlier jobs registered with
  `prepare_weights` / `declare_workspace` is dropped and each variant's hooks run again in their own namespace: a job
  sees what a fresh process would. The client prints which modules were reloaded.
- An error raised on one rank only inside block code can leave the other ranks waiting in a collective; if a job
  never returns, stop the server's process group.
- Compiled C++/CUDA extensions cannot be unloaded from a running process: after changing one, give it a new
  extension name or restart the server. Triton and other JIT kernels reload normally.
- Contexts must fit `--max-ctx` (default 33280 = 32768 + 512; 131072 needs `--max-ctx 131584`). The server exits
  after `--idle-timeout` seconds without a job (default 2 h) and holds its GPUs while it runs.

## `graph_profile.py`: where the round time goes, inside the graph

A kernel that is faster in a microbenchmark can be slower in the round (cold code, contention with concurrent
kernels, a later PDL trigger). This tool measures every kernel node of the captured round under Nsight Systems:

```bash
$NMB_GPU_WRAPPER bash -lc "cd $PWD && $NMB_PY dev/graph_profile.py --out ../../runs/dev/gp1 \
    --variants base=engine,cand1=../../work/cand1 --context 1242 --rounds 6 --select 'hc_|sinkhorn'"
$NMB_PY dev/graph_profile.py --out ../../runs/dev/gp1 --select 'moe' --analyze-only    # re-read the trace
```

- Report: round time, each block family's share of the round (KA / KM per layer; the shares add up to the round),
  the top kernels per round, and with `--select REGEX` the summed time of the matching kernels per variant with the
  delta against the first variant for the forward and the reverse half of the visits (both must agree in sign).
- It profiles a copy of the round graph without the device relaunch, launched once per round from the host (the
  profiler cannot trace nodes of the device-relaunched graph). Within a round the graph is the same; the round
  starts with a host launch gap, so take round time itself from `ab.py`.

## `sol.py`: how far each block is from the hardware bound

```bash
$NMB_PY dev/sol.py                                            # CPU only: SOL per block at 1242 / 8K / 32K / 128K
$NMB_PY dev/sol.py --contexts 1242 --measured ../../runs/dev/gp1.json --variant cand1   # + measured / SOL
```

Per block and rank: HBM bytes a round must read (weights at checkpoint precision and TP share, only the routed experts
the router selects, attention's KV / index-K bytes at the context) / 8 TB/s, plus 1 us per collective. Dependency
latency is not counted, so the real floor is higher. Starter numbers and the assumptions are in `BLOCKS.md` ("SOL").
Before deciding that a block has nothing left, compare its `graph_profile.py` time with this bound.

## `fast_gate.py`: a ~10-minute subset of the checks

```bash
$NMB_PY dev/fast_gate.py --out ../../runs/fg1      # adds $NMB_GPU_WRAPPER itself, like run_all.sh
```

One persistent engine runs, for the short prompt and 1242 / 8192 / 32768, one ingest and one own-prefill job (TF and
free-running distribution checks with the official thresholds), the own prefill's state check, and the round time.
It skips T0.1, T0.2, T0.4, T0.5, T1.1, T1.2, the 20000 diagnostic, 131072 and the 2nd / 3rd repeats, so it filters candidates between
full checks; only a passing `run_all.sh` makes a checkpoint.

## Result reuse

`run_all.sh` and `fast_gate.py` record a passing result (their own copy of the report) under the content hash of
`starter/runtime` and the `NMB_*` settings that change results (`tests/result_cache.py`) and do not re-run an identical
tree (for example after reverting to a version that
already passed); `--force` re-runs. The evaluator never reuses results.

## `block_bench.py`: check and time one block

Seconds instead of minutes per check: one eager round of the reference variant records the runtime state and the
round context right before and after the target block; every variant then replays only that block from the "before"
snapshot and is compared with the reference "after" snapshot.

```bash
$NMB_GPU_WRAPPER bash -lc "cd $PWD && $NMB_PY dev/block_bench.py --out ../../runs/dev/bb1 \
    --block KM --layer 20 --variants base=engine,cand1=../../work/cand1 --context 1242 --repeats 20"
```

- Blocks: `KI KD KDH KE KA KM KH KT` (`--layer` for KA / KM). The first variant is the reference.
- Report: worst relative L2 of floating outputs, worst match fraction of integer outputs (router ids, top-k
  indices), unexpected writes (tensors the variant changed that the reference block did not), and the eager time
  per call (median per rank, slowest rank).
- Eager timing includes launch overhead: use it to compare variants of the same block, and `ab.py` for round time.

## Other useful entry points

- `python -m engine.run --mode eager|graph --trace-level 1 ...`: per-block device stamps (`README.md`).
- `bash run_all.sh --dry-run`: CPU preflight of the full suite.
- `python tests/test_tolerance_checks.py`: CPU regression of the gate logic.
