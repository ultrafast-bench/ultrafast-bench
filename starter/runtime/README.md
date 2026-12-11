# DeepSeek-V4.1-Flash persistent decode runtime

DeepSeek-V4.1-Flash on a persistent, device-driven decode runtime: TP = 4, DSpark speculative decoding (5 draft rows,
6 verify rows per round). Each rank runs one CUDA graph per round, in block order

```
KI -> KD -> KDH -> KE -> (KA_i, KM_i) x 40 -> KH -> KT      (KT tail-launches the graph again)
```

and the host launches the loop once. The block bodies are SGLang v0.5.21's unfused kernel sequences. Block list,
interfaces, sync points and the kernel budget: [`BLOCKS.md`](BLOCKS.md). Checks: [`TESTS.md`](TESTS.md).

## What is there

| aspect | state |
|---|---|
| decode loop | device-driven: the KT block updates the round state and prepares the next round's metadata; the runtime tail records outputs, counts rounds and relaunches the graph |
| memory | every buffer the loop touches is allocated before capture; memory is unchanged across the loop |
| communication | TP = 4, SGLang's push all-reduce on torch symmetric memory inside the loop (no NCCL in the loop) |
| DSpark | R_D = 5 draft rows, R_V = 6 verify rows; accept / commit on the device (fixed) |
| prefill | `engine/prefill.py`: eager, SGLang's extend kernels, chunks of 16384 rows; any prompt up to the static context |
| context | KV and indexer tables allocated statically for `--max-ctx` (up to 131328 = 128K + 256) |
| persistent engine | `engine/server.py`: loads weights and captures the graphs once, then runs jobs dropped into a directory |

**Baseline** (unfused starter, R_D = 5, device timestamps, median round period from round 2):

| context (tokens) | 10 | 1242 | 8192 | 32768 | 131072 |
|---|---|---|---|---|---|
| ms / round | 6.29 | 6.40 | 6.39 | 6.43 | 6.52 |

Round times vary by about ±8% between runs; compare two versions back to back on the same machine.

## Layout

```
engine/      blocks.py (block bodies) and kern.py (their kernel entry points): the part to optimize
             round.py, tail.py (runtime tail of KT), engine.py, rt.py, state.py, kern_rt.py, prefill.py, run.py, server.py,
             paths.py: runtime (restored at evaluation)
             weights.py, ckpt.py, isolate.py, engram_tables.py: frozen weight loading and processing
             frozen_files.json: authoritative runtime/loader restore list
csrc/        nmb_rt.cu: device-side graph relaunch, graph audit
dev/         development tools (ab.py: variant A/B + short TF screen, resident mode; graph_profile.py: in-graph
             per-block / per-kernel time; fast_gate.py: ~10-minute subset of the checks); see dev/README.md
tests/       the checks (run_suite.sh: every GPU check on one persistent engine, T1.2 inside the T1.3 jobs;
             report.py: T0.1-T0.5, T1.1-T1.4; see TESTS.md)
notes/       SGLang v0.5.21 semantics read from its source (attention, MoE / head, DSpark accept, prefill)
env.sh       paths and interpreter for the shell entry points
run_all.sh   every check, one command
```

## Running

Keep `TMPDIR` short (the default `/tmp` is fine): the TP all-reduce rendezvous binds a unix socket under it, and a
socket path longer than 108 bytes fails ("Failed to bind socket: Invalid argument", then crashes on other ranks).

| variable | default | meaning |
|---|---|---|
| `NMB_CKPT` | `/local_models/DeepSeek-V4.1-Flash-1017` | checkpoint (read only) |
| `NMB_REF` | `<task root>/reference_data` | SGLang reference data (see `TESTS.md`) |
| `NMB_RUNS` | `<task root>/runs` | outputs |
| `NMB_PY` | `python3` | interpreter with the preinstalled packages |
| `NMB_GPU_WRAPPER` | empty | optional command prefix for the GPU part |
| `NMB_WCACHE` | `<task root>/cache/wcache` | processed-weight cache (`0` = off) |

```bash
bash starter/runtime/run_all.sh            # every check; writes <runs>/all.report.{json,md}
                                           # (a tree that already passed is not re-run; --force re-runs it)
bash starter/runtime/run_all.sh --dry-run  # CPU preflight only
```

Single runs: `python -m engine.run --mode graph --out <file>` (from `starter/runtime/`; `--prompt-json` for an own
prefill of a reference prompt, `--max-ctx`, `--budget`); persistent engine: `tests/with_server.sh` and
`tests/client.py`.
