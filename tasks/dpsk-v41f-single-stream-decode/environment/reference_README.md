# Reference sources

| directory | source | version |
|---|---|---|
| `naivert_example/` | NaiveRT, public repository `github.com/NaiveAI-Labs/NaiveRT` | commit `79d5704` |
| `sglang/` | SGLang, public repository `github.com/sgl-project/sglang` | tag `v0.5.21` (commit `e00930c`) |

- `naivert_example/` is an inference engine for another model (Naive-N0.5). It shows how fused kernels and a
  persistent, device-driven runtime can be written; it does not cover DeepSeek-V4.1-Flash.
- `sglang/` defines the semantics of DeepSeek-V4.1-Flash used here (model code under `python/sglang/srt/models/`,
  kernels under `python/sglang/kernels/`). The starter's block bodies call kernels from this version, and the reference
  data was produced by this version in CUDA-graph mode.

Both are copies of the public repositories at the versions above (repository metadata removed).
