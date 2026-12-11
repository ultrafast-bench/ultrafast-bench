# `reference_code/`

Both directories are shallow git submodules pinned at fixed commits. Fetch them with:

```bash
git submodule update --init --depth 1
```

| Directory | Upstream | Commit | Purpose |
|---|---|---|---|
| `naivert_example/` | [NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT) | `79d5704` | Public reference low-latency decode engine (`Naive-N0.5-Flash`, no DeepSeek-V4.1 code) |
| `sglang_unfused_reference/` | [sgl-project/sglang](https://github.com/sgl-project/sglang) (`v0.5.21`) | `e00930c` | Unfused SGLang v0.5.21 golden reference for DeepSeek-V4.1-Flash (`deepseek_v4.py`, DSpark) |
