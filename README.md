<div align="center">
  <img src="docs/assets/logo.svg" alt="Ultrafast-Bench" width="56" />
  <h1>Ultrafast-Bench</h1>
  <p><b>How well can coding agents build an ultrafast, low-latency inference engine?</b></p>
  <p>
    <a href="https://ultrafast-bench.github.io/"><img src="https://img.shields.io/badge/Website-Project%20Page-1557e6?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page" /></a>
    <a href="https://huggingface.co/datasets/A-suozhang/ultrafast-bench-data"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HF Dataset" /></a>
    <a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash"><img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-4D6BFE?style=for-the-badge&logo=huggingface&logoColor=white" alt="DeepSeek-V4.1-Flash" /></a>
    <a href="https://github.com/ultrafast-bench/ultrafast-bench/pkgs/container/ultrafast-bench"><img src="https://img.shields.io/badge/Docker-GHCR%20Image-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker Image" /></a>
    <a href="docs/quickstart.md"><img src="https://img.shields.io/badge/Docs-Quickstart-059669?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Quickstart Guide" /></a>
  </p>
</div>

**Ultrafast-Bench** evaluates coding agents on end-to-end single-stream (`batch_size = 1`) decode optimization for **DeepSeek-V4.1-Flash** on **4 GPUs (TP = 4)**. Starting from a verified runtime (~545 TPS), each agent has **8 hours** with no human in the loop to rewrite block-internal CUDA, Triton, or CuTe-DSL kernels inside an isolated container, graded afterward by a separate offline verifier via external CUDA events across `1K / 8K / 32K / 128K` contexts.

<div align="center">
  <img src="docs/assets/architecture.svg" alt="Ultrafast-Bench overview" width="100%" />
</div>

## Leaderboard

<div align="center">
  <img src="docs/assets/leaderboard.svg" alt="Ultrafast-Bench Leaderboard" width="100%" />
</div>

<sub>Verified 8-hour autonomous runs across 14 models on DeepSeek-V4.1-Flash (4 GPUs, TP = 4). See the <a href="https://ultrafast-bench.github.io/">project page</a> for the interactive trade-off chart, 24 h case study (1,115 TPS, 2.05×), and solving trajectories.</sub>

## Task format

Ultrafast-Bench uses the [Harbor](https://www.harborframework.com/docs/tasks) task format (`tasks/dpsk-v41f-single-stream-decode/`):

```text
task.toml         Metadata, 8 h budget, GPU/memory limits
instruction.md    The prompt and rules the agent sees
environment/      Task Dockerfile (FROM prebuilt base image) and docker-compose.yaml
tests/            Separate offline verifier, frozen-file restore, external timing
solution/         Baseline oracle script (solve.sh)
```

- **Harbor solve container (`environment/`)**: runs the agent in an isolated container (`network_mode: none`) behind a logged host proxy that allows model APIs and public docs while blocking known answers; mounts read-only weights, starter runtime, self-check/profiling tools, and reference code, with edits scoped to block internals (`blocks.py`, `kern.py`, custom kernels).
- **Public offline verifier (`tests/`)**: runs in a separate clean container after the agent stops — copies the submitted repo, restores frozen runtime files from trusted copies, runs compliance and numerical accuracy gates (T0–T2, R1–R5), and measures latency across `1K / 8K / 32K / 128K` via external CUDA events (`hidden_verified: 0`). Official leaderboard grading additionally mounts a verifier-only held-out prompt suite (`NMB_HIDDEN`, `hidden_verified: 1`).

Each trial writes:

```text
runs/<job>/<trial>/
    artifacts/task/                Submitted engine git repository
    verifier/logs/verifier/
        reward.json                Structured score (geomean speedup, qualified, hidden_verified)
        all.report.md              Public suite report (T0–T2, R1–R5)
        hidden.report.md           Held-out prompt report (when NMB_HIDDEN is mounted)
    agent/                         Full trajectory and tool logs
    result.json                    Timings, token usage, and API-equivalent cost
```

## Quickstart

Before running, choose two things (full step-by-step guide in **[docs/quickstart.md](docs/quickstart.md)**):

1. **Compute backend**: your own 4-GPU server ([Docker](docs/quickstart.md#option-a--your-own-gpu-server-docker-4-gpus--nvidia-container-toolkit)) or cloud 4-GPU sandboxes ([Modal](docs/quickstart.md#option-b--rent-cloud-gpus-on-modal-4-gpu-sandboxes-billed-by-the-second)).
2. **Harness & auth**: a preinstalled CLI (`claude-code`, `codex-continue`, `kimi-code`, `dsh`, `zcode`) or [custom TOML](docs/quickstart.md#c-bring-your-own-harness-or-model-two-toml-files-no-python-required), authenticated via [API key](docs/quickstart.md#a-standard-api-keys-recommended-for-fresh-setups) (env var / Modal Secret) or [personal subscription](docs/quickstart.md#b-personal-subscription-sign-in-codex-chatgpt--claude-subscription) (Codex ChatGPT / Claude OAuth).

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/ultrafast-bench/ultrafast-bench.git
cd ultrafast-bench
pip install -e ".[docker]"                                      # or pip install -e ".[modal]" for Modal

# Option A — Docker (local 4 GPUs) + API key
ufb setup --data-dir /data/ufb --site my-host                   # one-time data, image, task & weight cache
export OPENAI_API_KEY=... USB_OPENAI_MODEL=gpt-6.2-astra
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode smoke --jobs-dir ./runs --job-name smoke
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode full --budget-hours 8 --verify full \
  --jobs-dir ./runs --job-name run1

# Option B — Modal (cloud 4 GPUs) + subscription / API secret
bash scripts/run/harbor_modal.sh stage-hf --volume ufb-data \
  --build-weights-cache --image ghcr.io/ultrafast-bench/ultrafast-bench:agents-aot-20261201
bash scripts/run/harbor_modal.sh trial run --execute --volume ufb-data \
  --image ghcr.io/ultrafast-bench/ultrafast-bench:agents-aot-20261201 \
  --seconds 28800 --budget-usd 420 --model gpt-6.2-astra --effort high --credential my-codex-login
```

## Repository layout

```text
starter/runtime/                       Benchmark target: TP4 decode engine, dev profiling tools, and public self-checks (starter/runtime/tests/)
tasks/dpsk-v41f-single-stream-decode/  Harbor task definition (instruction.md, task.toml, Dockerfile) and separate offline verifier (tasks/.../tests/)
src/ultrafast_bench/                   Installable Python framework: `ufb` CLI, `ufb setup`, Harbor agent adapters, Modal launcher, host policy proxy
configs/                               Target, harness, LLM, and site TOML profiles, network blocklist, and model price table
scripts/                               Task payload builder (called by `ufb setup`), local weight-cache builder, and Docker/Modal entry scripts
reference_code/                        Shallow git submodules (NaiveRT example + unfused SGLang v0.5.21 reference)
tests/                                 CPU unit tests for the benchmark framework itself (CLI, proxy, Modal, packaging — not part of agent grading)
```

## Documentation

- **Guides (`docs/`)**: [Quickstart](docs/quickstart.md) · [Profiles](docs/profiles.md) · [Network policy](docs/network_policy.md) · [Data bundle](docs/data_bundle.md) · [Environment](docs/environment.md) · [Reference code](docs/reference_code.md)
- **In-task files**: [Task instruction](tasks/dpsk-v41f-single-stream-decode/instruction.md) · [Starter runtime](starter/runtime/README.md)

## License

The original code in this repository is licensed under the [Apache License 2.0](LICENSE).
The starter runtime adapts unfused kernel sequences from [SGLang](https://github.com/sgl-project/sglang) (Apache 2.0); third-party code, model checkpoints, and external datasets retain their respective licenses.
