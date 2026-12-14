# Quickstart Guide

A fresh Ultrafast-Bench run starts with **two choices** (Step 0), followed by four execution steps:

- [0. Choose your setup](#0-choose-your-setup)
- [1. Get the benchmark (once)](#1-get-the-benchmark-once)
- [2. Configure your agent & credentials](#2-configure-your-agent--credentials)
- [3. Smoke run](#3-smoke-run)
- [4. Full 8-hour run & verification](#4-full-8-hour-run--verification)

---

## 0. Choose your setup

| Decision | Options | Jump to |
|---|---|---|
| **Where to run (GPUs)** | **Your own 4-GPU server** (Docker + NVIDIA Container Toolkit) **or** **Modal cloud** (4-GPU sandboxes, billed per second) | [Option A (Docker)](#option-a--your-own-gpu-server-docker-4-gpus--nvidia-container-toolkit) · [Option B (Modal)](#option-b--rent-cloud-gpus-on-modal-4-gpu-sandboxes-billed-by-the-second) |
| **Coding-agent harness** | Preinstalled (`claude-code`, `codex-continue`, `kimi-code`, `dsh`, `zcode`) or **your own CLI** via TOML | [Profiles](#2-configure-your-agent--credentials) · [Bring your own](#c-bring-your-own-harness-or-model-two-toml-files-no-python-required) |
| **Authentication mode** | **Standard API key** (shell env var on Docker, or Modal Secret on Modal) **or** **personal subscription sign-in** (Codex ChatGPT `~/.codex/auth.json` / Modal Volume, or Claude `setup-token` / Modal Secret) | [API keys](#a-standard-api-keys-recommended-for-fresh-setups) · [Subscriptions](#b-personal-subscription-sign-in-codex-chatgpt--claude-subscription) |

---

## 1. Get the benchmark (once)

Install the launcher (`ufb` CLI):

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/ultrafast-bench/ultrafast-bench.git
cd ultrafast-bench
# Docker hosts (ufb CLI + host policy proxy + Harbor + hf CLI):
pip install -e ".[docker]"
# Modal cloud hosts:
# pip install -e ".[modal]"
```

Docker and Modal use the same [public base image](environment.md). No GHCR login is required.
If an earlier checkout returns `401 Unauthorized`, update the checkout and rerun setup.
Both the task and verifier Dockerfiles pin the image by digest.

Choose where trials run:

### Option A — Your own GPU server (Docker, 4 GPUs + NVIDIA Container Toolkit)

```bash
ufb setup --data-dir /data/ufb --site my-host
```

`ufb setup` is idempotent (already-downloaded data, images, and verified weight caches are skipped; pass `--dry-run` to preview without changing anything). It downloads the public dataset and checkpoint, restores FlashInfer cubins, pulls the pinned base image, packs the Harbor task + trusted verifier copy, builds the TP4 weight cache locally, and writes `configs/sites/my-host.toml`.

<details>
<summary>Manual step-by-step host setup (equivalent to <code>ufb setup</code>)</summary>

```bash
# 1. Download public benchmark reference data and model checkpoint
hf download A-suozhang/ultrafast-bench-data --repo-type dataset --local-dir /data/ufb
hf download deepseek-ai/DeepSeek-V4.1-Flash --local-dir /data/ufb/ckpt
bash /data/ufb/restore.sh

# 2. Pull the prebuilt task base image and pack the Harbor task payload + trusted verifier copy
docker pull ghcr.io/a-suozhang/ultraspeed-bench-modal@sha256:e07716c8dfc04bcb29fec2d6688c61fd1d94030d9f238a9eba799cd479af8982
bash scripts/build/build_harbor_task.sh

# 3. Prebuild the TP4 processed-weight cache locally from your checkpoint (once; no extra 511 GiB download)
bash scripts/data/build_weights_cache.sh --ckpt /data/ufb/ckpt --out /data/ufb/weights_cache

# 4. Configure host mount paths in a site profile
cp configs/sites/example.toml configs/sites/my-host.toml
```

Point `configs/sites/my-host.toml` at `/data/ufb` (`USB_HOST_CKPT`, `USB_HOST_REF`, `USB_HOST_WCACHE`, `USB_HOST_CUBINS`) and your host Nsight Systems directory (`USB_HOST_NSYS`). Use `--check-only` on `build_weights_cache.sh` to verify an existing weight cache on CPU without GPUs.

</details>

### Option B — Rent cloud GPUs on Modal (4-GPU sandboxes, billed by the second)

```bash
pip install -e ".[modal]" && modal setup

# Stage HF dataset + checkpoint directly into your Modal Volume in the cloud, then prebuild TP4 weights_cache
bash scripts/run/harbor_modal.sh stage-hf --volume ufb-data \
  --build-weights-cache --image ghcr.io/a-suozhang/ultraspeed-bench-modal@sha256:e07716c8dfc04bcb29fec2d6688c61fd1d94030d9f238a9eba799cd479af8982
```

`stage-hf` downloads HF data in a CPU-only sandbox and builds `weights_cache` + `READY.json` directly into your Modal Volume (~4 min on 4 GPUs, ≈ \$3.50 total; no local disk or 511 GiB upload needed).

---

## 2. Configure your agent & credentials

Five harnesses (`claude-code`, `codex-continue`, `kimi-code`, `dsh`, `zcode`) are preinstalled in the task image; custom CLIs mount read-only at `/opt/harness` via `Command`. Run `ufb list` to inspect all profiles.

Credentials stay outside the repository and are injected into the agent only — never logged or exposed to the verifier.

### A. Standard API keys (recommended for fresh setups)

Export the provider key in your shell:

| Provider / Endpoint | `--harness` | `--llm` | Required environment variables |
|---|---|---|---|
| **OpenAI API** | `codex-continue` | `openai-api` | `OPENAI_API_KEY`, `USB_OPENAI_MODEL` (e.g. `gpt-6.2-astra`) |
| **Anthropic API** | `claude-code` | `anthropic-api` | `ANTHROPIC_API_KEY`, `USB_ANTHROPIC_MODEL` (e.g. `claude-opus-5-5`) |
| **Any OpenAI-compatible** | `kimi-code` / `dsh` | `openai-compatible` | `OPENAI_API_KEY`, `USB_OPENAI_BASE_URL`, `USB_OPENAI_MODEL` |
| **Volcano Ark** | `dsh-max` / `kimi-code-max` / `zcode-max` | `ark-deepseek-v4.1-flash-max` / `ark-kimi-k3.1-pro-max` / `ark-glm-5.4` | `ARK_API_KEY` |

On **Modal**, store API keys once as a Modal Secret instead of local environment variables:

```bash
modal secret create ufb-agent-keys OPENAI_API_KEY=... # or ANTHROPIC_API_KEY / ARK_API_KEY
```

### B. Personal subscription sign-in (Codex ChatGPT / Claude subscription)

- **On Docker (local host sign-in)**
  - **Codex (`--llm gpt-6-astra-chatgpt`)**: sign in once on the host (`codex -c 'cli_auth_credentials_store="file"' login`), which writes `~/.codex/auth.json` for Harbor to mount into the agent.
  - **Claude Code**: run `claude setup-token` and export `CLAUDE_CODE_OAUTH_TOKEN=...` (or point `USB_CLAUDE_ENV_FILE` at a private env file when using `--llm claude-gateway`).

- **On Modal (store sign-in once in your Modal workspace)**

  ```bash
  # Codex ChatGPT sign-in → private Modal Volume
  export CODEX_HOME=$(mktemp -d)
  codex -c 'cli_auth_credentials_store="file"' login
  modal volume create --version 2 my-codex-login
  modal volume put my-codex-login "$CODEX_HOME/auth.json" /auth.json
  bash scripts/run/harbor_modal.sh agent --credential my-codex-login codex login status

  # Claude subscription token → Modal Secret (`my-claude-login` with CLAUDE_CODE_OAUTH_TOKEN)
  claude setup-token
  bash scripts/run/harbor_modal.sh agent --credential my-claude-login claude-code auth status
  ```

### C. Bring your own harness or model (two TOML files, no Python required)

Create `configs/harnesses/my-agent.toml` using the generic `Command` adapter, and `configs/llms/my-endpoint.toml`:

```toml
# configs/harnesses/my-agent.toml
agent      = "ultrafast_bench.agents.command:Command"
version    = "1.2.3"
source     = "npm"
npm        = "my-agent@1.2.3"
check      = "my-agent --version"
run        = 'my-agent -p "$(cat $UFB_PROMPT_FILE)"'
tty        = false
env        = ["MY_API_KEY"]
apis       = ["openai_chat_completions"]
```

```toml
# configs/llms/my-endpoint.toml
model       = "openai/my-model"
api         = "openai_chat_completions"
base_url    = "https://api.my-llm.com/v1"
api_key_env = "MY_API_KEY"
```

The benchmark passes `$UFB_PROMPT_FILE`, `$UFB_MODEL`, and `$UFB_MODEL_URL`, meters API tokens through the host policy proxy, and handles the 8-hour budget and independent verification. See [Profile registry](profiles.md).

---

## 3. Smoke run

Always validate profiles, credentials, and mounts offline before reserving GPUs, then run a short smoke check:

### Docker

```bash
# Offline preflight only (no GPU)
export OPENAI_API_KEY=... USB_OPENAI_MODEL=gpt-6.2-astra
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode smoke --jobs-dir ./runs --job-name smoke --print

# ~10 min agent run + CPU verifier preflight
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode smoke --jobs-dir ./runs --job-name smoke
```

### Modal

```bash
bash scripts/run/harbor_modal.sh --mode plan          --image <ghcr-digest> --volume ufb-data
bash scripts/run/harbor_modal.sh --mode verify-inputs --image <ghcr-digest> --volume ufb-data
bash scripts/run/harbor_modal.sh --mode cpu-smoke     --image <ghcr-digest> --volume ufb-data
bash scripts/run/harbor_modal.sh --mode gpu-smoke     --image <ghcr-digest> --volume ufb-data
```

---

## 4. Full 8-hour run & verification

### Docker

```bash
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode full --budget-hours 8 --verify full \
  --jobs-dir ./runs --job-name run1
```

A full Docker trial runs ~8 hours of autonomous optimization followed by ~45 minutes of independent verification (~9 hours total). Results land in `runs/<job>/<trial>/`:

```text
runs/<job>/<trial>/
    artifacts/task/                Submitted engine git repository
    verifier/logs/verifier/
        reward.json                Structured reward (geomean speedup, qualified, hidden_verified, per-tier ms)
        all.report.md              Public suite gate report (T0–T2, R1–R5)
        hidden.report.md           Hidden-prompt gate report (H1.2–H1.4, H2.2; present when NMB_HIDDEN is mounted)
    agent/                         Full harness trajectory and tool logs
    result.json                    Stage timings, token usage, and API-equivalent cost
```

### Modal

```bash
# Dry-run resource & cost plan (no GPU allocated)
bash scripts/run/harbor_modal.sh trial plan --seconds 28800 --budget-usd 420 \
  --model gpt-6.2-astra --effort high

# CPU admission preflight (checks network policy, Codex subscription, and /task payload)
bash scripts/build/build_harbor_task.sh
bash scripts/run/harbor_modal.sh trial preflight --execute --volume ufb-data \
  --seconds 28800 --budget-usd 420 --model gpt-6.2-astra --effort high \
  --credential my-codex-login

# Launch full 8-hour solve on Modal (4 GPUs) and export submission archive
bash scripts/run/harbor_modal.sh trial run --execute --volume ufb-data \
  --seconds 28800 --budget-usd 420 --model gpt-6.2-astra --effort high \
  --credential my-codex-login
```

Modal executes the 8-hour solve in an isolated 4-GPU sandbox, exports `submission.tar.gz` and logs to your Modal Volume, and terminates GPUs automatically (`--budget-usd 420` covers the conservative non-preemptible upper bound; typical GPU rent is ≈ \$240–260 per full 8 h trial).

### Verification modes

- **Public self-verification (default for open-source users)**: leave `USB_HOST_HIDDEN` unset; the separate verifier runs the full public suite (`T0–T2`, `R1–R5`) and records `hidden_verified: 0` with `reward` equal to the public 4-tier geomean speedup.
- **Official held-out grading (maintainers)**: set `USB_HOST_HIDDEN=/path/to/hidden_fixtures` (mounted **only** into the separate verifier via `tests/docker-compose.yaml`, never into the agent) and `USB_REQUIRE_HIDDEN=1`. Both public and hidden suites (`H1.2–H1.4`, `H2.2`) must pass for `qualified: 1`, `hidden.report.md` is emitted, and `reward` is scored on `hidden_speedup_geomean` (`hidden_verified: 1`).
