# Profile Registry (`configs/`)

A Harbor trial is composed from four TOML profiles via `ufb run`:

| Profile | Role | Directory |
|---|---|---|
| `target` | Benchmark task definition & read-only data mounts | `configs/targets/<name>.toml` |
| `harness` | Coding-agent CLI and adapter class | `configs/harnesses/<name>.toml` |
| `llm` | Model identifier, wire API, base URL, and credential env var | `configs/llms/<name>.toml` |
| `site` | Host-specific Harbor binary, mount overrides, and proxy env | `configs/sites/<name>.toml` |

## Common commands

```bash
# List all available targets, harnesses, LLMs, and sites
ufb list

# Offline preflight check (validates profiles, credentials, mounts, and compose)
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode smoke --jobs-dir ./runs --job-name smoke --print

# ~10-minute smoke run + CPU verifier preflight
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode smoke --jobs-dir ./runs --job-name smoke

# Full 8-hour autonomous run + full independent verifier
ufb run --target dsv41f --harness codex-continue --llm openai-api \
  --site my-host --mode full --budget-hours 8 --verify full \
  --jobs-dir ./runs --job-name run1

# Re-render environment/docker-compose.yaml and tests/docker-compose.yaml from target TOML
ufb render-compose --target dsv41f --check
```

## Available profiles

### Harnesses (`configs/harnesses/`)

| Harness | Source | Supported APIs |
|---|---|---|
| `claude-code` / `claude-command` | Preinstalled / npm `Command` | `anthropic_messages` |
| `codex` / `codex-continue` / `codex-command` | Preinstalled / npm `Command` | `openai_responses`, `chatgpt` |
| `kimi-code` / `kimi-code-max` | Preinstalled in task image | `openai_chat_completions` |
| `dsh` / `dsh-max` | Preinstalled in task image | `openai_chat_completions` |
| `zcode` / `zcode-max` | Preinstalled in task image | `anthropic_messages` |

### LLM endpoints (`configs/llms/`)

| LLM profile | Model | API | Credential env var |
|---|---|---|---|
| `openai-api` | `USB_OPENAI_MODEL` | `openai_responses` | `OPENAI_API_KEY` |
| `anthropic-api` | `USB_ANTHROPIC_MODEL` | `anthropic_messages` | `ANTHROPIC_API_KEY` |
| `openai-compatible` | `USB_OPENAI_MODEL` | `openai_chat_completions` | `OPENAI_API_KEY` (+ `USB_OPENAI_BASE_URL`) |
| `claude-gateway` | `ANTHROPIC_MODEL` / `USB_CLAUDE_MODEL` | `anthropic_messages` | `ANTHROPIC_AUTH_TOKEN` (via `USB_CLAUDE_ENV_FILE`) |
| `gpt-6-astra-chatgpt` | `USB_CODEX_MODEL` | `chatgpt` | Host Codex OAuth (`~/.codex/auth.json`) |
| `ark-deepseek-v4.1-flash-max` | `deepseek-v4.1-flash` | `openai_chat_completions` | `ARK_API_KEY` |
| `ark-kimi-k3.1-pro-max` | `kimi-k3.1-pro` | `openai_chat_completions` | `ARK_API_KEY` |
| `ark-glm-5.4` | `glm-5.4` | `anthropic_messages` | `ARK_API_KEY` |

### Site configuration (`configs/sites/`)

Copy `configs/sites/example.toml` to `configs/sites/<your-host>.toml` and set your local host data paths under `[mounts.dsv41f]`:

```toml
hostnames = ["my-gpu-host"]
harbor = "harbor"

[agent_env]
HTTPS_PROXY = "http://127.0.0.1:3128"
HTTP_PROXY = "http://127.0.0.1:3128"
NO_PROXY = "localhost,127.0.0.1,::1"

[mounts.dsv41f]
USB_HOST_CKPT = "/data/ufb/ckpt"
USB_HOST_REF = "/data/ufb/reference_data"
USB_HOST_WCACHE = "/data/ufb/weights_cache"
USB_HOST_CUBINS = "/data/ufb/flashinfer_cubins"
```

## Bringing a custom harness

Use the generic `ultrafast_bench.agents.command:Command` adapter in `configs/harnesses/<name>.toml`. The launcher injects `$UFB_PROMPT_FILE`, `$UFB_MODEL`, and `$UFB_MODEL_URL`, enforces network egress through the host policy proxy (`configs/blocklist.yaml`), meters token usage, and runs the independent offline verifier once the budget finishes.
