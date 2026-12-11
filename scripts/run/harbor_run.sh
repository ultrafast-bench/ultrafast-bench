#!/bin/bash
# Run one Harbor trial with docker on a shared GPU host.  Usually called by src/ultrafast_bench/cli.py run (docs/profiles.md);
# direct use still works:
#
#   USB_GPUS=0,1,2,3 bash scripts/run/harbor_run.sh --jobs-dir <dir> -a oracle [any other `harbor run` flags]
#
# USB_TARGET (default dsv41f) names the target profile configs/targets/<name>.toml: its task directory and data mounts.
# The queue ticket owns the GPUs for the whole trial (agent and verifier containers); the containers get exactly the
# granted GPUs (CUDA_VISIBLE_DEVICES from the ticket -> USB_GPUS -> docker-compose.yaml device_ids).  Run without a
# ticket only on a machine nobody else uses (USB_GPUS then defaults to the target's first N GPUs).
# Prerequisites on the host: docker with the nvidia runtime, the prebuilt task base image, the
# generated task parts (scripts/build/build_harbor_task.sh), Harbor (HARBOR), and the host policy proxy dependencies
# (docs/network_policy.md). USB_EGRESS_UPSTREAM selects a site proxy when needed.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HARBOR=${HARBOR:-harbor}
export HARBOR
# src/ultrafast_bench/cli.py needs Python >= 3.11 (tomllib); the Harbor venv's interpreter has it.
if [ -z "${USB_PY:-}" ]; then
  if [ -x "$(dirname "$HARBOR")/python" ]; then
    USB_PY="$(dirname "$HARBOR")/python"
  else
    USB_PY=python3
  fi
fi
export USB_TARGET=${USB_TARGET:-dsv41f}
# Inside a queue ticket its CUDA_VISIBLE_DEVICES are the GPUs this trial owns: they win over a USB_GPUS left in the env.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  [ -z "${USB_GPUS:-}" ] || [ "$USB_GPUS" = "$CUDA_VISIBLE_DEVICES" ] \
    || echo "harbor_run: WARNING ignoring USB_GPUS=$USB_GPUS, the ticket granted $CUDA_VISIBLE_DEVICES" >&2
  export USB_GPUS=$CUDA_VISIBLE_DEVICES
fi
# Every target check (data mounts, required task files, compose vs profile, GPU count, agents image), then exports of
# USB_TASK, the data mount paths and the default USB_GPUS.  usb.py run did the same checks before taking the queue.
exports=$("$USB_PY" "$ROOT/src/ultrafast_bench/cli.py" target-env --target "$USB_TARGET" ${USB_SITE:+--site "$USB_SITE"}) || exit 2
eval "$exports"
# Extra harness directory, mounted read-only at /opt/harness.  Unset: an empty directory.  Set: bin/ must exist and
# every symlink must be relative and stay inside (the directory sits at /opt/harness in the container).
if [ -n "${USB_HOST_HARNESS:-}" ]; then
  USB_HOST_HARNESS=$(cd "$USB_HOST_HARNESS" && pwd) || { echo "harbor_run: USB_HOST_HARNESS not found" >&2; exit 2; }
  "$USB_PY" "$ROOT/src/ultrafast_bench/cli.py" check-harness --dir "$USB_HOST_HARNESS" || exit 2
else
  USB_HOST_HARNESS=/tmp/ultraspeed-bench-no-harness
  mkdir -p "$USB_HOST_HARNESS"
  [ -z "$(ls -A "$USB_HOST_HARNESS")" ] || { echo "harbor_run: $USB_HOST_HARNESS must stay empty" >&2; exit 2; }
fi
export USB_HOST_HARNESS
# Optional weight-cache symlink targets directory (empty placeholder when cache entries are regular files).
if [ "${USB_HOST_WCACHE_TARGETS:-}" = "/tmp/ultraspeed-bench-no-wcache-targets" ]; then
  mkdir -p "$USB_HOST_WCACHE_TARGETS"
fi
# Verifier-only hidden fixtures (mounted only by tests/docker-compose.yaml, never by the agent container).
# When unset or pointing at the empty placeholder, ensure the placeholder exists so Docker bind-mount succeeds.
if [ -z "${USB_HOST_HIDDEN:-}" ] || [ "${USB_HOST_HIDDEN}" = "/tmp/ultraspeed-bench-no-hidden" ]; then
  USB_HOST_HIDDEN=/tmp/ultraspeed-bench-no-hidden
  mkdir -p "$USB_HOST_HIDDEN"
  [ -z "$(ls -A "$USB_HOST_HIDDEN")" ] || { echo "harbor_run: $USB_HOST_HIDDEN must stay empty" >&2; exit 2; }
fi
export USB_HOST_HIDDEN
# Record the agents image and the mounted harness directory next to Harbor's result.json (whose agent_info has the
# harness name / version / model).
# Old launch scripts also pass Harbor's short agent names directly to this entry point.
agent_class() {
  case "$1" in
    claude-code) echo ultrafast_bench.agents.preinstalled:ClaudeCode ;;
    codex)       echo ultrafast_bench.agents.preinstalled:Codex ;;
    kimi-code)   echo ultrafast_bench.agents.preinstalled:KimiCode ;;
    *)           printf '%s\n' "$1" ;;
  esac
}
JOBS_DIR=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --jobs-dir)   JOBS_DIR=${args[i+1]-} ;;
    --jobs-dir=*) JOBS_DIR=${args[i]#*=} ;;
    -a|--agent)   if ((i + 1 < ${#args[@]})); then args[i+1]=$(agent_class "${args[i+1]}"); fi ;;
    --agent=*|-a=*) args[i]="${args[i]%%=*}=$(agent_class "${args[i]#*=}")" ;;
    --) break ;;
  esac
done
if [ -n "$JOBS_DIR" ]; then
  mkdir -p "$JOBS_DIR"
  "$USB_PY" "$ROOT/src/ultrafast_bench/cli.py" provenance --target "$USB_TARGET" --harness-dir "$USB_HOST_HARNESS" \
    > "$JOBS_DIR/provenance.$(date -u +%Y%m%dT%H%M%SZ).$$.json"
fi
# Repository agents (src/ultrafast_bench/agents) are passed as --agent ultrafast_bench.agents.<module>:<Class>.
echo "harbor_run: target $USB_TARGET, GPUs $USB_GPUS (ticket ${GPU_QUEUE_TICKET_ID:-none}), task $USB_TASK, harness dir $USB_HOST_HARNESS"
if [ -n "${USB_NETWORK_PY:-}" ]; then
  NETWORK_PY=$USB_NETWORK_PY
elif [ -x "$ROOT/.network-venv/bin/python" ]; then
  NETWORK_PY="$ROOT/.network-venv/bin/python"
elif "$USB_PY" -c "import mitmproxy" >/dev/null 2>&1; then
  NETWORK_PY="$USB_PY"
else
  echo "harbor_run: network policy dependency missing; install with \`pip install -e \".[network]\"\` or see docs/network_policy.md" >&2
  exit 2
fi
exec "$NETWORK_PY" -m ultrafast_bench.network.run "${args[@]}"
