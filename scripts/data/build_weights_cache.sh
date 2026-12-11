#!/usr/bin/env bash
# Build or verify the TP=4 processed-weight cache (NMB_WCACHE) locally using the task Docker image.
#
# Because engine/weights.py hashes checkpoint file names, sizes, and mtimes into the 20-char cache key,
# each host builds its own weights_cache directly from the official DeepSeek-V4.1-Flash checkpoint once
# (no extra 511 GiB download required).
#
# Usage:
#   bash scripts/data/build_weights_cache.sh --ckpt /data/ufb/ckpt --out /data/ufb/weights_cache
#   bash scripts/data/build_weights_cache.sh --ckpt /data/ufb/ckpt --out /data/ufb/weights_cache --gpus 0,1,2,3
#   bash scripts/data/build_weights_cache.sh --ckpt /data/ufb/ckpt --out /data/ufb/weights_cache --check-only
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TASK="$ROOT/tasks/dpsk-v41f-single-stream-decode"
DEFAULT_IMAGE=$(awk '/^FROM / {print $2; exit}' "$TASK/environment/Dockerfile")

CKPT=""
OUT=""
GPUS="0,1,2,3"
IMAGE="$DEFAULT_IMAGE"
WORLD=4
FORCE=0
CHECK_ONLY=0
EXTRA_MOUNTS=()

usage() {
  cat <<EOF
Usage: bash scripts/data/build_weights_cache.sh --ckpt DIR --out DIR [options]

Options:
  --ckpt DIR           Host path to DeepSeek-V4.1-Flash checkpoint (read-only)
  --out DIR            Host path to writable weights_cache destination
  --gpus LIST          GPU indices for Docker (default: 0,1,2,3; 1 GPU runs ranks sequentially)
  --image REF          Task base image (default: FROM in environment/Dockerfile)
  --world N            TP world size (default: 4)
  --force              Rebuild existing rank shards
  --check-only         CPU-only preflight: print expected keys and verify an existing cache
  --extra-mount SPEC   Additional docker -v mount (repeatable, e.g. for symlinked cache targets)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt)        CKPT="$2"; shift 2 ;;
    --out)         OUT="$2"; shift 2 ;;
    --gpus)        GPUS="$2"; shift 2 ;;
    --image)       IMAGE="$2"; shift 2 ;;
    --world)       WORLD="$2"; shift 2 ;;
    --force)       FORCE=1; shift ;;
    --check-only)  CHECK_ONLY=1; shift ;;
    --extra-mount) EXTRA_MOUNTS+=("-v" "$2"); shift 2 ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "build_weights_cache: unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$CKPT" && -n "$OUT" ]] || { echo "build_weights_cache: --ckpt and --out are required" >&2; usage >&2; exit 2; }
[[ -f "$CKPT/config.json" ]] || { echo "build_weights_cache: $CKPT/config.json not found" >&2; exit 2; }
CKPT=$(cd "$CKPT" && pwd -P)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd -P)

DOCKER_ARGS=(
  run --rm
  --network=none
  -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1
  -v "$CKPT:/data/ckpt:ro"
  -v "$ROOT/starter/runtime:/opt/ufb/starter/runtime:ro"
  -v "$TASK/tests/weight_cache.py:/opt/ufb/weight_cache.py:ro"
  -v "$ROOT/src/ultrafast_bench/packaging/build_weight_cache.py:/opt/ufb/build_weight_cache.py:ro"
)

PY_ARGS=(
  /opt/nmb/venv/bin/python /opt/ufb/build_weight_cache.py
  --runtime /opt/ufb/starter/runtime
  --checkpoint /data/ckpt
  --output /data/weights_cache
  --weight-cache-script /opt/ufb/weight_cache.py
  --world "$WORLD"
)

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  DOCKER_ARGS+=(--runtime=runc -e CUDA_VISIBLE_DEVICES="" -v "$OUT:/data/weights_cache:ro")
  PY_ARGS+=(--check-only)
else
  DOCKER_ARGS+=(--gpus "\"device=$GPUS\"" --shm-size=64g --ulimit memlock=-1 --ulimit stack=67108864 -v "$OUT:/data/weights_cache")
  [[ "$FORCE" -eq 1 ]] && PY_ARGS+=(--force)
fi

if [[ ${#EXTRA_MOUNTS[@]} -gt 0 ]]; then
  DOCKER_ARGS+=("${EXTRA_MOUNTS[@]}")
fi

exec docker "${DOCKER_ARGS[@]}" "$IMAGE" "${PY_ARGS[@]}"
