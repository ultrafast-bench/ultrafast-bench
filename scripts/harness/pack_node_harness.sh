#!/bin/bash
# Pack an npm-distributed harness CLI into a self-contained directory for the /opt/harness mount (docs/profiles.md).
#
#   bash scripts/harness/pack_node_harness.sh <npm spec, pinned> <bin name> <out dir>
#   e.g. bash scripts/harness/pack_node_harness.sh @openai/codex@0.173.0 codex /data/harness/codex-0.173.0
#
# Installs inside the agents image (same Node, same linux-x64 platform packages) with the output directory mounted at
# /opt/harness, the path it is later mounted at, so nothing path-dependent changes.  npm needs registry access here
# (http_proxy / https_proxy are passed through); the trial itself does not.  Ends by running `<bin> --version` from a
# read-only mount, as a trial will.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SPEC=${1:?npm spec, e.g. @openai/codex@0.173.0}; BIN=${2:?bin name}; OUT=${3:?out dir}
case "$SPEC" in *@[0-9]*) ;; *) echo "pack: pin a version (<pkg>@<version>)" >&2; exit 2 ;; esac
# The image the harness will run in (ufb pack passes the target's; default: the dsv41f task's).
IMAGE=${USB_PACK_IMAGE:-$(sed -n 's/^FROM //p' "$ROOT/tasks/dpsk-v41f-single-stream-decode/environment/Dockerfile" | head -1)}
docker image inspect "$IMAGE" >/dev/null || { echo "pack: agents image $IMAGE missing" >&2; exit 2; }
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT")" ] || { echo "pack: $OUT is not empty" >&2; exit 2; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd -P)
# A killed `docker run` client leaves its container running; name it and remove it on any exit.
NAME=usb-pack-$$
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
# Downloading a CLI with native platform packages can take minutes through a proxy (codex 0.171.0: ~6 min).
docker run --rm --name "$NAME" -e http_proxy="${http_proxy:-}" -e https_proxy="${https_proxy:-}" -e npm_config_cache=/tmp/npm \
  -v "$OUT":/opt/harness "$IMAGE" \
  bash -c "npm install -g --prefix /opt/harness --no-fund --no-audit --foreground-scripts '$SPEC' && chown -R $(id -u):$(id -g) /opt/harness"
[ -e "$OUT/bin/$BIN" ] || { echo "pack: $OUT/bin/$BIN was not created" >&2; exit 2; }
docker run --rm --network none -v "$OUT":/opt/harness:ro -e PATH="/opt/harness/bin:/opt/node/bin:/usr/local/bin:/usr/bin:/bin" \
  "$IMAGE" bash -c "command -v $BIN && $BIN --version"
echo "PACKED $SPEC -> $OUT (USB_HOST_HARNESS=$OUT, --agent-kwarg version=<that version>)"
