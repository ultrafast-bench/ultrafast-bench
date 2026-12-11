#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${MODAL_PYTHON:-python3}
case "${1:-}" in
  trial)
    shift
    exec "$PYTHON" -m ultrafast_bench.modal.trial "$@"
    ;;
  smoke)
    shift
    exec "$PYTHON" -m ultrafast_bench.modal.agent_smoke "$@"
    ;;
  run)
    shift
    exec "$PYTHON" -m ultrafast_bench.modal.command "$@"
    ;;
  login)
    shift
    exec "$PYTHON" -m ultrafast_bench.modal.subscription_login "$@"
    ;;
  agent)
    shift
    exec "$PYTHON" -m ultrafast_bench.modal.subscription_agent "$@"
    ;;
  stage-hf)
    shift
    exec "$PYTHON" -m ultrafast_bench.modal.stage_hf "$@"
    ;;
  -h|--help)
    echo 'Cloud HF -> Modal Volume staging: bash scripts/run/harbor_modal.sh stage-hf --help'
    echo 'GPU trial and export: bash scripts/run/harbor_modal.sh trial --help'
    echo 'Subscription CPU smoke: bash scripts/run/harbor_modal.sh smoke --help'
    echo 'Command harness: bash scripts/run/harbor_modal.sh run --help'
    echo 'Prepare subscription: bash scripts/run/harbor_modal.sh login --help'
    echo 'Subscription Sandbox: bash scripts/run/harbor_modal.sh agent --help'
    ;;
esac
exec "$PYTHON" -m ultrafast_bench.modal.launch "$@"
