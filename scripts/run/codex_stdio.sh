#!/usr/bin/env bash
# Node's env-proxy bootstrap can leave native Codex's output pipes nonblocking.
# Preserve the original npm launcher and environment; restore blocking first.
set -eu
launcher=$(readlink -f "$(command -v codex)")
case "$launcher" in
  *.js)
    exec node -e 'process.stdout._handle?.setBlocking(true); process.stderr._handle?.setBlocking(true); import(require("node:url").pathToFileURL(process.argv[1]).href);' "$launcher" "$@"
    ;;
  *) exec "$launcher" "$@" ;;
esac
