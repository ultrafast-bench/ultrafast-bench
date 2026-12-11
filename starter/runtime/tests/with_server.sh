#!/bin/bash
# Run a client script against a persistent engine started for it:
#   bash tests/with_server.sh RUN_DIR "<server args>" <script> [args...]
# The server is started in the background, the script runs once DIR/READY exists (it may call tests/client.py
# RUN_DIR ...), then the server is shut down.  The exit code is the script's.
cd "$(dirname "$0")/.."
RUN_DIR=$1; SARGS=$2; shift 2
. ./env.sh
PY=$NMB_PY
rm -rf $RUN_DIR; mkdir -p $RUN_DIR  # fresh run dir: stale READY / STOPPED / inbox from an earlier run must not leak in
LAUNCH=(-m engine.server)
if [ -n "${NMB_SERVER_LAUNCHER:-}" ] && [[ "$SARGS" != *--dry-run* ]]; then
  LAUNCH=("$NMB_SERVER_LAUNCHER")
fi
$PY "${LAUNCH[@]}" --run-dir "$RUN_DIR" $SARGS > "$RUN_DIR/server.log" 2>&1 &
SPID=$!
while [ ! -f $RUN_DIR/READY ]; do
  if ! kill -0 $SPID 2>/dev/null; then echo "server died"; tail -30 $RUN_DIR/server.log; exit 2; fi
  sleep 2
done
echo "SERVER_READY $(cat $RUN_DIR/READY)"
"$@"; RC=$?
$PY tests/client.py $RUN_DIR --shutdown
wait $SPID
echo "SERVER_STOPPED rc=$RC"
exit $RC
