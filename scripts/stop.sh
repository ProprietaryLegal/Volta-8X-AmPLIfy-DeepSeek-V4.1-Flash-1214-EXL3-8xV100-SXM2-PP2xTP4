#!/usr/bin/env bash
# stop.sh: end the server that scripts/start.sh started, and wait until its cards are free.
source "$(dirname "$0")/common.sh"
if pid=$(server); then
  kill -TERM -- "-$pid"
  for _ in $(seq 120); do pgrep -g "$pid" > /dev/null || break; sleep 1; done
  if pgrep -g "$pid" > /dev/null; then die "it has not ended after two minutes: process group $pid. To end it by force: kill -KILL -- -$pid"; fi
  say "stopped"
else say "no server of this folder is running"; fi
rm -f "$BUILD_DIR/run/server.pid"
