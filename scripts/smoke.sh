#!/usr/bin/env bash
# smoke.sh: six questions with known answers to the running server. Exit 0: all right.
source "$(dirname "$0")/common.sh"
at=$HOST; [ "$at" != 0.0.0.0 ] || at=127.0.0.1
exec python3.12 -I "$ROOT/scripts/smoke.py" "http://$at:$PORT"
