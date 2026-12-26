#!/usr/bin/env bash
# model.sh: download the model into MODEL_DIR and check every file. From this build's page the files of config/model.txt; from the page of our
# twelve-card build the experts that run in the model's own format (config/official-experts.json), of each file only their bytes.
# What convert.sh has made already is checked and kept. Start it again after a break.
source "$(dirname "$0")/common.sh"
need_commands python3.12 curl sha256sum stat xargs flock
if ! model_done; then
  fetch_list "$ROOT/config/model.txt" "$MODEL_DIR" "the model" "$(python3.12 -I "$ROOT/convert/official.py" --bytes "$ROOT/config/official-experts.json" "$MODEL_DIR")"
  official
fi
say "the model is ready: $MODEL_DIR. Next: scripts/start.sh"
