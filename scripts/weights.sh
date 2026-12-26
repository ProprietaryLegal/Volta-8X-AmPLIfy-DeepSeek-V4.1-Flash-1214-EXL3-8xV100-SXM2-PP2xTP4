#!/usr/bin/env bash
# weights.sh: only for install.sh --convert. Download the original weights that convert.sh reads, 123 GB, into CHECKPOINT_DIR: the files of
# config/weights.txt whole, and the parts of others that config/weight-ranges.txt names, each checked. Start it again after a break: it goes on.
source "$(dirname "$0")/common.sh"
need_commands curl sha256sum stat xargs flock python3.12
if model_done; then say "the converted model is complete, so the download is not needed any more: $MODEL_DIR. Next: scripts/start.sh"; exit 0; fi
parts=$(grep -v '^#' "$ROOT/config/weight-ranges.txt" | while read -r name _ _ bytes _; do [ -e "$CHECKPOINT_DIR/$name.ok" ] || echo "$bytes"; done | awk '{s += $1} END {print s + 0}')
fetch_list "$ROOT/config/weights.txt" "$CHECKPOINT_DIR" "the weights" "$parts"
say "the dense weights of 40 layers, 7.7 GB of 313"
python3.12 -I "$ROOT/convert/ranges.py" "$CHECKPOINT_DIR" || die "not every part is there yet, see above; start again"
say "the weights are complete: $CHECKPOINT_DIR. Next: scripts/convert.sh"
