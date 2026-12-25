#!/usr/bin/env bash
# weights.sh: download the weights, 318 GB, into CHECKPOINT_DIR: the files of config/weights.txt whole, and the parts of others that
# config/weight-ranges.txt names. Each is checked against its sha256. Start it again after a break: it goes on where it was.
source "$(dirname "$0")/common.sh"
need_commands curl sha256sum stat xargs python3.12
if [ -f "$MODEL_DIR/complete" ]; then say "the converted model is complete, so the download is not needed any more: $MODEL_DIR. Next: scripts/start.sh"; exit 0; fi
mkdir -p "$CHECKPOINT_DIR"
exec 9> "$CHECKPOINT_DIR/.lock"; flock -n 9 || die "another weights.sh is at work in $CHECKPOINT_DIR"
list=$(grep -v '^#' "$ROOT/config/weights.txt")
left=$({ while read -r _ _ _ name bytes _; do f=$CHECKPOINT_DIR/$name; [ -f "$f" ] || echo $((bytes - $(stat -Lc %s "$f.part" 2> /dev/null || echo 0))); done <<< "$list"
  grep -v '^#' "$ROOT/config/weight-ranges.txt" | while read -r name _ _ bytes _; do [ -e "$CHECKPOINT_DIR/$name.ok" ] || echo "$bytes"; done; } | awk '{s += $1} END {print int(s / 1e9) + 1}')
need_space "$CHECKPOINT_DIR" "$left" "the rest of the weights"

fetch() {  # repository, revision, path there, name here, bytes, sha256
  local file=$DIR/$4
  [ -e "$file.ok" ] && [ "$(stat -Lc %s "$file" 2> /dev/null)" = "$5" ] && return
  if ! [ -f "$file" ]; then
    echo "download $4, $(($5 / 1000000)) MB"
    if ! [ -f "$file.part" ] || [ "$(stat -c %s "$file.part")" -lt "$5" ]; then
      curl -fsSL --connect-timeout 60 --speed-limit 1000 --speed-time 120 -C - -o "$file.part" "https://huggingface.co/$1/resolve/$2/$3" || { echo "weights.sh: $4: the download stopped; start again to go on" >&2; return 1; }
    fi
    mv "$file.part" "$file"
  fi
  [ "$(sha256sum < "$file" | cut -d' ' -f1)" = "$6" ] || { mv "$file" "$file.bad"; echo "weights.sh: $4 is not the published file; it is now $file.bad. Delete it and start again" >&2; return 1; }
  touch "$file.ok"; echo "checked  $4"
}
export -f fetch; export DIR=$CHECKPOINT_DIR
xargs -P 4 -L 1 bash -c 'fetch "$@" || exit 1' fetch <<< "$list" || die "not every file is there yet, see above"
say "the dense weights of 40 layers, 7.7 GB of 313"
python3.12 -I "$ROOT/convert/ranges.py" "$DIR" || die "not every part is there yet, see above; start again"
say "the weights are complete: $CHECKPOINT_DIR. Next: scripts/convert.sh"
