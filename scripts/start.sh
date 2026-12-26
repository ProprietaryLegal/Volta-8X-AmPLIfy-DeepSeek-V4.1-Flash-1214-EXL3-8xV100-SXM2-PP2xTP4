#!/usr/bin/env bash
# start.sh: start the server in the background and wait until it answers. Stop it with scripts/stop.sh.
source "$(dirname "$0")/common.sh"
[ $# = 0 ] || die "it takes no words; settings are in config/settings.env"
need_commands curl ss setsid nvidia-smi
run=$BUILD_DIR/run pidfile=$BUILD_DIR/run/server.pid log=$BUILD_DIR/run/server.log
[ -e "$VENV/.engine" ] && [ -e "$BUILD_DIR/kernels/source" ] || die "the engine is not built; run scripts/build.sh first"
model_done || die "the model of this version is not complete in $MODEL_DIR; run scripts/model.sh first"
[[ $PORT =~ ^[0-9]+$ ]] || die "config/settings.env: PORT must be a number, it is $PORT"
text=$(cat "$ROOT/config/serve.yaml.in")
for name in MODEL_DIR SITE SERVED_MODEL_NAME HOST PORT; do text=${text//"@$name@"/"${!name}"}; done

answers() {  # wait until process $pid answers
  local at=$HOST from=$SECONDS said=0; [ "$at" != 0.0.0.0 ] || at=127.0.0.1
  until curl -fs --noproxy '*' -o /dev/null -m 5 "http://$at:$PORT/health"; do
    if ! kill -0 "$pid" 2> /dev/null; then
      rm -f "$pidfile"
      echo "start.sh: the server ended while it was loading. What its log says last:" >&2
      { grep -E '(Error|error|refus|requires)' "$log" || true; } | tail -5 | cut -c1-300 >&2
      die "the whole log: $log"
    fi
    if [ $((SECONDS - from)) -ge $((said + 60)) ]; then said=$((SECONDS - from)); say "loading, $((said / 60)) min"; fi
    sleep 3
  done
  waited=$((SECONDS - from))
}
# What the server is made of. A running one is the right one only if all of this is still the same.
made_of=$(printf '%s\n' "$text" "CARDS=$CARDS" "CARD_LIMIT_MIB=$CARD_LIMIT_MIB" "$(model_is)"; cat "$ROOT/config/engine.env" "$VENV/.engine" "$BUILD_DIR/kernels/source")
if pid=$(server); then
  [ "$made_of" = "$(cat "$run/made-of" 2> /dev/null)" ] || die "the server (process $pid) was started with other settings, or before the last build; end it first: scripts/stop.sh"
  say "the server was started before, process $pid, log $log"; answers
  say "it answers: http://$HOST:$PORT/v1, model $SERVED_MODEL_NAME"; exit 0
fi
! ss -Hltn "sport = :$PORT" | grep -q . || die "port $PORT is in use by another program; name another PORT in config/settings.env"
cards=$("$PY" -I "$ROOT/scripts/cards.py" "$CARDS")
busy=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i "$cards") || die "nvidia-smi does not say whether the cards are free"
[ -z "$busy" ] || die "the cards are in use; end these programs first (process, memory): $(echo $busy)"
mkdir -p "$run"

printf '%s\n' "$text" > "$run/serve.yaml"; printf '%s\n' "$made_of" > "$run/made-of"

[ -f "$log" ] && mv "$log" "$log.before"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$cards
cd "$run"  # Python looks for vllm in the current folder first, and engine/src has one that is not compiled
setsid bash "$ROOT/scripts/engine_env.sh" "$PY" -m vllm.entrypoints.openai.api_server --config "$run/serve.yaml" > "$log" 2>&1 < /dev/null &
pid=$!; echo "$pid" > "$pidfile"
say "cards $cards, process $pid, log $log"
# The experts' files from the drive into memory, six at a time, ahead of the eight processes. It says one line, stops no start and ends with this script.
EXL3_BANKS=$MODEL_DIR/experts nice -n 10 bash "$ROOT/scripts/engine_env.sh" "$PY" -I "$ROOT/scripts/read_ahead.py" $$ < /dev/null &
say "loading. The first start reads about 240 GB from the drive: some minutes on a fast NVMe, 20 minutes at 200 MB/s; later ones take what is still in memory. Ctrl-C ends the server again"
trap 'trap - INT; echo; bash "$ROOT/scripts/stop.sh"; exit 130' INT
answers
say "ready after $waited s: http://$HOST:$PORT/v1, model $SERVED_MODEL_NAME. Try it: scripts/smoke.sh"
