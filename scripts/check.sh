#!/usr/bin/env bash
# check.sh [--quick] [--convert]: does this machine have what the build needs? Prints one line a point and changes nothing. Without the engine or
# with --quick the cards are only listed; otherwise they also send each other data (a few seconds, 1 GB on each card). --convert counts the drive
# space for the original weights too.
source "$(dirname "$0")/common.sh"
quick= convert=
for word in "$@"; do case "$word" in --quick) quick=1 ;; --convert) convert=1 ;; *) die "unknown word $word; there are --quick and --convert" ;; esac; done
bad=0
ok() { echo "ok       $*"; }
no() { echo "MISSING  $*"; bad=1; }

[ "$(uname -sm)" = "Linux x86_64" ] && ok "Linux on x86_64" || no "Linux on x86_64; this is $(uname -sm)"
system=$(. /etc/os-release 2> /dev/null; echo "${PRETTY_NAME:-unknown}")
case "$system" in "Ubuntu 24.04"*) ok "$system" ;; *) echo "note     this is $system; the build was tried on Ubuntu 24.04" ;; esac

lost=(); for c in curl tar xz sha256sum git python3.12 gcc-14 g++-14 gcc-13 g++-13 patch objdump ss setsid; do command -v "$c" > /dev/null || lost+=("$c"); done
[ "${#lost[@]}" = 0 ] && ok "programs for the build" || no "programs: ${lost[*]}. On Ubuntu 24.04: sudo apt-get install -y \$(cat config/apt-packages.txt)"

if driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | sed -n 1p) && [[ $driver == [0-9]* ]]; then
  major=${driver%%.*}
  if [ "$major" -ge 550 ] && [ "$major" -le 580 ]; then ok "NVIDIA driver $driver (this build was run on 580.159.03)"
  else no "an NVIDIA driver from 550 to 580: 580 is the last series that knows the V100. Here is $driver"; fi
else no "the NVIDIA driver: nvidia-smi names no card. Install the 580 series with its proprietary kernel modules (Ubuntu: nvidia-driver-580); the open ones (nvidia-driver-580-open) do not know the V100"; fi

if cards=$("$(command -v python3.12 || command -v python3)" -I "$ROOT/scripts/cards.py" "$CARDS" 2>&1); then ok "eight V100 on two NVLink boards, in stage order: $cards"; else no "$cards"; cards=; fi

ram=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$ram" -ge 62 ] && ok "$ram GiB of memory" || no "64 GiB of memory; here are $ram"

declare -A free=() want=() whose=()
room() {  # FOLDER GB WHAT: what the folder still needs, added up for each drive; the folder may not be there yet
  local at=$1 drive have=0; while ! [ -d "$at" ]; do at=$(dirname "$at"); done
  [ "$at" != "$1" ] || have=$(holds "$1")
  drive=$(stat -Lc %d "$at"); free[$drive]=$(($(df -B1000000000 --output=avail "$at" | tail -1)))
  want[$drive]=$((${want[$drive]:-0} + ($2 > have ? $2 - have : 0))); whose[$drive]+="${whose[$drive]:+, }$3 in $1"
}
[ -e "$BUILD_DIR/kernels/source" ] || room "$BUILD_DIR" 30 "the build"
model_done || { [ -z "$convert" ] || room "$CHECKPOINT_DIR" 125 "the original weights"; room "$MODEL_DIR" "$MODEL_GB" "the model"; }
for drive in "${!want[@]}"; do
  if [ "${free[$drive]}" -ge "${want[$drive]}" ]; then ok "${free[$drive]} GB free, ${want[$drive]} still needed (${whose[$drive]})"
  else no "${want[$drive]} GB of free space for ${whose[$drive]}; there are ${free[$drive]}. Name folders on other drives in config/settings.env"; fi
done

if [ -x "$PY" ] && [ -e "$VENV/.engine" ]; then
  if said=$(bash "$ROOT/scripts/engine_env.sh" "$PY" -I "$ROOT/scripts/switches.py" "$ROOT/config/switch-rules.txt" 2>&1); then ok "the switches of config/engine.env: $(tail -1 <<< "$said")"
  else no "switches in config/engine.env that go together: $(tail -1 <<< "$said")"; fi
fi

if [ -n "$cards" ] && [ -x "$PY" ] && [ -e "$VENV/.packages" ] && [ -z "$quick" ]; then
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$cards" | wc -l)
  if [ "$busy" != 0 ]; then echo "note     the cards are in use by $busy programs; whether they reach each other was not tried"
  else
    level=$(sed -n 's/^NCCL_P2P_LEVEL=//p' "$ROOT/config/engine.env")  # NVL: between the boards nothing goes direct, so nothing is tried there
    pairs=$("$PY" -I - "$ROOT/scripts" "$cards" "$level" <<'P'
import sys; sys.path.insert(0, sys.argv[1])
import cards
c = [int(x) for x in sys.argv[2].split(",")]; how = cards.links(cards.smi("topo", "-m"))
p = [(a, b) for a in range(8) for b in range(8) if a != b and (how[c[a], c[b]].startswith("NV") if a // 4 == b // 4 else a % 4 == b % 4 and sys.argv[3] != "NVL" and how[c[a], c[b]] in ("PIX", "PXB"))]
print(",".join(f"{a}:{b}" for a, b in p))
P
)
    if said=$(env -u LD_LIBRARY_PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$cards" timeout 120 "$PY" -I "$ROOT/scripts/links.py" "$pairs" 2>&1); then ok "the cards hand each other data undamaged ($(tr ',' '\n' <<< "$pairs" | wc -l) pairs)"
    else
      status=$?; last=$(grep -E '^[0-9]+:[0-9]+$' <<< "$said" | tail -1) || die "the copy test between the cards could not begin: $([ "$status" = 124 ] && echo "no answer after two minutes" || tail -1 <<< "$said")"
      IFS=, read -ra list <<< "$cards"; a=${list[${last%:*}]} b=${list[${last#*:}]}
      how=$([ "$status" = 124 ] && echo "the copy never ended" || { grep -qx damaged <<< "$said" && echo "the data arrived damaged" || tail -1 <<< "$said"; })
      no "card $a hands data to card $b: $how"
      if [ $((${last%:*} / 4)) != $((${last#*:} / 4)) ]; then echo "         Both hang on one PCIe switch. Usual cause: access control (ACS) on its bridges or the IOMMU sends the data the long way. Switch them off in the
         BIOS or start Linux with iommu=off, or set NCCL_P2P_LEVEL=NVL in config/engine.env: slower between the boards, and correct."; fi
    fi
  fi
fi
[ "$bad" = 0 ] || die "something is missing, see above"
say "this machine has what the build needs"
