#!/bin/bash
# R9 amendment #14 chain: state-only play shards, three data files, eight oracle runs side by side.
# usage: r9f_chain.sh <repo root> <python> <base data file> <out dir> <episodes per shard> <steps> <devices, comma separated> <arms, comma separated> <compile mode> <tf32 on|off>
# <arms>: which of the eight runs this box trains (all data files are built regardless); <compile mode> goes to train --compile.
# Status lines go to <out>/status: R9F_COLLECT_DONE, R9F_CACHE_DONE, then R9F_DONE; R9F_FAILED <what> on a failure.
set -u
ROOT=$1; PY=$2; BASE=$3; OUT=$4; EPS=$5; STEPS=$6; DEVS=$7; WANT=",$8,"; COMPILE=$9; TF32=${10}
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT"   # the box runs system python3; the package is not installed there
NCPU=$(nproc --all)          # read before OMP_NUM_THREADS is set: plain `nproc` obeys that variable and would say 1
export OMP_NUM_THREADS=1    # one thread per collection process; training sets its own
mkdir -p "$OUT/shards"
ST="$OUT/status"
say() { echo "$1 $(date -u +%FT%TZ)" >> "$ST"; }
fail() { echo "R9F_FAILED $1 $(date -u +%FT%TZ)" >> "$ST"; exit 1; }
ORA=research/artifacts/r9d_oracle.py

# 1. shards play_c000 .. play_c083
shard() {  # name
  [ -f "$OUT/shards/$1/index.json" ] && return 0
  rm -rf "$OUT/shards/$1"
  "$PY" "$ORA" play --episodes "$EPS" --seed-namespace "demos/r9/$1" --out "$OUT/shards/$1" > "$OUT/shards/$1.log" 2>&1
}
export -f shard; export PY ORA OUT EPS
say "STAGE collect start"
seq 0 83 | xargs -P "$NCPU" -I{} bash -c 'shard "$(printf play_c%03d {})"' || fail "collect"
for i in $(seq 0 83); do [ -f "$OUT/shards/$(printf play_c%03d "$i")/index.json" ] || fail "collect: shard $i has no index"; done
say "R9F_COLLECT_DONE"

# 2. data files: base then shards 000-003, 000-019, 000-083
dirs() {  # last shard number -> comma-separated shard dirs
  local s="" i
  for i in $(seq 0 "$1"); do s="$s${s:+,}$OUT/shards/$(printf play_c%03d "$i")"; done
  echo "$s"
}
mkdata() {  # file, last shard
  [ -f "$OUT/$1" ] && return 0
  "$PY" "$ORA" extend --base "$BASE" --demos "$(dirs "$2")" --out "$OUT/$1" > "$OUT/extend_$1.log" 2>&1
}
mkdata d4.pt 3 & P4=$!
mkdata d16.pt 19 & P16=$!
mkdata d64.pt 83 & P64=$!
wait $P4 || fail "extend d4"
wait $P16 || fail "extend d16"
wait $P64 || fail "extend d64"
say "R9F_CACHE_DONE"

# 3. eight runs: arm, arch, data file; devices round-robin in this order
IFS=',' read -r -a DEV <<< "$DEVS"
ARMS=("mlp_d64 mlp d64.pt" "mlp_d16 mlp d16.pt" "mlp_d4 mlp d4.pt" "slots_d16 slots d16.pt"
      "slots_rel_d16 slots_rel d16.pt" "slots_d1 slots BASE" "slots_rel_d1 slots_rel BASE" "mlp_d1 mlp BASE")
train() {  # arm, arch, data, device
  [ -f "$OUT/c_$1_s0/ckpt.pt" ] && return 0
  rm -rf "$OUT/c_$1_s0"
  "$PY" "$ORA" train --data "$3" --arch "$2" --seed 0 --batch 512 --lr 3e-4 --sup-every 8 --steps "$STEPS" \
    --device "$4" --compile "$COMPILE" --tf32 "$TF32" --threads 2 --log-every 2000 --out "$OUT/c_$1_s0" > "$OUT/train_$1.log" 2>&1
}
say "STAGE train start"
PIDS=(); NAMES=()
n=0
for spec in "${ARMS[@]}"; do
  read -r arm arch file <<< "$spec"
  case "$WANT" in *",$arm,"*) ;; *) continue ;; esac
  if [ "$file" = BASE ]; then data="$BASE"; else data="$OUT/$file"; fi
  train "$arm" "$arch" "$data" "${DEV[$((n % ${#DEV[@]}))]}" & PIDS+=($!); NAMES+=("$arm")
  n=$((n + 1))
done
FAILED=""
for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || FAILED="$FAILED ${NAMES[$i]}"; done
[ -z "$FAILED" ] || fail "train$FAILED"
[ "$n" -gt 0 ] || fail "no arm of <arms> is one of the eight"
say "R9F_DONE"
