#!/bin/bash
# R9 state-oracle probe chain (design amendments #11, #12): the three training
# runs side by side on one GPU. Evaluation is done on the VM after the pull.
# usage: r9d_chain.sh <repo root> <python> <data file> <device> <out dir>
# Status lines go to <out>/status: R9D_PRIMARY_DONE when the two 120,000-step
# runs have checkpoints, then R9D_DONE; R9D_FAILED <what> on a failure.
set -u
ROOT=$1; PY=$2; DATA=$3; DEV=$4; OUT=$5
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT"   # the box runs system python3; the package is not installed there
mkdir -p "$OUT"
ST="$OUT/status"
say() { echo "$1 $(date -u +%FT%TZ)" >> "$ST"; }
fail() { echo "R9D_FAILED $1" >> "$ST"; exit 1; }
train() {  # run, seed, steps
  [ -f "$OUT/$1/ckpt.pt" ] && return 0
  rm -rf "$OUT/$1"
  "$PY" research/artifacts/r9d_oracle.py train --data "$DATA" --steps "$3" --seed "$2" --batch 64 --lr 1e-4 --sup-every 8 --device "$DEV" \
    --threads 2 --log-every 2000 --out "$OUT/$1" > "$OUT/train_$1.log" 2>&1
}
say "STAGE train start"
train c_oracle_s0 0 120000 & P0=$!
train c_oracle_s1 1 120000 & P1=$!
train c_oracle_long_s0 0 360000 & P2=$!
wait $P0 || fail "train c_oracle_s0"
wait $P1 || fail "train c_oracle_s1"
say "R9D_PRIMARY_DONE"
wait $P2 || fail "train c_oracle_long_s0"
say "STAGE long done"
echo "R9D_DONE" >> "$ST"
