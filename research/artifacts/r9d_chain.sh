#!/bin/bash
# R9 state-oracle probe chain (design amendment #11), local CPU, no box.
# usage: r9d_chain.sh <repo root> <python> <out dir>
# Status lines go to <out>/status; the last is R9D_DONE or R9D_FAILED <what>.
set -u
ROOT=$1; PY=$2; OUT=$3
cd "$ROOT" || exit 1
mkdir -p "$OUT"
ST="$OUT/status"
DEMOS=runs/r8p4/corpus_f5@1500,runs/r9/cov,runs/r8p4/corpus_f5rec,runs/r8p4/tko_s0,runs/r8p4/rtk_s0,runs/r9/play_a,runs/r9/play_b
SETS=teach:runs/r9/e_teach,pol:runs/r8p4/wide/take_s0/heldout_f5,pert:runs/r8p4/wide/take_s0/pert_f5_both
ORC=research/artifacts/r9d_oracle.py
say() { echo "$1 $(date -u +%FT%TZ)" >> "$ST"; }
fail() { echo "R9D_FAILED $1" >> "$ST"; exit 1; }
train() {  # run, seed, steps
  [ -f "$OUT/$1/ckpt.pt" ] && return 0
  rm -rf "$OUT/$1"
  "$PY" $ORC train --demos $DEMOS --steps "$3" --seed "$2" --threads 2 --log-every 2000 \
    --expect-anchors 429729 --out "$OUT/$1" > "$OUT/train_$1.log" 2>&1
}
evals() {  # run
  for e in "eval $SETS 0" "eval_play play:runs/r9/e_play 0" "eval_playtrain playtrain:runs/r9/play_a 300"; do
    set -- $1 $e
    [ -f "$OUT/$1/$2/eval.json" ] && continue
    "$PY" $ORC eval --ckpt "$OUT/$1/ckpt.pt" --sets "$3" --branch runs/r9/e_branch \
      --max-episodes-per-set "$4" --threads 4 --out "$OUT/$1/$2" > "$OUT/$2_$1.log" 2>&1 || return 1
  done
}
say "STAGE primary train start"
train c_oracle_s0 0 120000 & P0=$!
train c_oracle_s1 1 120000 & P1=$!
wait $P0 || fail "train c_oracle_s0"
wait $P1 || fail "train c_oracle_s1"
say "STAGE primary train done"
evals c_oracle_s0 || fail "eval c_oracle_s0"
evals c_oracle_s1 || fail "eval c_oracle_s1"
say "R9D_PRIMARY_DONE"
train c_oracle_long_s0 0 360000 || fail "train c_oracle_long_s0"
evals c_oracle_long_s0 || fail "eval c_oracle_long_s0"
say "STAGE long done"
echo "R9D_DONE" >> "$ST"
