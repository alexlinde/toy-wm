#!/usr/bin/env bash
# R3 wave-3 side-chain (R3 amendment #4a): the boundary-state lever.
# spec_push2 + recovery demos x2 seeds; united + recovery x2 seeds (dp
# carrier, same recipe as wave 1 — paired vs same-seed wave-1 twins).
# Runs CONCURRENTLY with the R4 wave-1 chain on the same box.
set -euEo pipefail
trap 'echo "R3W3_CHAIN_FAILED: line $LINENO rc=$?"' ERR

REPO="${R3_REPO:-$HOME/toy-wm}"
OUT="${R3_OUT:-$REPO/runs/r3}"
STEPS="${R3_STEPS:-60000}"
DEVICE="${R3_DEVICE:-cuda:0}"
SEEDS="${R3W3_SEEDS:-0 1}"
WINDDOWN="$REPO/runs/WINDDOWN"
F1="$REPO/suites/suite_r1_heldout_v1.json"
F2="$REPO/suites/suite_r2_heldout_v1.json"
F3="$REPO/suites/suite_f3_heldout_v1.json"
REC="$REPO/runs/r3_corpus_recovery"
POOLED_REC="0:$REPO/runs/r3_corpus_push,1:$REPO/runs/r3_corpus_push2,1:$REC,2:$REPO/runs/r3_corpus_pick"

cd "$REPO"
mkdir -p "$OUT"
echo "R3W3_CHAIN_START $(date -u +%F_%T) steps=$STEPS device=$DEVICE"

train_run() {  # tag demos task_token dev
  local tag="$1" demos="$2" tk="$3" dev="$4"
  local RUN="$OUT/$tag"
  local CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
  echo "=== STAGE train $tag $(date -u +%T) ==="
  if [ -f "$CKPT" ]; then
    echo "SKIP train $tag"
  else
    python3 -m toy_wm.train.train --arm dp --demos "$demos" \
      --steps "$STEPS" --batch 64 --seed "$SEED" --lr 1e-4 \
      --device "$DEVICE" --out "$RUN" --dev-suite "$dev" \
      --val-episodes 20 --warmup 500 \
      --stage-token 0 --stage-dropout 0.3 --task-token "$tk" \
      --horizon 16
  fi
}

eval_run() {  # tag suite outname
  local tag="$1" suite="$2" outname="$3"
  local RUN="$OUT/$tag"
  local CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
  echo "=== STAGE eval $tag/$outname $(date -u +%T) ==="
  if [ -f "$RUN/$outname/index.json" ]; then
    echo "SKIP eval $tag/$outname"
  else
    python3 -m toy_wm.data.collect --mode suite --suite "$suite" \
      --policy "ckpt:$CKPT" --action-noise 0.0 \
      --out "$RUN/$outname" --device "$DEVICE"
  fi
}

for SEED in $SEEDS; do
  if [ -f "$WINDDOWN" ]; then
    echo "R3W3_CHAIN_WINDDOWN at seed $SEED $(date -u +%T)"
    exit 0
  fi
  tag="spec_push2_rec_s${SEED}"
  train_run "$tag" "1:$REPO/runs/r3_corpus_push2,1:$REC" 0 \
    "$REPO/suites/suite_r2_dev_v1.json"
  eval_run "$tag" "$F2" heldout_f2

  tag="united_rec_s${SEED}"
  train_run "$tag" "$POOLED_REC" 1 "$REPO/suites/suite_dev_v1.json"
  eval_run "$tag" "$F2" heldout_f2
  eval_run "$tag" "$F1" heldout_f1
  eval_run "$tag" "$F3" heldout_f3
done

echo "R3W3_CHAIN_DONE $(date -u +%F_%T)"
