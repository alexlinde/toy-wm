#!/usr/bin/env bash
# R3 wave-2 chain (design §5): l1-united-token x3 (head-regime read at
# multi-task) + united-token on NOISE corpora x3 (the funded DART
# lever). Same RUNBOOK rules as wave 1: pipefail + ERR sentinel,
# per-item resume guards, wind-down check, terminal sentinel.
set -euEo pipefail
trap 'echo "R3_WAVE2_FAILED: line $LINENO rc=$?"' ERR

REPO="${R3_REPO:-$HOME/toy-wm}"
OUT="${R3_OUT:-$REPO/runs/r3}"
STEPS="${R3_STEPS:-60000}"
DEVICE="${R3_DEVICE:-cuda:0}"
SEEDS="${R3_SEEDS:-0 1 2}"
ARMS="${R3_W2_ARMS:-l1_united united_noise}"
WINDDOWN="$REPO/runs/WINDDOWN"
POOLED="0:$REPO/runs/r3_corpus_push,1:$REPO/runs/r3_corpus_push2,2:$REPO/runs/r3_corpus_pick"
POOLED_NOISE="0:$REPO/runs/r3_corpus_push_noise,1:$REPO/runs/r3_corpus_push2_noise,2:$REPO/runs/r3_corpus_pick_noise"
F1="$REPO/suites/suite_r1_heldout_v1.json"
F2="$REPO/suites/suite_r2_heldout_v1.json"
F3="$REPO/suites/suite_f3_heldout_v1.json"

cd "$REPO"
mkdir -p "$OUT"
echo "R3_WAVE2_START $(date -u +%F_%T) steps=$STEPS device=$DEVICE"

train_run() {  # tag arm demos
  local tag="$1" arm="$2" demos="$3"
  local RUN="$OUT/$tag"
  local CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
  echo "=== STAGE train $tag $(date -u +%T) ==="
  if [ -f "$CKPT" ]; then
    echo "SKIP train $tag"
  else
    python3 -m toy_wm.train.train --arm "$arm" --demos "$demos" \
      --steps "$STEPS" --batch 64 --seed "$SEED" --lr 1e-4 \
      --device "$DEVICE" --out "$RUN" \
      --dev-suite "$REPO/suites/suite_dev_v1.json" \
      --val-episodes 20 --warmup 500 \
      --stage-token 0 --stage-dropout 0.3 --task-token 1 \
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
  for arm in $ARMS; do
    if [ -f "$WINDDOWN" ]; then
      echo "R3_WAVE2_WINDDOWN at ${arm}_s${SEED} $(date -u +%T)"
      exit 0
    fi
    case "$arm" in
      l1_united)
        tag="l1_united_s${SEED}"
        train_run "$tag" l1 "$POOLED"
        ;;
      united_noise)
        tag="united_noise_s${SEED}"
        train_run "$tag" dp "$POOLED_NOISE"
        ;;
    esac
    eval_run "$tag" "$F1" heldout_f1
    eval_run "$tag" "$F2" heldout_f2
    eval_run "$tag" "$F3" heldout_f3
  done
done

echo "R3_WAVE2_DONE $(date -u +%F_%T)"
