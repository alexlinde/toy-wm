#!/usr/bin/env bash
# R1 training chain (design §9). RUNBOOK rules: pipefail + ERR sentinel,
# dated stage markers, PER-ITEM resume guards (delete the artifact to
# re-run), wind-down marker checked between items, unique terminal
# sentinel. Fixture-run locally with the R1_* overrides before launch.
set -euEo pipefail
trap 'echo "R1_CHAIN_FAILED: line $LINENO rc=$?"' ERR

REPO="${R1_REPO:-$HOME/toy-wm}"
CORPUS="${R1_CORPUS:-$REPO/runs/r1_corpus_v1}"
OUT="${R1_OUT:-$REPO/runs/r1}"
STEPS="${R1_STEPS:-60000}"
DEVICE="${R1_DEVICE:-cuda:0}"
DEV_SUITE="${R1_DEV_SUITE:-$REPO/suites/suite_dev_v1.json}"
HELDOUT_SUITE="$REPO/suites/suite_r1_heldout_v1.json"
WINDDOWN="$REPO/runs/WINDDOWN"

cd "$REPO"
mkdir -p "$OUT"
echo "R1_CHAIN_START $(date -u +%F_%T) steps=$STEPS device=$DEVICE"

ARMS="${R1_ARMS:-l1 act dp}"
SEEDS="${R1_SEEDS:-0 1 2}"
for arm in $ARMS; do
  for seed in $SEEDS; do
    RUN="$OUT/${arm}_s${seed}"
    if [ -f "$WINDDOWN" ]; then
      echo "R1_CHAIN_WINDDOWN at ${arm}_s${seed} $(date -u +%T)"
      exit 0
    fi
    CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
    echo "=== STAGE train ${arm}_s${seed} $(date -u +%T) ==="
    if [ -f "$CKPT" ]; then
      echo "SKIP train ${arm}_s${seed} (ckpt exists)"
    else
      python3 -m toy_wm.train.train --arm "$arm" --demos "$CORPUS" \
        --steps "$STEPS" --batch 64 --seed "$seed" --lr 1e-4 \
        --device "$DEVICE" --out "$RUN" --dev-suite "$DEV_SUITE" \
        --val-episodes 20 --warmup 500
    fi
    echo "=== STAGE heldout ${arm}_s${seed} $(date -u +%T) ==="
    if [ -f "$RUN/heldout/index.json" ]; then
      echo "SKIP heldout ${arm}_s${seed} (index exists)"
    else
      python3 -m toy_wm.data.collect --mode suite \
        --suite "$HELDOUT_SUITE" \
        --policy "ckpt:$CKPT" --action-noise 0.0 \
        --out "$RUN/heldout" --device "$DEVICE"
    fi
  done
done
echo "R1_CHAIN_DONE $(date -u +%F_%T)"
