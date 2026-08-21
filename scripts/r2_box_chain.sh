#!/usr/bin/env bash
# R2 wave-1 chain (design §4): {l1,dp} x {primary,secondary} x 3 seeds.
# RUNBOOK rules: pipefail + ERR sentinel, per-item resume guards,
# wind-down marker between items, terminal sentinel. Fixture-run with
# the R2_* overrides before launch.
set -euEo pipefail
trap 'echo "R2_CHAIN_FAILED: line $LINENO rc=$?"' ERR

REPO="${R2_REPO:-$HOME/toy-wm}"
OUT="${R2_OUT:-$REPO/runs/r2}"
STEPS="${R2_STEPS:-60000}"
DEVICE="${R2_DEVICE:-cuda:0}"
DEV_SUITE="${R2_DEV_SUITE:-$REPO/suites/suite_r2_dev_v1.json}"
HELDOUT_SUITE="$REPO/suites/suite_r2_heldout_v1.json"
WINDDOWN="$REPO/runs/WINDDOWN"
ITEMS="${R2_ITEMS:-l1:primary l1:secondary dp:primary dp:secondary}"
SEEDS="${R2_SEEDS:-0 1 2}"

cd "$REPO"
mkdir -p "$OUT"
echo "R2_CHAIN_START $(date -u +%F_%T) steps=$STEPS device=$DEVICE"

for item in $ITEMS; do
  IFS=':' read -r arm corpus hz <<< "$item"
  hz="${hz:-16}"
  # stage-token items are written arm+st:corpus; chunk lever arm:corpus:32
  st=0
  if [[ "$arm" == *"+st" ]]; then st=1; arm="${arm%+st}"; fi
  for seed in $SEEDS; do
    if [ "$st" = 1 ]; then suffix="_st"; else suffix=""; fi
    if [ "$hz" != 16 ]; then suffix="${suffix}_h${hz}"; fi
    tag="${arm}${suffix}_${corpus}_s${seed}"
    RUN="$OUT/$tag"
    if [ -f "$WINDDOWN" ]; then
      echo "R2_CHAIN_WINDDOWN at $tag $(date -u +%T)"
      exit 0
    fi
    CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
    echo "=== STAGE train $tag $(date -u +%T) ==="
    if [ -f "$CKPT" ]; then
      echo "SKIP train $tag (ckpt exists)"
    else
      python3 -m toy_wm.train.train --arm "$arm" \
        --demos "$REPO/runs/r2_corpus_${corpus}" \
        --steps "$STEPS" --batch 64 --seed "$seed" --lr 1e-4 \
        --device "$DEVICE" --out "$RUN" --dev-suite "$DEV_SUITE" \
        --val-episodes 20 --warmup 500 \
        --stage-token "$st" --stage-dropout 0.3 --horizon "$hz"
    fi
    echo "=== STAGE heldout $tag $(date -u +%T) ==="
    if [ -f "$RUN/heldout/index.json" ]; then
      echo "SKIP heldout $tag (index exists)"
    else
      python3 -m toy_wm.data.collect --mode suite \
        --suite "$HELDOUT_SUITE" \
        --policy "ckpt:$CKPT" --action-noise 0.0 \
        --out "$RUN/heldout" --device "$DEVICE"
    fi
    if [ "$st" = 1 ]; then
      echo "=== STAGE heldout-oracle $tag $(date -u +%T) ==="
      if [ -f "$RUN/heldout_oracle/index.json" ]; then
        echo "SKIP heldout-oracle $tag (index exists)"
      else
        python3 -m toy_wm.data.collect --mode suite \
          --suite "$HELDOUT_SUITE" \
          --policy "ckpt-oracle:$CKPT" --action-noise 0.0 \
          --out "$RUN/heldout_oracle" --device "$DEVICE"
      fi
    fi
  done
done
echo "R2_CHAIN_DONE $(date -u +%F_%T)"
