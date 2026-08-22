#!/usr/bin/env bash
# R4 wave-1' chain (amendment #3, user option B): dp carrier + 300/cell
# XL corpora after the l1/500 recipe missed the marker ceiling (36% vs
# 80% floor). Arms {marker, tok_flat, tok_comp, tape} x dp x 3 seeds +
# marker_l1 guard x1 (carrier-regime datapoint on the XL corpus) + Q4
# null rows. Launch TWO instances with disjoint R4_ARMS for wall-clock
# halving (RUNBOOK arm-parallel rule). Small dev suites (24 cells) keep
# dp checkpoint monitoring cheap.
set -euEo pipefail
trap 'echo "R4P_CHAIN_FAILED(${R4_TAG:-x}): line $LINENO rc=$?"' ERR

REPO="${R4_REPO:-$HOME/toy-wm}"
OUT="${R4_OUT:-$REPO/runs/r4}"
STEPS="${R4_STEPS:-60000}"
DEVICE="${R4_DEVICE:-cuda:0}"
SEEDS="${R4_SEEDS:-0 1 2}"
ARMS="${R4_ARMS:-marker tok_flat tok_comp tape}"
TAG="${R4_TAG:-a}"
WINDDOWN="$REPO/runs/WINDDOWN"
HELD="$REPO/suites/suite_f4_heldout_v1.json"
HELD_M="$REPO/suites/suite_f4_heldout_marker_v1.json"
DEV="$REPO/suites/suite_f4_dev_small_v1.json"
DEV_M="$REPO/suites/suite_f4_dev_small_marker_v1.json"
TAPELIB="$REPO/runs/r4_tapelib"
C_CH="instr:$REPO/runs/r4_corpus_channel_xl"
C_MK="instr:$REPO/runs/r4_corpus_marker_xl"

cd "$REPO"
mkdir -p "$OUT"
echo "R4P_CHAIN_START($TAG) $(date -u +%F_%T) arms=$ARMS"

train_run() {  # tag arm corpus channel dropout dev extra...
  local tag="$1" arm="$2" corpus="$3" channel="$4" drop="$5" dev="$6"
  shift 6
  local RUN="$OUT/$tag"
  local CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
  echo "=== STAGE train $tag $(date -u +%T) ==="
  if [ -f "$CKPT" ]; then
    echo "SKIP train $tag"
  else
    python3 -m toy_wm.train.train --arm "$arm" --demos "$corpus" \
      --steps "$STEPS" --batch 64 --seed "$SEED" --lr 1e-4 \
      --device "$DEVICE" --out "$RUN" --dev-suite "$dev" \
      --val-episodes 20 --warmup 500 \
      --stage-token 0 --stage-dropout 0.0 --task-token 0 \
      --channel "$channel" --channel-dropout "$drop" \
      --horizon 16 "$@"
  fi
}

eval_run() {  # tag suite outname policyprefix extra...
  local tag="$1" suite="$2" outname="$3" prefix="$4"
  shift 4
  local RUN="$OUT/$tag"
  local CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
  echo "=== STAGE eval $tag/$outname $(date -u +%T) ==="
  if [ -f "$RUN/$outname/index.json" ]; then
    echo "SKIP eval $tag/$outname"
  else
    python3 -m toy_wm.data.collect --mode suite --suite "$suite" \
      --policy "${prefix}:$CKPT" --action-noise 0.0 \
      --out "$RUN/$outname" --device "$DEVICE" "$@"
  fi
}

for SEED in $SEEDS; do
  for arm in $ARMS; do
    if [ -f "$WINDDOWN" ]; then
      echo "R4P_CHAIN_WINDDOWN($TAG) at ${arm}_s${SEED} $(date -u +%T)"
      exit 0
    fi
    case "$arm" in
      marker)
        tag="marker_dp_s${SEED}"
        train_run "$tag" dp "$C_MK" none 0.0 "$DEV_M"
        eval_run "$tag" "$HELD_M" heldout ckpt
        ;;
      tok_flat)
        tag="tok_flat_dp_s${SEED}"
        train_run "$tag" dp "$C_CH" flat 0.3 "$DEV"
        eval_run "$tag" "$HELD" heldout ckpt
        ;;
      tok_comp)
        tag="tok_comp_dp_s${SEED}"
        train_run "$tag" dp "$C_CH" comp 0.2 "$DEV"
        eval_run "$tag" "$HELD" heldout ckpt
        ;;
      tape)
        tag="tape_dp_s${SEED}"
        train_run "$tag" dp "$C_CH" tape 0.3 "$DEV" --tape-lib "$TAPELIB"
        eval_run "$tag" "$HELD" heldout ckpt --tape-lib "$TAPELIB"
        ;;
      marker_l1)
        tag="marker_l1xl_s${SEED}"
        train_run "$tag" l1 "$C_MK" none 0.0 "$DEV_M"
        eval_run "$tag" "$HELD_M" heldout ckpt
        ;;
      diag)
        eval_run "tok_flat_dp_s0" "$HELD" heldout_null ckpt-instrnull
        eval_run "tok_comp_dp_s0" "$HELD" heldout_null ckpt-instrnull
        eval_run "tape_dp_s0" "$HELD" heldout_null ckpt
        ;;
    esac
  done
done

echo "R4P_CHAIN_DONE($TAG) $(date -u +%F_%T)"
