#!/usr/bin/env bash
# R4 wave-1 chain (design §5): 13 runs — {marker, tok-flat, tok-comp,
# tape} x l1 x 3 seeds + tape-dp x 1 seed — heldout censuses (216
# trials) + Q4 null-channel diagnostic rows (seed 0 per arm). RUNBOOK
# rules: pipefail + ERR sentinel, per-item resume guards, wind-down
# checks, terminal sentinel. Runs CONCURRENTLY with the R3 wave-3
# side-chain (RUNBOOK arm-parallel rule).
set -euEo pipefail
trap 'echo "R4_CHAIN_FAILED: line $LINENO rc=$?"' ERR

REPO="${R4_REPO:-$HOME/toy-wm}"
OUT="${R4_OUT:-$REPO/runs/r4}"
STEPS="${R4_STEPS:-60000}"
DEVICE="${R4_DEVICE:-cuda:0}"
SEEDS="${R4_SEEDS:-0 1 2}"
ARMS="${R4_ARMS:-marker tok_flat tok_comp tape}"
WINDDOWN="$REPO/runs/WINDDOWN"
HELD="$REPO/suites/suite_f4_heldout_v1.json"
HELD_M="$REPO/suites/suite_f4_heldout_marker_v1.json"
DEV="$REPO/suites/suite_f4_dev_v1.json"
DEV_M="$REPO/suites/suite_f4_dev_marker_v1.json"
TAPELIB="$REPO/runs/r4_tapelib"

cd "$REPO"
mkdir -p "$OUT"
echo "R4_CHAIN_START $(date -u +%F_%T) steps=$STEPS device=$DEVICE"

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
      echo "R4_CHAIN_WINDDOWN at ${arm}_s${SEED} $(date -u +%T)"
      exit 0
    fi
    tag="${arm}_s${SEED}"
    case "$arm" in
      marker)
        train_run "$tag" l1 "instr:$REPO/runs/r4_corpus_marker" none 0.0 \
          "$DEV_M"
        eval_run "$tag" "$HELD_M" heldout ckpt
        ;;
      tok_flat)
        train_run "$tag" l1 "instr:$REPO/runs/r4_corpus_channel" flat 0.3 \
          "$DEV"
        eval_run "$tag" "$HELD" heldout ckpt
        ;;
      tok_comp)
        train_run "$tag" l1 "instr:$REPO/runs/r4_corpus_channel" comp 0.2 \
          "$DEV"
        eval_run "$tag" "$HELD" heldout ckpt
        ;;
      tape)
        train_run "$tag" l1 "instr:$REPO/runs/r4_corpus_channel" tape 0.3 \
          "$DEV" --tape-lib "$TAPELIB"
        eval_run "$tag" "$HELD" heldout ckpt --tape-lib "$TAPELIB"
        ;;
    esac
  done
done

# tape-dp head-regime guard (seed 0 only)
SEED=0
if [ ! -f "$WINDDOWN" ]; then
  train_run tape_dp_s0 dp "instr:$REPO/runs/r4_corpus_channel" tape 0.3 \
    "$DEV" --tape-lib "$TAPELIB"
  eval_run tape_dp_s0 "$HELD" heldout ckpt --tape-lib "$TAPELIB"
fi

# Q4 null-channel diagnostics (seed 0 per channel arm; design §6)
SEED=0
for arm in tok_flat tok_comp; do
  eval_run "${arm}_s0" "$HELD" heldout_null ckpt-instrnull
done
# tape null = no tape lib supplied -> zero tape
eval_run tape_s0 "$HELD" heldout_null ckpt

echo "R4_CHAIN_DONE $(date -u +%F_%T)"
