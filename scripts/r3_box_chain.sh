#!/usr/bin/env bash
# R3 wave-1 chain (design §5): 18 runs + per-family heldout evals +
# oracle rows (iHL) + token-confusion diagnostics. RUNBOOK rules:
# pipefail + ERR sentinel, per-item resume guards, wind-down between
# items, terminal sentinel. Fixture with R3_* overrides before launch.
set -euEo pipefail
trap 'echo "R3_CHAIN_FAILED: line $LINENO rc=$?"' ERR

REPO="${R3_REPO:-$HOME/toy-wm}"
OUT="${R3_OUT:-$REPO/runs/r3}"
STEPS="${R3_STEPS:-60000}"
DEVICE="${R3_DEVICE:-cuda:0}"
SEEDS="${R3_SEEDS:-0 1 2}"
TRAIN_ARM="${R3_TRAIN_ARM:-dp}"
ARMS="${R3_ARMS:-united spec_push spec_push2 spec_pick united_nt united_ihl}"
WINDDOWN="$REPO/runs/WINDDOWN"
POOLED="0:$REPO/runs/r3_corpus_push,1:$REPO/runs/r3_corpus_push2,2:$REPO/runs/r3_corpus_pick"
F1="$REPO/suites/suite_r1_heldout_v1.json"
F2="$REPO/suites/suite_r2_heldout_v1.json"
F3="$REPO/suites/suite_f3_heldout_v1.json"

cd "$REPO"
mkdir -p "$OUT"
echo "R3_CHAIN_START $(date -u +%F_%T) steps=$STEPS device=$DEVICE"

train_run() {  # tag demos task_token stage_token dev_suite
  local tag="$1" demos="$2" tk="$3" st="$4" dev="$5"
  local RUN="$OUT/$tag"
  local CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
  echo "=== STAGE train $tag $(date -u +%T) ==="
  if [ -f "$CKPT" ]; then
    echo "SKIP train $tag"
  else
    python3 -m toy_wm.train.train --arm "$TRAIN_ARM" --demos "$demos" \
      --steps "$STEPS" --batch 64 --seed "$SEED" --lr 1e-4 \
      --device "$DEVICE" --out "$RUN" --dev-suite "$dev" \
      --val-episodes 20 --warmup 500 \
      --stage-token "$st" --stage-dropout 0.3 --task-token "$tk" \
      --horizon 16
  fi
}

eval_run() {  # tag suite outname policyprefix
  local tag="$1" suite="$2" outname="$3" prefix="$4"
  local RUN="$OUT/$tag"
  local CKPT="$RUN/ckpt_$(printf '%06d' "$STEPS").pt"
  echo "=== STAGE eval $tag/$outname $(date -u +%T) ==="
  if [ -f "$RUN/$outname/index.json" ]; then
    echo "SKIP eval $tag/$outname"
  else
    python3 -m toy_wm.data.collect --mode suite --suite "$suite" \
      --policy "${prefix}:$CKPT" --action-noise 0.0 \
      --out "$RUN/$outname" --device "$DEVICE"
  fi
}

for SEED in $SEEDS; do
  for arm in $ARMS; do
    if [ -f "$WINDDOWN" ]; then
      echo "R3_CHAIN_WINDDOWN at ${arm}_s${SEED} $(date -u +%T)"
      exit 0
    fi
    case "$arm" in
      united)
        tag="united_s${SEED}"
        train_run "$tag" "$POOLED" 1 0 "$REPO/suites/suite_dev_v1.json"
        eval_run "$tag" "$F1" heldout_f1 ckpt
        eval_run "$tag" "$F2" heldout_f2 ckpt
        eval_run "$tag" "$F3" heldout_f3 ckpt
        ;;
      spec_push)
        tag="spec_push_s${SEED}"
        train_run "$tag" "0:$REPO/runs/r3_corpus_push" 0 0 \
          "$REPO/suites/suite_dev_v1.json"
        eval_run "$tag" "$F1" heldout_f1 ckpt
        ;;
      spec_push2)
        tag="spec_push2_s${SEED}"
        train_run "$tag" "1:$REPO/runs/r3_corpus_push2" 0 0 \
          "$REPO/suites/suite_r2_dev_v1.json"
        eval_run "$tag" "$F2" heldout_f2 ckpt
        ;;
      spec_pick)
        tag="spec_pick_s${SEED}"
        train_run "$tag" "2:$REPO/runs/r3_corpus_pick" 0 0 \
          "$REPO/suites/suite_f3_dev_v1.json"
        eval_run "$tag" "$F3" heldout_f3 ckpt
        ;;
      united_nt)
        tag="united_nt_s${SEED}"
        train_run "$tag" "$POOLED" 0 0 "$REPO/suites/suite_dev_v1.json"
        eval_run "$tag" "$F1" heldout_f1 ckpt
        eval_run "$tag" "$F2" heldout_f2 ckpt
        eval_run "$tag" "$F3" heldout_f3 ckpt
        ;;
      united_ihl)
        tag="united_ihl_s${SEED}"
        train_run "$tag" "$POOLED" 1 1 "$REPO/suites/suite_dev_v1.json"
        eval_run "$tag" "$F1" heldout_f1 ckpt
        eval_run "$tag" "$F2" heldout_f2 ckpt
        eval_run "$tag" "$F3" heldout_f3 ckpt
        eval_run "$tag" "$F1" heldout_f1_oracle ckpt-oracle
        eval_run "$tag" "$F2" heldout_f2_oracle ckpt-oracle
        eval_run "$tag" "$F3" heldout_f3_oracle ckpt-oracle
        ;;
    esac
  done
done

# token-confusion diagnostics on united_s0 (design §6 Q3)
SEED=0
for spec in "$F1:f1:tok1" "$F1:f1:toknull" "$F2:f2:tok2" "$F2:f2:toknull" \
            "$F3:f3:tok0" "$F3:f3:toknull"; do
  suite="${spec%%:*}"; rest="${spec#*:}"; fam="${rest%%:*}"; tok="${rest#*:}"
  eval_run "united_s0" "$suite" "confusion_${fam}_${tok}" "ckpt-${tok}"
done

echo "R3_CHAIN_DONE $(date -u +%F_%T)"
