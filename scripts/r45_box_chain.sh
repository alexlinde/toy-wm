#!/usr/bin/env bash
# R4.5 binding-ladder chain (design §3): dp x {ssm, ssm_feat, ssm_aux}
# x {T1, T2, T3} x 3 seeds = 27 runs. Launch THREE instances, one per
# trunk (R45_TRUNK), for wall-clock division (RUNBOOK arm-parallel
# rule). T3 reuses the R4 XL marker corpus (trunk is the ONLY delta vs
# the R4 marker arm — the ceiling retest). Standard RUNBOOK rules.
set -euEo pipefail
trap 'echo "R45_CHAIN_FAILED(${R45_TRUNK:-x}): line $LINENO rc=$?"' ERR

REPO="${R45_REPO:-$HOME/toy-wm}"
OUT="${R45_OUT:-$REPO/runs/r45}"
STEPS="${R45_STEPS:-60000}"
DEVICE="${R45_DEVICE:-cuda:0}"
SEEDS="${R45_SEEDS:-0 1 2}"
TASKS="${R45_TASKS:-t1 t2 t3}"
TRUNK="${R45_TRUNK:?set R45_TRUNK to ssm|ssm_feat|ssm_aux}"
WINDDOWN="$REPO/runs/WINDDOWN"

cd "$REPO"
mkdir -p "$OUT"
echo "R45_CHAIN_START($TRUNK) $(date -u +%F_%T) tasks=$TASKS"

run_cell() {  # tag demos dev heldout_suite
  local tag="$1" demos="$2" dev="$3" held="$4"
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
      --stage-token 0 --stage-dropout 0.0 --task-token 0 \
      --trunk "$TRUNK" --horizon 16
  fi
  echo "=== STAGE eval $tag/heldout $(date -u +%T) ==="
  if [ -f "$RUN/heldout/index.json" ]; then
    echo "SKIP eval $tag/heldout"
  else
    python3 -m toy_wm.data.collect --mode suite --suite "$held" \
      --policy "ckpt:$CKPT" --action-noise 0.0 \
      --out "$RUN/heldout" --device "$DEVICE"
  fi
}

for SEED in $SEEDS; do
  for task in $TASKS; do
    if [ -f "$WINDDOWN" ]; then
      echo "R45_CHAIN_WINDDOWN($TRUNK) at ${task}_s${SEED} $(date -u +%T)"
      exit 0
    fi
    case "$task" in
      t1)
        run_cell "t1_${TRUNK}_s${SEED}" \
          "0:$REPO/runs/r45_corpus_t1,0:$REPO/runs/r45_corpus_t1rec" \
          "$REPO/suites/suite_t1_dev_v1.json" \
          "$REPO/suites/suite_t1_heldout_v1.json"
        ;;
      t2)
        run_cell "t2_${TRUNK}_s${SEED}" \
          "0:$REPO/runs/r45_corpus_t2,0:$REPO/runs/r45_corpus_t2rec" \
          "$REPO/suites/suite_t2_dev_v1.json" \
          "$REPO/suites/suite_t2_heldout_v1.json"
        ;;
      t3)
        run_cell "t3_${TRUNK}_s${SEED}" \
          "instr:$REPO/runs/r4_corpus_marker_xl" \
          "$REPO/suites/suite_f4_dev_small_marker_v1.json" \
          "$REPO/suites/suite_f4_heldout_marker_v1.json"
        ;;
    esac
  done
done

echo "R45_CHAIN_DONE($TRUNK) $(date -u +%F_%T)"
