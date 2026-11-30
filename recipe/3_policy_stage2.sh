#!/usr/bin/env bash
# Policy, stage 2 (the shipped one is seed 0): a fine-tune of stage 1 on its
# data plus take-overs, pedestal starts, stacking and unstacking.
#   STAGE1  stage-1 checkpoint, %s = seed. The shipped policy started from
#           runs/_essentials/runs/r9t/init/base_s%s_grown.pt (README, "World
#           versions").
source "$(dirname "$0")/lib.sh"
STAGE1=${STAGE1:-$P/stage1_s%s/ckpt_274000.pt}

for s in $SEEDS; do
  train_policy $P/stage2_s$s 100000 5e-5 $s \
    "$(instr near_miss takeover_s$s takeover_near_s$s ped_start \
       stack stack_parked stack_wall stack_onped unstack)" \
    --init-ckpt "$(printf "$STAGE1" $s)"
done
