#!/usr/bin/env bash
# Policy, stage 1: from scratch on teacher demonstrations, then take-over
# episodes (the stage-1 policy drives, disturbed; the teacher finishes).
source "$(dirname "$0")/lib.sh"

for s in $SEEDS; do
  train_policy $P/stage1_s$s 274000 1e-4 $s "$(instr near_miss)"
  base=ckpt:$P/stage1_s$s/ckpt_274000.pt
  demos $D/takeover_s$s      commanded     600 r8pert/tko trained teacher:auto4_v2 \
    --device $DEV --takeover-driver $base --takeover-lo 20 --takeover-hi 100 $SHAKE $BURST
  demos $D/takeover_near_s$s commanded_rec 600 r8pert/rtk trained teacher:auto4_v2 \
    --device $DEV --takeover-driver $base --takeover-lo 10 --takeover-hi 60
done
