#!/usr/bin/env bash
# The world model (the shipped one is seed 0): data the policy never imitates,
# then training. 120,000 steps, about 70 minutes on one 40 GB A100.
#   STAGE1  as in 3_policy_stage2.sh
source "$(dirname "$0")/lib.sh"
STAGE1=${STAGE1:-$P/stage1_s%s/ckpt_274000.pt}
X=$D/predictor
PLAY_SHAKE="--shake-count 2 --shake-speed 16 --shake-window 150"

# random play, alone and after a teacher started the job; teachers with large
# gripper bursts; carries and play from arranged starts
demos $X/bursts commanded 1500 demos/r9/cov    trained teacher:auto4_v2 \
  --perturb-bursts 4 --perturb-len 6 --perturb-motion 1.0 --perturb-grip-prob 0.5 --perturb-window 60
demos $X/play   commanded 1000 demos/r9/play_a trained play:v1 $PLAY_SHAKE
demos $X/play_after_teacher commanded 600 demos/r9/play_b trained play:v1 \
  --takeover-driver teacher:auto4_v2 --takeover-lo 5 --takeover-hi 45
for k in wall top under occupied; do
  n=200; [ $k = wall ] && n=300
  demos $X/carry_$k commanded $n  r9arr/${k}_calm        trained teacher:carry4_v2 --arrange $k
done
for k in wall top under occupied; do
  demos $X/play_$k  commanded 150 demos/r9/play_arr_$k   trained play:v1 $PLAY_SHAKE --arrange $k
done
# stacking by a policy: a shorter stage 2 (40,000 steps, no unstacking)
train_policy $P/stage2_short_s0 40000 5e-5 0 \
  "$(instr near_miss takeover_s0 takeover_near_s0 ped_start stack stack_parked stack_wall stack_onped)" \
  --init-ckpt "$(printf "$STAGE1" 0)"
short=ckpt:$P/stage2_short_s0/ckpt_040000.pt
demos $X/policy_stack       commanded 200 r9t/wm/stack_pol       stack $short --device $DEV
demos $X/policy_stack_shake commanded 200 r9t/wm/stack_pol_shake stack $short --device $DEV $PLAY_SHAKE

# DIR@N = its first N episodes
corpus=$D/place@1000,$X/bursts@750,$D/near_miss,$D/takeover_s0,$D/takeover_near_s0
corpus=$corpus,$X/play,$X/play_after_teacher
for k in wall top under occupied; do corpus=$corpus,$X/carry_$k; done
for k in wall top under occupied; do corpus=$corpus,$X/play_$k; done
corpus=$corpus,$D/stack@800,$D/stack_parked,$D/stack_wall,$D/stack_onped
corpus=$corpus,$X/policy_stack,$X/policy_stack_shake
for s in 0 1; do
  py $W/s$s/train_done.json -m toy_wm.wm.train --demos $corpus --steps 120000 \
    --batch 64 --seed $s --lr 1e-4 --warmup 500 --device $DEV \
    --compile reduce-overhead --tf32 on --out $W/s$s --log-every 2000
done
