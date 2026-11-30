#!/usr/bin/env bash
# The language layer (the shipped one is seed 2), from scratch. The sampling
# flags are explained in language_samples.md.
source "$(dirname "$0")/lib.sh"
A=$D/language
train=$D/place,$D/near_miss,$A/two,$A/never,$A/never_near,$A/never_two
for k in 0 1 2; do train=$train,$D/takeover_s$k,$D/takeover_near_s$k; done
train=$train,$D/stack,$D/stack_parked,$D/stack_wall,$D/stack_onped,$A/stack_two
dev=$A/dev,$A/dev_two,$A/dev_stack,$A/dev_stack_two

for s in $SEEDS; do
  # ckpt.pt is rewritten at every validation, so a marker says it finished
  py $L/s$s/TRAIN_DONE -m toy_wm.lang.train --corpus $train --eval-corpus $dev \
    --steps 40000 --batch 64 --lr 5e-4 --seed $s --device $DEV --out $L/s$s \
    --mix grounding:0.35,done:0.3,question:0.15,whatnow:0.2 \
    --done-pos-frac 0.5 --done-near-weight 4 --done-near-band 2 --done-contact-weight 8 \
    --whatnow-none-permille 30 --whatnow-x2-permille 500 --whatnow-x2-own-permille 750 \
    --whatnow-s1-two-permille 500 \
    --grounding-stack-permille 250 --grounding-refusal-permille 250 \
    --done-stack-permille 200 --whatnow-stack-permille 250 \
    --whatnow-stack-two-permille 300 --question-new-permille 300 \
    --question-stacked-permille 250 --grounding-two-permille 500 \
    --eval-every 2000 --eval-samples 1024 --perception-warmup-steps 0 \
    --num-workers 8 --load-workers 8 --amp bf16
  [ "$DRY" = 1 ] || touch $L/s$s/TRAIN_DONE
done
