#!/usr/bin/env bash
# Every measurement the page and RESULTS.md quote. Scenes are fixed lists:
# counts are over every feasible scene of a list, never a sample.
#   POL / LANG / WM   seeds of the shipped policy, language layer, predictor
# Read the outputs with recipe/read.py.
source "$(dirname "$0")/lib.sh"
POL=${POL:-0}; LANG_SEED=${LANG_SEED:-2}; WM=${WM:-0}
A=$D/language
policy_ckpt() { echo $P/stage2_s$1/ckpt_100000.pt; }

# 1. the policy alone, given its instruction ids: fifteen censuses per seed
for s in $SEEDS; do
  census() {  # census <name> <suite> [flags...]
    local name=$1 su=$2; shift 2
    suite $C/s$s/$name $su ckpt:$(policy_ckpt $s) --device $DEV "$@"
  }
  census heldout   f5_heldout_v1                  # fresh scenes, every pairing
  census nearmiss  f5_recovery_v1                 # near-miss starts
  census disturbed f5_heldout_v1 $SHAKE $BURST    # shoved mid-episode
  for k in onped ontile parked top under occupied wall; do
    census arr_$k f5_heldout_v1 --arrange $k      # awkward starts
  done
  census stack      f5_stack_v1
  census stack_dist f5_stack_v1 $SHAKE $BURST
  for k in parked wall onped; do
    census stack_arr_$k f5_stack_v1 --arrange $k
  done
done

# 2. the language layer alone, on those episodes' frames: the placement tasks,
# then the stacking ones
SAMPLING="--done-pos-frac 0.5 --done-near-weight 4 --done-near-band 2 --done-contact-weight 8
  --whatnow-none-permille 30 --whatnow-x2-permille 500 --whatnow-x2-own-permille 750
  --whatnow-s1-two-permille 500 --grounding-stack-permille 250 --grounding-refusal-permille 250
  --done-stack-permille 200 --whatnow-stack-permille 250 --whatnow-stack-two-permille 300
  --question-new-permille 300 --question-stacked-permille 500 --grounding-two-permille 300"
[ "$DRY" = 1 ] || mkdir -p $ROOT/eval/language
place=; stack=
for s in $SEEDS; do
  place=$place$C/s$s/heldout,$C/s$s/nearmiss,; stack=$stack$C/s$s/stack,
done
for s in $SEEDS; do
  lang_eval() {  # lang_eval <out> <corpora> <counts...>
    local out=$1 corpora=$2; shift 2
    py $out -m toy_wm.lang.evaluate --ckpt $L/s$s/ckpt.pt --corpus $corpora "$@" $SAMPLING \
      --seed 0 --device $DEV --batch 256 --load-workers 8 --max-trace 120 --out $out
  }
  lang_eval $ROOT/eval/language/s${s}_place.json $place$A/test_two \
    --n-grounding 4000 --n-done 8000 --n-question 3000 --n-whatnow 3000 \
    --n-stack-grounding 0 --n-stack-done 0 --n-stack-whatnow 0 --n-new-question 0 --n-where-stacked 0
  lang_eval $ROOT/eval/language/s${s}_stack.json $stack$A/test_stack_two \
    --n-grounding 0 --n-done 0 --n-question 0 --n-whatnow 0 \
    --n-stack-grounding 4000 --n-stack-done 4000 --n-stack-whatnow 3000 --n-new-question 3000 \
    --n-where-stacked 1000
done

# 3. the whole system: typed words -> language layer -> policy. "train" = the
# phrasings of training, "heldout_refs" = phrasings never seen in training
for s in $SEEDS; do
  for refs in train heldout_refs; do
    for su in f5_heldout f5_recovery f5x2_heldout f5_stack; do
      [ $refs = heldout_refs ] && [ $su = f5x2_heldout ] && continue
      o=$ROOT/eval/system/${refs}_l${s}_$su
      py $o/system.json -m toy_wm.lang.system --suite suites/suite_${su}_v1.json \
        --policy-ckpt $(policy_ckpt $POL) --lang-ckpt $L/s$s/ckpt.pt --refs $refs \
        --max-trace 120 --rows all --device $DEV --out $o
    done
  done
done

# 4. the page's "World model" switch: the policy as it is (k1), the world model
# choosing among 8 of its plans (wm), and the simulator choosing (sim, an upper
# reference)
for s in $SEEDS; do
  switch() {  # switch <set> <suite> <arrange> <disturb>
    local set=$1 su=$2 arr=$3 dist=$4 arm k fc o
    for arm in k1 wm sim; do
      k=8; fc=sim
      [ $arm = k1 ] && k=1
      [ $arm = wm ] && fc=wm:$W/s$WM/ckpt.pt
      o=$ROOT/eval/switch/s$s/${set}_$arm
      py $o/chooser.json -m toy_wm.wm.chooser --k $k --device $DEV --threads 1 \
        --start 0 --limit all --forecast $fc --horizon 8 --suite suites/suite_$su.json \
        --arrange $arr --disturb $dist --policy $(policy_ckpt $s) --debug 0 --out $o
    done
  }
  switch disturbed       f5_heldout_v1 none on
  switch top             f5_heldout_v1 top  off
  switch stack_disturbed f5_stack_v1   none on
done

# 5. the predictor on the shipped policy's episodes; `branch` holds the
# counterfactual action sequences the evaluator also scores
B=$ROOT/eval/branch; V=$C/s$POL
suite $D/teacher_heldout f5_heldout_v1 teacher:auto4_v2
py $B/branch.json -m toy_wm.wm.branch --per-set 500 --min-per-regime 300 --branch-len 16 \
  --sets teach:$D/teacher_heldout,pol:$V/heldout,pert:$V/disturbed \
  --seed-path suite/r9/branch --out $B
py $ROOT/eval/arranged/index.json scripts/filter_episodes.py --first 200 \
  --src $V/arr_wall,$V/arr_top,$V/arr_under,$V/arr_occupied --out $ROOT/eval/arranged
for s in 0 1; do
  o=$ROOT/eval/predictor/s$s
  py $o/eval.json -m toy_wm.wm.evaluate --ckpt $W/s$s/ckpt.pt --branch $B --device $DEV \
    --sets pol:$V/heldout,arr:$ROOT/eval/arranged,stack:$V/stack \
    --batch 256 --max-episodes-per-set 0 --out $o
done
