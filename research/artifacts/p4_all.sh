#!/bin/bash
# Box-side R8 Phase 4 chain (amendments #23, #25): three policy seeds, W-i gate + median seed, System 2 x3, Phase 2 frames, Phase 3 arms.
# usage: p4_all.sh <collect-conc> <eval-conc per seed chain> <sys-conc>
# ~/p4/status final line: P4_DONE | P4_FAILED <what> | P4_STOP W-i missed
CC=$1; EC=$2; SC=$3; export PACE_MAX_H=14
ROOT=/home/ubuntu/toy-wm; cd $ROOT; mkdir -p ~/p4
ST=~/p4/status; : > $ST
git log --oneline | head -1 | cut -c1-70 >> $ST
stage() {  # $1 stage  $2 concurrency  $3 seed/M
  local P=~/p4/$1.json L=~/p4/$1.log
  echo "STAGE $1 start $(date -u +%FT%TZ)" >> $ST
  python3 -I $HOME/p4/r8_p4_jobs.py $ROOT python3 $1 $3 $P >> $ST 2>&1 || { echo "P4_FAILED gen $1" >> $ST; exit 1; }
  OMP_NUM_THREADS=1 python3 scripts/r6_jobs.py --plan $P --concurrency $2 --log $L > ~/p4/$1.stdout 2>&1
  grep -q R6_JOBS_DONE $L && echo "STAGE $1 done $(date -u +%FT%TZ)" >> $ST || { echo "P4_FAILED $1" >> $ST; exit 1; }
}
# teacher corpora are collected and looked at locally, then shipped: this stage only verifies they are all there (done files -> skip)
stage collect_teacher $CC 0
PIDS=""
for s in 0 1 2; do
  nohup bash ~/p4/p4_seed.sh $s $CC $EC < /dev/null > ~/p4/seed_$s.out 2>&1 &
  PIDS="$PIDS $!"
done
# System 2 training needs only the takeover corpora, so it starts when all six exist (as the #22 run did), beside the fine-tunes
(
  while :; do
    n=0; for s in 0 1 2; do for k in tko rtk; do [ -f $ROOT/runs/r8p4/${k}_s$s/index.json ] && n=$((n+1)); done; done
    [ $n -eq 6 ] && break
    alive=0; for p in $PIDS; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && exit 1
    sleep 30
  done
  stage lang_train 3 0
) &
LP=$!
wait $PIDS
BAD=""
for s in 0 1 2; do tail -1 ~/p4/seed_$s.chain | grep -q '^SEED_DONE$' || BAD="$BAD s$s"; done
[ -z "$BAD" ] || { echo "P4_FAILED policy$BAD" >> $ST; kill $LP 2>/dev/null; exit 1; }
echo "POLICY done $(date -u +%FT%TZ)" >> $ST
# W-i gate (#8: missed -> diagnose before any System 2 training) and the median seed (ties -> lower seed)
python3 -I ~/p4/p4_pick.py $ROOT/runs/r8p4/wide ~/p4/pick.json >> $ST 2>&1
RC=$?
[ $RC -eq 0 ] || { [ $RC -eq 3 ] && echo "P4_STOP W-i missed" >> $ST || echo "P4_FAILED pick" >> $ST; exit 1; }
M=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["median_seed"])' ~/p4/pick.json)
wait $LP || { echo "P4_FAILED lang_train" >> $ST; exit 1; }
for s in 0 1 2; do [ -f $ROOT/runs/r8p4/lang_s$s/TRAIN_DONE ] || { echo "P4_FAILED lang_train s$s" >> $ST; exit 1; }; done
stage lang_eval 3 0
stage sys $SC $M
echo P4_DONE >> $ST
