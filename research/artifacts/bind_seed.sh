#!/bin/bash
# Box-side BIND chain for one seed of one arm. usage: bind_seed.sh <arm> <seed> <eval-conc>
# Final line of ~/bind/seed_<seed>.chain: SEED_DONE | SEED_FAILED <stage> | SEED_FAILED slow <hours>
ARM=$1; SEED=$2; EC=$3
ROOT=/home/ubuntu/toy-wm; cd $ROOT; mkdir -p ~/bind
C=~/bind/seed_$SEED.chain; : > $C
pace_guard() {
  local LOG=$ROOT/runs/bind/$ARM/base_s$SEED/log.jsonl RUNNER=$1
  while kill -0 $RUNNER 2>/dev/null; do
    if [ -f $LOG ]; then
      W=$(python3 -I -c '
import json,sys
for l in open(sys.argv[1]):
    try: r=json.loads(l)
    except Exception: continue
    if r.get("step")==2000 and "wall_s" in r:
        print(r["wall_s"]); break' $LOG)
      if [ -n "$W" ]; then
        H=$(python3 -I -c 'import sys; print(round(274000/(2000/float(sys.argv[1]))/3600,2))' $W)
        echo "PACE step2000 wall_s=$W projected_hours=$H" >> $C
        if python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1])>float(sys.argv[2]) else 1)' $H ${PACE_MAX_H:?}; then
          kill $RUNNER 2>/dev/null
          pkill -f "toy_wm.train.train.*--out $ROOT/runs/bind/$ARM/base_s$SEED" 2>/dev/null
          echo "SEED_FAILED slow $H" >> $C
          return 1
        fi
        return 0
      fi
    fi
    sleep 20
  done
  return 0
}
run_stage() {  # $1 stage  $2 concurrency
  local P=~/bind/${1}_$SEED.json L=~/bind/${1}_$SEED.log
  echo "STAGE $1 start $(date -u +%FT%TZ)" >> $C
  python3 -I $HOME/bind/r8_bind_jobs.py $ROOT python3 $ARM $1 $SEED $P >> $C 2>&1 || { echo "SEED_FAILED $1" >> $C; exit 1; }
  OMP_NUM_THREADS=1 python3 scripts/r6_jobs.py --plan $P --concurrency $2 --log $L > ~/bind/${1}_$SEED.stdout 2>&1 &
  local RP=$!
  if [ "$1" = train_base ]; then pace_guard $RP || exit 1; fi
  wait $RP
  grep -q R6_JOBS_DONE $L && echo "STAGE $1 done $(date -u +%FT%TZ)" >> $C || { echo "SEED_FAILED $1" >> $C; exit 1; }
}
run_stage train_base 1
run_stage eval_base $EC
echo SEED_DONE >> $C
