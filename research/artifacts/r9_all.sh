#!/bin/bash
# Box-side R9 step 1 chain: train the world-model runs of this box, then evaluate them.
# usage: r9_all.sh <repo root> <python exe> <arms> <layout> <concurrency> <steps> <log_every> <devices> <pace_max_h> <state dir>
#   arms / layout / devices as in r9_jobs.py (which must sit in <state dir>); pace_max_h: stop if the first logged
#   pace projects the training alone past this many hours.
# <state dir>/status final line: R9_DONE | R9_FAILED <what> | R9_STOP slow <projected hours>
ROOT=$1; PY=$2; ARMS=$3; LAYOUT=$4; CONC=$5; STEPS=$6; LOGE=$7; DEVS=$8; PACE_MAX_H=$9; SD=${10}
[ -n "$SD" ] || { echo "usage: r9_all.sh root py arms layout conc steps log_every devices pace_max_h statedir"; exit 2; }
cd "$ROOT" || exit 2; mkdir -p "$SD"
ST=$SD/status; : > "$ST"
git log --oneline 2>/dev/null | sed -n 1p | cut -c1-70 >> "$ST"
plan() {  # $1 stage
  $PY -I "$SD/r9_jobs.py" "$ROOT" "$PY" "$1" "$ARMS" "$LAYOUT" "$STEPS" "$LOGE" "$DEVS" "$SD/$1.json" >> "$ST" 2>&1
}
pace_guard() {  # $1 = runner pid. Reads the first logged row (step == LOGE) of any run of this box.
  local RUNNER=$1 W H F
  while kill -0 "$RUNNER" 2>/dev/null; do
    for F in "$ROOT"/runs/r9/wm/*/train_log.jsonl; do
      if [ -f "$F" ] && [ ! -f "$(dirname "$F")/train_done.json" ]; then
        W=$($PY -I -c '
import json,sys
for l in open(sys.argv[1]):
    try: r=json.loads(l)
    except Exception: continue
    if r.get("step")==int(sys.argv[2]) and "seconds" in r:
        print(r["seconds"]); break' "$F" "$LOGE")
        if [ -n "$W" ]; then
          H=$($PY -I -c 'import sys; print(round(float(sys.argv[1])*int(sys.argv[2])/int(sys.argv[3])/3600,3))' "$W" "$STEPS" "$LOGE")
          echo "PACE $(basename "$(dirname "$F")") step=$LOGE seconds=$W projected_hours=$H max=$PACE_MAX_H" >> "$ST"
          if $PY -I -c 'import sys; sys.exit(0 if float(sys.argv[1])>float(sys.argv[2]) else 1)' "$H" "$PACE_MAX_H"; then
            kill "$RUNNER" 2>/dev/null
            pkill -f "toy_wm.wm.train.*--out $ROOT/runs/r9/wm/" 2>/dev/null
            echo "R9_STOP slow $H" >> "$ST"
            return 1
          fi
          return 0
        fi
      fi
    done
    sleep 15
  done
  return 0
}
stage() {  # $1 stage
  echo "STAGE $1 start $(date -u +%FT%TZ)" >> "$ST"
  if ! plan "$1"; then echo "R9_FAILED gen $1" >> "$ST"; exit 1; fi
  OMP_NUM_THREADS=1 $PY scripts/r6_jobs.py --plan "$SD/$1.json" --concurrency "$CONC" --log "$SD/$1.log" > "$SD/$1.stdout" 2>&1 &
  local RP=$!
  if [ "$1" = train ]; then
    if ! pace_guard $RP; then exit 1; fi
  fi
  wait $RP
  if grep -q R6_JOBS_DONE "$SD/$1.log"; then echo "STAGE $1 done $(date -u +%FT%TZ)" >> "$ST"; else echo "R9_FAILED $1" >> "$ST"; exit 1; fi
}
stage train
stage eval
echo R9_DONE >> "$ST"
