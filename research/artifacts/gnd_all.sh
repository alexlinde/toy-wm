#!/bin/bash
# Box-side GND3 chain (amendment #38): three seeds side by side. usage: gnd_all.sh <eval-conc per seed>
# ~/gnd/status final line: GND3_DONE | GND3_FAILED <what>
ARM=GND3; EC=$1; export PACE_MAX_H=5.5
ROOT=/home/ubuntu/toy-wm; cd $ROOT; mkdir -p ~/gnd
ST=~/gnd/status; : > $ST
echo "arm $ARM $(git log --oneline | head -1 | cut -c1-60) start $(date -u +%FT%TZ)" >> $ST
PIDS=""
for s in 0 1 2; do
  nohup bash ~/gnd/gnd_seed.sh $ARM $s $EC < /dev/null > ~/gnd/seed_$s.out 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
BAD=""
for s in 0 1 2; do tail -1 ~/gnd/seed_$s.chain | grep -q '^SEED_DONE$' || BAD="$BAD s$s"; done
[ -z "$BAD" ] && echo "GND3_DONE $(date -u +%FT%TZ)" >> $ST || echo "GND3_FAILED$BAD" >> $ST
