#!/bin/bash
# Box-side BIND chain for one arm: three seeds side by side. usage: bind_all.sh <arm> <eval-conc per seed>
# ~/bind/status final line: BIND_DONE | BIND_FAILED <what>
ARM=$1; EC=$2; export PACE_MAX_H=8
ROOT=/home/ubuntu/toy-wm; cd $ROOT; mkdir -p ~/bind
ST=~/bind/status; : > $ST
echo "arm $ARM $(git log --oneline | head -1 | cut -c1-60) start $(date -u +%FT%TZ)" >> $ST
PIDS=""
for s in 0 1 2; do
  nohup bash ~/bind/bind_seed.sh $ARM $s $EC < /dev/null > ~/bind/seed_$s.out 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
BAD=""
for s in 0 1 2; do tail -1 ~/bind/seed_$s.chain | grep -q '^SEED_DONE$' || BAD="$BAD s$s"; done
[ -z "$BAD" ] && echo "BIND_DONE $(date -u +%FT%TZ)" >> $ST || echo "BIND_FAILED$BAD" >> $ST
