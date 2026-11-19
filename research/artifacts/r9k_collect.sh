#!/usr/bin/env bash
# R9 #22/#23 data round: nine teacher sets, VM CPU. Usage: r9k_collect.sh OUT_ROOT
# Each set is one collector run; sets run in parallel, one thread each.
set -u
OUT="$1"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
DIST="--shake-count 3 --shake-speed 16 --shake-window 60 --perturb-bursts 2 --perturb-len 4 --perturb-motion 0.8 --perturb-grip-prob 0.3 --perturb-window 60"
run() {  # name episodes policy extra...
  local name="$1" n="$2" pol="$3"; shift 3
  uv run python -m toy_wm.data.collect --mode demos --task commanded \
    --episodes "$n" --seed-namespace "r9arr/$name" --bands trained \
    --policy "$pol" --action-noise 0.0 --out "$OUT/$name" "$@" \
    > "$OUT/$name.log" 2>&1
  echo "$name exit $?" >> "$OUT/done.txt"
}
run wall_calm 300 teacher:carry4_v2 --arrange wall &
run wall_dist 300 teacher:carry4_v2 --arrange wall $DIST &
run top_calm 200 teacher:carry4_v2 --arrange top &
run top_dist 200 teacher:carry4_v2 --arrange top $DIST &
run under_calm 200 teacher:carry4_v2 --arrange under &
run under_dist 200 teacher:carry4_v2 --arrange under $DIST &
run occupied_calm 200 teacher:carry4_v2 --arrange occupied &
run occupied_dist 200 teacher:carry4_v2 --arrange occupied $DIST &
wait
run plain_dist 600 teacher:auto4_v2 $DIST
echo "all done" >> "$OUT/done.txt"
