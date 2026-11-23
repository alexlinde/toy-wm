#!/usr/bin/env bash
# R9 amendment #34: baseline census of a policy on the follow-up start kinds (calm, no
# chooser, the held-out suite), on the VM CPU. Kinds one after another, each in PARTS scene
# ranges side by side; a finished part (its chooser.json present) is skipped on a restart.
#
#   nohup bash research/artifacts/r9o_base.sh OUT=runs/r9o/base_s0 PARTS=4 THREADS=2 \
#       SCENES=1080 POLICY=runs/r8p4/wide/take_s0/train/ckpt_040000.pt \
#       < /dev/null > runs/r9o_base_s0.nohup 2>&1 &
#
# Status: $OUT/state/status.txt (ends with R9O_BASE_DONE or R9O_BASE_FAILED).
set -u
for kv in "$@"; do export "$kv"; done
: "${OUT:?}" "${PARTS:?}" "${THREADS:?}" "${SCENES:?}" "${POLICY:?}"
mkdir -p "$OUT/state"
ST="$OUT/state/status.txt"
say() { echo "$* $(date -u +%FT%TZ)" >> "$ST"; }
say "START r9o_base pid=$$ $(git rev-parse --short HEAD)"
per=$(( (SCENES + PARTS - 1) / PARTS ))
for kind in onped ontile parked; do
  d="$OUT/$kind"; mkdir -p "$d"; pids=()
  for (( i = 0; i < PARTS; i++ )); do
    lo=$(( i * per )); n=$(( SCENES - lo < per ? SCENES - lo : per ))
    [ "$n" -le 0 ] && continue
    [ -f "$d/p$i/chooser.json" ] && continue
    rm -rf "$d/p$i"
    nice -n 5 uv run python research/artifacts/r9h_chooser.py run --k 1 --device cpu \
      --threads "$THREADS" --start "$lo" --limit "$n" --forecast sim --horizon 8 --suite suites/suite_f5_heldout_v1.json \
      --arrange "$kind" --disturb off --policy "$POLICY" --debug 0 \
      --out "$d/p$i" > "$d/p$i.log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]:-}"; do [ -n "$p" ] && { wait "$p" || rc=1; }; done
  for (( i = 0; i < PARTS; i++ )); do
    lo=$(( i * per )); [ $(( SCENES - lo )) -le 0 ] && continue
    [ -f "$d/p$i/chooser.json" ] || rc=1
  done
  if [ "$rc" -ne 0 ]; then say "FAIL $kind"; say "R9O_BASE_FAILED"; exit 1; fi
  say "FINISH $kind"
done
say "R9O_BASE_DONE"
