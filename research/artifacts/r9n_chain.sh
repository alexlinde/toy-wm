#!/usr/bin/env bash
# R9 amendment #30 (phase 2): the chooser with the pixel forecast, three policy seeds, two
# scene sets, on the VM CPU. Runs the arms one after another, each in PARTS scene ranges
# side by side; a finished part (its chooser.json present) is skipped, so a restart resumes.
#
#   nohup bash research/artifacts/r9n_chain.sh OUT=runs/r9n PARTS=4 THREADS=2 SCENES=1080 \
#       WM0=runs/r9m/wm/slots_s0/ckpt.pt WM1=runs/r9m/wm/slots_s1/ckpt.pt \
#       POLICY_FMT=runs/r8p4/wide/take_s%d/train/ckpt_040000.pt < /dev/null > runs/r9n.nohup 2>&1 &
#
# Status: $OUT/state/status.txt (ends with R9N_DONE or R9N_FAILED).
set -u
for kv in "$@"; do export "$kv"; done
: "${OUT:?}" "${PARTS:?}" "${THREADS:?}" "${SCENES:?}" "${WM0:?}" "${WM1:?}" "${POLICY_FMT:?}"
mkdir -p "$OUT/state"
ST="$OUT/state/status.txt"
say() { echo "$* $(date -u +%FT%TZ)" >> "$ST"; }
say "START r9n pid=$$ $(git rev-parse --short HEAD)"
per=$(( (SCENES + PARTS - 1) / PARTS ))

run_arm() {   # seed set arm k forecast arrange disturb
  local seed=$1 sset=$2 arm=$3 k=$4 fc=$5 arrange=$6 disturb=$7
  local pol; pol=$(printf "$POLICY_FMT" "$seed")
  local d="$OUT/s$seed/${sset}_$arm" pids=() i lo n
  mkdir -p "$d"
  for (( i = 0; i < PARTS; i++ )); do
    lo=$(( i * per )); n=$(( SCENES - lo < per ? SCENES - lo : per ))
    [ "$n" -le 0 ] && continue
    [ -f "$d/p$i/chooser.json" ] && continue
    rm -rf "$d/p$i"
    nice -n 5 uv run python research/artifacts/r9h_chooser.py run --k "$k" --device cpu \
      --threads "$THREADS" --start "$lo" --limit "$n" --forecast "$fc" --horizon 8 --suite suites/suite_f5_heldout_v1.json \
      --arrange "$arrange" --disturb "$disturb" --policy "$pol" --debug 0 \
      --out "$d/p$i" > "$d/p$i.log" 2>&1 &
    pids+=($!)
  done
  local rc=0 p
  for p in "${pids[@]:-}"; do [ -n "$p" ] && { wait "$p" || rc=1; }; done
  for (( i = 0; i < PARTS; i++ )); do
    lo=$(( i * per )); [ $(( SCENES - lo )) -le 0 ] && continue
    [ -f "$d/p$i/chooser.json" ] || rc=1
  done
  if [ "$rc" -ne 0 ]; then say "FAIL s$seed ${sset}_$arm"; say "R9N_FAILED"; exit 1; fi
  say "FINISH s$seed ${sset}_$arm"
}

# the test's arms first (k1, wm1), then the simulator, then the reported second model
for arm in k1 wm1 sim wm0; do
  case $arm in
    k1) k=1; fc=sim ;; sim) k=8; fc=sim ;; wm1) k=8; fc="wm:$WM1" ;; wm0) k=8; fc="wm:$WM0" ;;
  esac
  for seed in 0 1 2; do
    run_arm "$seed" dist "$arm" "$k" "$fc" none on
    run_arm "$seed" top "$arm" "$k" "$fc" top off
  done
done
say "R9N_DONE"
