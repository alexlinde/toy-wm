#!/usr/bin/env bash
# R9 amendment #39: the whole-system figures with the adopted policy (ft_ped_s0), on the VM CPU.
# R8 Phase 4's system stage (r8_p4_jobs.py stage "sys") with the policy changed, plus the
# instruction-id census (TOK) of the same policy on the two single-instruction suites.
# A finished run (its system.json / index.json present) is skipped, so a restart resumes.
#
#   nohup bash research/artifacts/r9r_sys.sh OUT=runs/r9r PAR=4 THREADS=2 \
#       POLICY=runs/r9p/pol/ft_ped_s0/train/ckpt_040000.pt LANG_FMT=runs/r8p4/lang_s%d/ckpt.pt \
#       < /dev/null > runs/r9r.nohup 2>&1 &
#
# Status: $OUT/state/status.txt (ends with R9R_DONE or R9R_FAILED).
set -u
for kv in "$@"; do export "$kv"; done
: "${OUT:?}" "${PAR:?}" "${THREADS:?}" "${POLICY:?}" "${LANG_FMT:?}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
mkdir -p "$OUT/state" "$OUT/logs"
ST="$OUT/state/status.txt"
say() { echo "$* $(date -u +%FT%TZ)" >> "$ST"; }
say "START r9r pid=$$ $(git rev-parse --short HEAD)"
JOBS="$OUT/state/jobs.txt"; : > "$JOBS"
add() { echo "$1|$2|$3" >> "$JOBS"; }   # name | done file | command
add tok_heldout_f5 "$OUT/tok/heldout_f5/index.json" "uv run python -m toy_wm.data.collect --mode suite --suite suites/suite_f5_heldout_v1.json --policy ckpt:$POLICY --device cpu --action-noise 0.0 --out $OUT/tok/heldout_f5"
add tok_heldout_rec "$OUT/tok/heldout_rec/index.json" "uv run python -m toy_wm.data.collect --mode suite --suite suites/suite_f5_recovery_v1.json --policy ckpt:$POLICY --device cpu --action-noise 0.0 --out $OUT/tok/heldout_rec"
for k in 0 1 2; do
  lang=$(printf "$LANG_FMT" "$k")
  for spec in "sys2 train f5_heldout" "sys2 train f5_recovery" "sys2 train f5x2_heldout" \
              "sys2h heldout_refs f5_heldout" "sys2h heldout_refs f5_recovery"; do
    set -- $spec; od="$OUT/sys/${1}_l${k}_$3"
    add "${1}_l${k}_$3" "$od/system.json" "uv run python -m toy_wm.lang.system --suite suites/suite_${3}_v1.json --policy-ckpt $POLICY --lang-ckpt $lang --refs $2 --max-trace 120 --rows all --device cpu --out $od"
  done
done
run_one() {
  local name=$1 donef=$2 cmd=$3
  [ -f "$donef" ] && return 0
  nice -n 5 bash -c "$cmd" > "$OUT/logs/$name.log" 2>&1
  if [ -f "$donef" ]; then say "FINISH $name"; else say "FAIL $name"; return 1; fi
}
export -f run_one say; export ST OUT
rc=0
while IFS='|' read -r name donef cmd; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n || rc=1; done
  run_one "$name" "$donef" "$cmd" &
done < "$JOBS"
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || rc=1; done
if [ "$rc" -ne 0 ] || grep -q "^FAIL" "$ST"; then say "R9R_FAILED"; exit 1; fi
say "R9R_DONE"
