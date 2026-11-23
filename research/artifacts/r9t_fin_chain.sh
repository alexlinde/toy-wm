#!/bin/bash
# R9 amendment #44 box-side chain C: the reads that need the adopted arm (language evaluation,
# three seeds; the whole system of #40 with stack rows; the switch of #38 with a stack row; the
# predictor's display read of #41), run under nohup ON THE BOX. Read by r9t_read2.py.
# usage (every key required, KEY=VALUE, any order):
#   r9t_fin_chain.sh ROOT=<repo root> PY=<python> OUT=<out root, runs/r9t>
#     POL_ROOT=<holds the adopted arm's pol/ and census/: runs/r9t or runs/r9u>
#     ARM=<stk40|stk100, the adopted arm> ARM_STEPS=<40000|100000> POL_SEED=<the shipped policy seed>
#     LANG_SEED=<the shipped language seed>
#     WM=<the switch's predictor ckpt> WM_ROOT=<holds slots_s0, slots_s1: runs/r9t/wm>
#       (awaited: the wm switch parts and the display jobs wait for both predictor runs'
#        train_done.json; everything else starts at once)
#     DATA_ROOT=<holds lang/test_f5x2, lang/test_stack_x2: runs/r9t> EXPECT=<registered | census-count JSON>
#     CARDS=<cuda indices> DEVICE_KIND=<cuda|cpu> LANG_N=<registered | n per stratum (dry)>
#     SYS_LIMIT=<all | first N scenes (dry)> CHOOSER_LIMIT=<all | N> CHOOSER_PARTS=<ranges per arm>
#     E_ARR_N=200 DRY_SUBSET=0 CARD_SLOTS=<jobs per card> MAX_ANY=<card jobs at once>
#     HOST_SLOTS=<CPU jobs> MAX_PROCS=<all jobs> MIN_FREE_GB=<disk> POLL_S=<seconds>
# LANG_SEED is recorded in the config (the page's language seed for the language read's
# "ships" line); the system runs all three language seeds, as #40.
# Stages: a checks (+ plan + preflight) -> queue (d language evaluation, e system, f switch,
# g display read) -> h manifest (<OUT>/fin, the state dir). State <OUT>/state_fin: status.txt,
# progress.txt. Final line: R9TF_DONE | R9TF_FAILED <what>; CHAIN_DONE on success.
# Restart: the same command; done jobs skip, partial outputs under <OUT>/fin removed and re-run;
# a different config is refused. Stop: kill "$(cat <OUT>/state_fin/queue.pid)", alone.
set -euEo pipefail
KEYS="ROOT PY OUT POL_ROOT ARM ARM_STEPS POL_SEED LANG_SEED WM WM_ROOT DATA_ROOT EXPECT CARDS DEVICE_KIND LANG_N
SYS_LIMIT CHOOSER_LIMIT CHOOSER_PARTS E_ARR_N DRY_SUBSET CARD_SLOTS MAX_ANY HOST_SLOTS MAX_PROCS
MIN_FREE_GB POLL_S"
for kv in "$@"; do
  k=${kv%%=*}
  case " $(echo $KEYS) " in *" $k "*) printf -v "$k" '%s' "${kv#*=}" ;; *) echo "unknown key $k"; exit 2 ;; esac
done
for k in $KEYS; do [ -n "${!k:-}" ] || { echo "missing $k=..."; exit 2; }; done
case "$LANG_SEED" in 0|1|2) ;; *) echo "LANG_SEED must be 0, 1 or 2"; exit 2 ;; esac
case "$POL_SEED" in 0|1|2) ;; *) echo "POL_SEED must be 0, 1 or 2"; exit 2 ;; esac

cd "$ROOT"
export PYTHONPATH="$ROOT"
NCPU=$(nproc --all)
export OMP_NUM_THREADS=1
ST="$OUT/state_fin"
mkdir -p "$ST/logs"
STATUS="$ST/status.txt"
J=research/artifacts/r9t_fin_jobs.py
say() { echo "$1 $(date -u +%FT%TZ)" >> "$STATUS"; }
trap 'say "R9TF_FAILED line $LINENO (exit $?)"; exit 1' ERR

CFG=$(for k in $KEYS; do echo "$k=${!k}"; done)
if [ -f "$ST/config.txt" ]; then
  if [ "$CFG" != "$(cat "$ST/config.txt")" ]; then
    say "R9TF_FAILED restart with a different config (see $ST/config.txt)"; exit 1
  fi
  say "RESTART chain pid=$$"
else
  echo "$CFG" > "$ST/config.txt"
  say "START chain pid=$$ ncpu=$NCPU $(git log --oneline 2>/dev/null | sed -n 1p | cut -c1-60)"
fi
echo $$ > "$ST/chain.pid"
rm -f "$ST/CHAIN_DONE"

say "STAGE a_checks start"
if [ "$DEVICE_KIND" = cuda ]; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version \
    --format=csv > "$ST/logs/a_nvidia_smi.txt" 2>&1 || { say "R9TF_FAILED nvidia-smi"; exit 1; }
fi
if ! "$PY" $J check --out "$OUT" --pol-root "$POL_ROOT" --arm "$ARM" --arm-steps "$ARM_STEPS" --wm "$WM" --wm-root "$WM_ROOT" \
    --cards "$CARDS" --data-root "$DATA_ROOT" --expect "$EXPECT" --device-kind "$DEVICE_KIND" \
    --min-free-gb "$MIN_FREE_GB" --dry-subset "$DRY_SUBSET" > "$ST/logs/a_check.log" 2>&1; then
  say "R9TF_FAILED checks (see $ST/logs/a_check.log)"; exit 1
fi
"$PY" $J plan --py "$PY" --out "$OUT" --state "$ST" --pol-root "$POL_ROOT" --pol-seed "$POL_SEED" --arm "$ARM" --arm-steps "$ARM_STEPS" --wm "$WM" \
  --wm-root "$WM_ROOT" --cards "$CARDS" --data-root "$DATA_ROOT" --lang-n "$LANG_N" \
  --sys-limit "$SYS_LIMIT" --chooser-limit "$CHOOSER_LIMIT" --chooser-parts "$CHOOSER_PARTS" \
  --e-arr-n "$E_ARR_N" --device-kind "$DEVICE_KIND" --plan-out "$ST/plan.json" \
  > "$ST/logs/a_plan.log" 2>&1 || { say "R9TF_FAILED plan (see $ST/logs/a_plan.log)"; exit 1; }
if ! "$PY" $J preflight --plan "$ST/plan.json" > "$ST/logs/a_preflight.log" 2>&1; then
  say "R9TF_FAILED preflight (see $ST/logs/a_preflight.log)"; exit 1
fi
say "STAGE a_checks done $(sed -n 1p "$ST/logs/a_plan.log")"
mkdir -p "$OUT/fin/lang"      # toy_wm.lang.evaluate writes its JSON into an existing directory

QRC=0
"$PY" $J run --plan "$ST/plan.json" --root "$ROOT" --own "$OUT/fin,$ST/wm_ready" --logs "$ST/logs" \
  --status "$STATUS" --progress "$ST/progress.txt" --card-slots "$CARD_SLOTS" --max-any "$MAX_ANY" \
  --host-slots "$HOST_SLOTS" --max-procs "$MAX_PROCS" --poll-s "$POLL_S" > "$ST/logs/queue.log" 2>&1 &
QPID=$!
echo $QPID > "$ST/queue.pid"
wait $QPID || QRC=$?

say "STAGE h_manifest start"
"$PY" $J manifest --roots "$OUT/fin,$ST" --out "$ST/MANIFEST.json" > "$ST/logs/h_manifest.log" 2>&1 \
  || { say "R9TF_FAILED manifest"; exit 1; }
say "STAGE h_manifest done $(cat "$ST/logs/h_manifest.log")"
if [ "$QRC" -ne 0 ]; then
  say "R9TF_FAILED queue exit $QRC (see this run's FAIL / BLOCKED / R9TF_QUEUE_FAILED lines above)"
  exit 1
fi
date -u +%FT%TZ > "$ST/CHAIN_DONE"
say "R9TF_DONE"
