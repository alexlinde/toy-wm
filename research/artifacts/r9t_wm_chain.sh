#!/bin/bash
# R9 amendment #44 box-side chain B: the slot predictor trained again (#29's slots recipe, seeds 0
# and 1) on corpus D collected again under world v6 plus the stack episodes (#46, #47), run under
# nohup ON THE BOX. The display read is chain C's (it needs the adopted arm).
# usage (every key required, KEY=VALUE, any order):
#   r9t_wm_chain.sh ROOT=<repo root> PY=<python> OUT=<out root, runs/r9t>
#     DATA_ROOT=<holds session 1's corpus_f5, tko_s0, rtk_s0, set_stack*: runs/r9t>
#     CARDS=<two cuda indices: seed 0, seed 1> DEVICE_KIND=<cuda|cpu>
#     WAIT_FOR=<file whose existence lets the trainings start: runs/r9t/state/CHAIN_DONE>
#     STACK_POL_CKPT=<runs/r9t/pol/stk40_s0/train/ckpt_040000.pt> COLLECT_DEVICE=<cpu|cuda:N>
#     WM_STEPS=120000 WM_LOG_EVERY=2000 MAX_GB=34 PACE_MAX_H=<kill a training projected longer>
#     DRY_SUBSET=0 HOST_SLOTS=<CPU jobs at once> MAX_PROCS=<all jobs at once>
#     MIN_FREE_GB=<disk> POLL_S=<queue poll seconds>
# Stages: a checks (+ plan + preflight) -> queue (b 13 collections from the start; c corpus D
# with #47's pinned reductions, and the start gate polling WAIT_FOR; d two trainings, done file
# <OUT>/wm/slots_s<k>/train_done.json) -> h manifest (<OUT>/wm, the state dir).
# State <OUT>/state_wm: status.txt (append-only), progress.txt. Final line: R9TW_DONE |
# R9TW_FAILED <what>; CHAIN_DONE on success. Restart: the same command (done jobs skip, partial
# outputs under <OUT>/wm removed and re-run; a different config is refused).
# Stop: kill "$(cat <OUT>/state_wm/queue.pid)", alone.
set -euEo pipefail
KEYS="ROOT PY OUT DATA_ROOT CARDS DEVICE_KIND WAIT_FOR STACK_POL_CKPT COLLECT_DEVICE WM_STEPS
WM_LOG_EVERY MAX_GB PACE_MAX_H DRY_SUBSET HOST_SLOTS MAX_PROCS MIN_FREE_GB POLL_S"
for kv in "$@"; do
  k=${kv%%=*}
  case " $(echo $KEYS) " in *" $k "*) printf -v "$k" '%s' "${kv#*=}" ;; *) echo "unknown key $k"; exit 2 ;; esac
done
for k in $KEYS; do [ -n "${!k:-}" ] || { echo "missing $k=..."; exit 2; }; done

cd "$ROOT"
export PYTHONPATH="$ROOT"
NCPU=$(nproc --all)
export OMP_NUM_THREADS=1
ST="$OUT/state_wm"
mkdir -p "$ST/logs"
STATUS="$ST/status.txt"
J=research/artifacts/r9t_wm_jobs.py
say() { echo "$1 $(date -u +%FT%TZ)" >> "$STATUS"; }
trap 'say "R9TW_FAILED line $LINENO (exit $?)"; exit 1' ERR

CFG=$(for k in $KEYS; do echo "$k=${!k}"; done)
if [ -f "$ST/config.txt" ]; then
  if [ "$CFG" != "$(cat "$ST/config.txt")" ]; then
    say "R9TW_FAILED restart with a different config (see $ST/config.txt)"; exit 1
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
    --format=csv > "$ST/logs/a_nvidia_smi.txt" 2>&1 || { say "R9TW_FAILED nvidia-smi"; exit 1; }
fi
if ! "$PY" $J check --cards "$CARDS" --device-kind "$DEVICE_KIND" --data-root "$DATA_ROOT" \
    --stack-pol-ckpt "$STACK_POL_CKPT" --min-free-gb "$MIN_FREE_GB" --dry-subset "$DRY_SUBSET" \
    > "$ST/logs/a_check.log" 2>&1; then
  say "R9TW_FAILED checks (see $ST/logs/a_check.log)"; exit 1
fi
"$PY" $J plan --py "$PY" --out "$OUT" --state "$ST" --cards "$CARDS" --device-kind "$DEVICE_KIND" \
  --data-root "$DATA_ROOT" --stack-pol-ckpt "$STACK_POL_CKPT" --collect-device "$COLLECT_DEVICE" \
  --wait-for "$WAIT_FOR" --wm-steps "$WM_STEPS" --wm-log-every "$WM_LOG_EVERY" --max-gb "$MAX_GB" \
  --pace-max-h "$PACE_MAX_H" --dry-subset "$DRY_SUBSET" --plan-out "$ST/plan.json" \
  > "$ST/logs/a_plan.log" 2>&1 || { say "R9TW_FAILED plan (see $ST/logs/a_plan.log)"; exit 1; }
if ! "$PY" $J preflight --plan "$ST/plan.json" > "$ST/logs/a_preflight.log" 2>&1; then
  say "R9TW_FAILED preflight (see $ST/logs/a_preflight.log)"; exit 1
fi
say "STAGE a_checks done $(sed -n 1p "$ST/logs/a_plan.log")"

QRC=0
"$PY" $J run --plan "$ST/plan.json" --root "$ROOT" --own "$OUT/wm,$ST/corpus_d.json,$ST/wait_ok" \
  --logs "$ST/logs" --status "$STATUS" --progress "$ST/progress.txt" --card-slots 1 --max-any 1 \
  --host-slots "$HOST_SLOTS" --max-procs "$MAX_PROCS" --poll-s "$POLL_S" > "$ST/logs/queue.log" 2>&1 &
QPID=$!
echo $QPID > "$ST/queue.pid"
wait $QPID || QRC=$?

say "STAGE h_manifest start"
"$PY" $J manifest --roots "$OUT/wm,$ST" --out "$ST/MANIFEST.json" > "$ST/logs/h_manifest.log" 2>&1 \
  || { say "R9TW_FAILED manifest"; exit 1; }
say "STAGE h_manifest done $(cat "$ST/logs/h_manifest.log")"
if [ "$QRC" -ne 0 ]; then
  say "R9TW_FAILED queue exit $QRC (see this run's FAIL / BLOCKED / R9TW_QUEUE_FAILED lines above)"
  exit 1
fi
date -u +%FT%TZ > "$ST/CHAIN_DONE"
say "R9TW_DONE"
