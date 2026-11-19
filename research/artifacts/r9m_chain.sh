#!/bin/bash
# R9 amendment #28 (phase 1) box-side chain: one 8-card session, run under nohup ON THE BOX.
# usage (every key required, KEY=VALUE, any order):
#   r9m_chain.sh ROOT=<repo root> PY=<python> OUT=<out root, e.g. runs/r9m> ARR_USE=<runs/r9/arr_use>
#     DEVICES=<8 device strings, card 0..7, e.g. cuda:0,...,cuda:7 or cpu,...,cpu>
#     WM_STEPS=120000 WM_BATCH=64 WM_LOG_EVERY=2000 POL_STEPS=40000 PLAY_EPS=150 EARR_N=200
#     CENSUS_LIMIT=all CHOOSER_LIMIT=all CHOOSER_PARTS=8 WM_EVAL_MAX=0 DRY_SUBSET=0
#     COMPILE=<none|default|reduce-overhead> TF32=<on|off> MAX_GB=34 PACE_MAX_H=<h, 0 = off>
#     CARD_SLOTS=<GPU jobs per free card> MAX_ANY=<GPU jobs at once> HOST_SLOTS=<CPU jobs at once>
#     MAX_PROCS=<all jobs at once, trainings included>
#     EVAL_WEIGHT=<card slots one WM evaluation takes> MIN_FREE_GB=<disk> POLL_S=<queue poll seconds>
# Stages: a checks (+ plan + CLI preflight) -> queue (b collect, c inputs, d trainings, e censuses,
# f WM evaluations, g chooser; per-job done markers, dependencies, one log per job) -> h manifest.
# Status: $OUT/state/status.txt (append-only; read-only watchers `cat` it), live view
# $OUT/state/progress.txt. Final line: R9M_DONE | R9M_FAILED <what>. $OUT/state/CHAIN_DONE on success.
# Restart: run the same command again; finished jobs skip on their done files, partial outputs
# under OUT / ARR_USE are removed and re-run. A restart with a different config is refused.
# Stop: kill the QUEUE by PID, alone: kill "$(cat $OUT/state/queue.pid)" (it terminates its jobs).
set -euEo pipefail
KEYS="ROOT PY OUT ARR_USE DEVICES WM_STEPS WM_BATCH WM_LOG_EVERY POL_STEPS PLAY_EPS EARR_N CENSUS_LIMIT
CHOOSER_LIMIT CHOOSER_PARTS WM_EVAL_MAX DRY_SUBSET COMPILE TF32 MAX_GB PACE_MAX_H CARD_SLOTS MAX_ANY
HOST_SLOTS MAX_PROCS EVAL_WEIGHT MIN_FREE_GB POLL_S"
for kv in "$@"; do
  k=${kv%%=*}
  case " $(echo $KEYS) " in *" $k "*) printf -v "$k" '%s' "${kv#*=}" ;; *) echo "unknown key $k"; exit 2 ;; esac
done
for k in $KEYS; do [ -n "${!k:-}" ] || { echo "missing $k=..."; exit 2; }; done

cd "$ROOT"
export PYTHONPATH="$ROOT"      # the box runs system python3; the package is not installed there
NCPU=$(nproc --all)            # before OMP_NUM_THREADS: plain `nproc` obeys it and would say 1
export OMP_NUM_THREADS=1       # one thread per process; every job here is one process
ST="$OUT/state"
mkdir -p "$ST/logs"
STATUS="$ST/status.txt"
say() { echo "$1 $(date -u +%FT%TZ)" >> "$STATUS"; }
trap 'say "R9M_FAILED line $LINENO (exit $?)"; exit 1' ERR

CFG=$(for k in $KEYS; do echo "$k=${!k}"; done)
if [ -f "$ST/config.txt" ]; then
  if [ "$CFG" != "$(cat "$ST/config.txt")" ]; then
    say "R9M_FAILED restart with a different config (see $ST/config.txt)"; exit 1
  fi
  say "RESTART chain pid=$$"
else
  echo "$CFG" > "$ST/config.txt"
  say "START chain pid=$$ ncpu=$NCPU $(git log --oneline 2>/dev/null | sed -n 1p | cut -c1-60)"
fi
echo $$ > "$ST/chain.pid"
rm -f "$ST/CHAIN_DONE"

# a. checks, plan, preflight (cheap; run on every start, so a restart re-checks)
say "STAGE a_checks start"
if [[ "$DEVICES" == *cuda* ]]; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version \
    --format=csv > "$ST/logs/a_nvidia_smi.txt" 2>&1 || { say "R9M_FAILED nvidia-smi"; exit 1; }
else
  echo "cpu devices: nvidia-smi skipped" > "$ST/logs/a_nvidia_smi.txt"
fi
if ! "$PY" research/artifacts/r9m_jobs.py check --devices "$DEVICES" --arr-use "$ARR_USE" \
    --min-free-gb "$MIN_FREE_GB" > "$ST/logs/a_check.log" 2>&1; then
  say "R9M_FAILED checks (see $ST/logs/a_check.log)"; exit 1
fi
"$PY" research/artifacts/r9m_jobs.py plan --py "$PY" --out "$OUT" --state "$ST" --arr-use "$ARR_USE" \
  --devices "$DEVICES" --wm-steps "$WM_STEPS" --wm-batch "$WM_BATCH" --wm-log-every "$WM_LOG_EVERY" \
  --pol-steps "$POL_STEPS" --census-limit "$CENSUS_LIMIT" --chooser-limit "$CHOOSER_LIMIT" \
  --chooser-parts "$CHOOSER_PARTS" --play-eps "$PLAY_EPS" --earr-n "$EARR_N" --compile "$COMPILE" \
  --tf32 "$TF32" --wm-eval-max "$WM_EVAL_MAX" --max-gb "$MAX_GB" --pace-max-h "$PACE_MAX_H" \
  --dry-subset "$DRY_SUBSET" --eval-weight "$EVAL_WEIGHT" --plan-out "$ST/plan.json" \
  > "$ST/logs/a_plan.log" 2>&1 || { say "R9M_FAILED plan (see $ST/logs/a_plan.log)"; exit 1; }
if ! "$PY" research/artifacts/r9m_jobs.py preflight --plan "$ST/plan.json" > "$ST/logs/a_preflight.log" 2>&1; then
  say "R9M_FAILED CLI preflight (see $ST/logs/a_preflight.log)"; exit 1
fi
say "STAGE a_checks done $(sed -n 1p "$ST/logs/a_plan.log")"

# b-g. the queue (foreground; its exit code decides the chain's last line)
QRC=0
"$PY" research/artifacts/r9m_jobs.py run --plan "$ST/plan.json" --root "$ROOT" --own "$OUT,$ARR_USE" \
  --logs "$ST/logs" --status "$STATUS" --progress "$ST/progress.txt" --card-slots "$CARD_SLOTS" \
  --max-any "$MAX_ANY" --host-slots "$HOST_SLOTS" --max-procs "$MAX_PROCS" --poll-s "$POLL_S" > "$ST/logs/queue.log" 2>&1 &
QPID=$!
echo $QPID > "$ST/queue.pid"
wait $QPID || QRC=$?

# h. manifest, whatever the queue's outcome (it hashes what exists)
say "STAGE h_manifest start"
"$PY" research/artifacts/r9m_jobs.py manifest --roots "$OUT,$ARR_USE" --out "$ST/MANIFEST.json" \
  > "$ST/logs/h_manifest.log" 2>&1 || { say "R9M_FAILED manifest"; exit 1; }
say "STAGE h_manifest done $(cat "$ST/logs/h_manifest.log")"
if [ "$QRC" -ne 0 ]; then
  say "R9M_FAILED queue exit $QRC (see this run's FAIL / BLOCKED / R9M_QUEUE_FAILED lines above)"
  exit 1
fi
date -u +%FT%TZ > "$ST/CHAIN_DONE"
say "R9M_DONE"
