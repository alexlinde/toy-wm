#!/bin/bash
# R9 amendment #36 box-side chain: the pedestal fine-tune (FT-PED, FT-PT x seeds 0-2) and ten
# censuses of nine policies, run under nohup ON THE BOX. No world-model or chooser stages.
# usage (every key required, KEY=VALUE, any order):
#   r9p_chain.sh ROOT=<repo root> PY=<python> OUT=<out root, runs/r9p>
#     SEEDS=<seeds this box holds: 0,1,2 = the whole session; k = a per-seed box>
#     GPUS=<physical cards, any >= 1> LANES=<training lanes per card> DEVICE_KIND=<cuda|cpu>
#     POL_STEPS=40000 CENSUS_LIMIT=all DRY_SUBSET=0
#     CARD_SLOTS=<census jobs per free lane> MAX_ANY=<census jobs at once>
#     HOST_SLOTS=<CPU jobs at once> MAX_PROCS=<all jobs at once, trainings included>
#     MIN_FREE_GB=<disk> POLL_S=<queue poll seconds>
# Stages: a checks (+ plan + CLI and input-path preflight) -> queue (c dry inputs (dry run only),
# d trainings, e censuses; per-job done markers, dependencies, one log per job) -> h manifest.
# Status: $OUT/state/status.txt (append-only; read-only watchers `cat` it), live view
# $OUT/state/progress.txt. Final line: R9P_DONE | R9P_FAILED <what>. $OUT/state/CHAIN_DONE on success.
# Restart: run the same command again; finished jobs skip on their done files, partial outputs
# under OUT are removed and re-run. A restart with a different config is refused.
# Stop: kill the QUEUE by PID, alone: kill "$(cat $OUT/state/queue.pid)" (it terminates its jobs).
set -euEo pipefail
KEYS="ROOT PY OUT SEEDS GPUS LANES DEVICE_KIND POL_STEPS CENSUS_LIMIT DRY_SUBSET CARD_SLOTS MAX_ANY
HOST_SLOTS MAX_PROCS MIN_FREE_GB POLL_S"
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
trap 'say "R9P_FAILED line $LINENO (exit $?)"; exit 1' ERR

CFG=$(for k in $KEYS; do echo "$k=${!k}"; done)
if [ -f "$ST/config.txt" ]; then
  if [ "$CFG" != "$(cat "$ST/config.txt")" ]; then
    say "R9P_FAILED restart with a different config (see $ST/config.txt)"; exit 1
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
if [ "$DEVICE_KIND" = cuda ]; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version \
    --format=csv > "$ST/logs/a_nvidia_smi.txt" 2>&1 || { say "R9P_FAILED nvidia-smi"; exit 1; }
else
  echo "cpu devices: nvidia-smi skipped" > "$ST/logs/a_nvidia_smi.txt"
fi
if ! "$PY" research/artifacts/r9p_jobs.py check --seeds "$SEEDS" --gpus "$GPUS" --lanes "$LANES" \
    --device-kind "$DEVICE_KIND" --max-procs "$MAX_PROCS" --min-free-gb "$MIN_FREE_GB" \
    > "$ST/logs/a_check.log" 2>&1; then
  say "R9P_FAILED checks (see $ST/logs/a_check.log)"; exit 1
fi
"$PY" research/artifacts/r9p_jobs.py plan --py "$PY" --out "$OUT" --state "$ST" \
  --seeds "$SEEDS" --gpus "$GPUS" --lanes "$LANES" --device-kind "$DEVICE_KIND" --pol-steps "$POL_STEPS" \
  --census-limit "$CENSUS_LIMIT" --dry-subset "$DRY_SUBSET" --plan-out "$ST/plan.json" \
  > "$ST/logs/a_plan.log" 2>&1 || { say "R9P_FAILED plan (see $ST/logs/a_plan.log)"; exit 1; }
if ! "$PY" research/artifacts/r9p_jobs.py preflight --plan "$ST/plan.json" > "$ST/logs/a_preflight.log" 2>&1; then
  say "R9P_FAILED preflight (see $ST/logs/a_preflight.log)"; exit 1
fi
say "STAGE a_checks done $(sed -n 1p "$ST/logs/a_plan.log")"

# c-e. the queue (foreground; its exit code decides the chain's last line)
QRC=0
"$PY" research/artifacts/r9p_jobs.py run --plan "$ST/plan.json" --root "$ROOT" --own "$OUT" \
  --logs "$ST/logs" --status "$STATUS" --progress "$ST/progress.txt" --card-slots "$CARD_SLOTS" \
  --max-any "$MAX_ANY" --host-slots "$HOST_SLOTS" --max-procs "$MAX_PROCS" --poll-s "$POLL_S" > "$ST/logs/queue.log" 2>&1 &
QPID=$!
echo $QPID > "$ST/queue.pid"
wait $QPID || QRC=$?

# h. manifest, whatever the queue's outcome (it hashes what exists)
say "STAGE h_manifest start"
"$PY" research/artifacts/r9p_jobs.py manifest --roots "$OUT" --out "$ST/MANIFEST.json" \
  > "$ST/logs/h_manifest.log" 2>&1 || { say "R9P_FAILED manifest"; exit 1; }
say "STAGE h_manifest done $(cat "$ST/logs/h_manifest.log")"
if [ "$QRC" -ne 0 ]; then
  say "R9P_FAILED queue exit $QRC (see this run's FAIL / BLOCKED / R9P_QUEUE_FAILED lines above)"
  exit 1
fi
date -u +%FT%TZ > "$ST/CHAIN_DONE"
say "R9P_DONE"
