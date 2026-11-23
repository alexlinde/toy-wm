#!/bin/bash
# R9 amendment #44 box-side chain A: the language layer retrained from scratch, seeds 0-2 (R8
# Phase 4's lang_train on the v6 sets plus the stack sets, #44's new flags at the grammar note's
# TRAIN values), run under nohup ON THE BOX. Independent of the adopted policy arm.
# usage (every key required, KEY=VALUE, any order):
#   r9t_lang_chain.sh ROOT=<repo root> PY=<python> OUT=<out root, runs/r9t> SEEDS=0,1,2
#     CARDS=<cuda indices, e.g. 0,1,2; seed k on the k-th> DEVICE_KIND=<cuda|cpu>
#     LANG_STEPS=40000 DATA_ROOT=<holds corpus_f5, tko_s*, rtk_s*, set_stack*, lang/: runs/r9t>
#     DRY_SUBSET=0 HOST_SLOTS=<CPU jobs at once> MAX_PROCS=<all jobs at once>
#     MIN_FREE_GB=<disk> POLL_S=<queue poll seconds>
# Stages: a checks (+ plan + CLI and input-path preflight) -> queue (c dry inputs (dry run only),
# d trainings; done file <OUT>/lang_s<k>/TRAIN_DONE written after a clean exit) -> h manifest
# (<OUT>/lang_s*, the state dir). Outputs <OUT>/lang_s<k>/; state <OUT>/state_lang.
# Status: <OUT>/state_lang/status.txt (append-only), live view progress.txt.
# Final line: R9TL_DONE | R9TL_FAILED <what>. <OUT>/state_lang/CHAIN_DONE on success.
# Restart: the same command; finished trainings skip, a partial lang_s<k> is removed and re-run;
# a different config is refused. Stop: kill "$(cat <OUT>/state_lang/queue.pid)", alone.
set -euEo pipefail
KEYS="ROOT PY OUT SEEDS CARDS DEVICE_KIND LANG_STEPS DATA_ROOT DRY_SUBSET HOST_SLOTS MAX_PROCS
MIN_FREE_GB POLL_S"
for kv in "$@"; do
  k=${kv%%=*}
  case " $(echo $KEYS) " in *" $k "*) printf -v "$k" '%s' "${kv#*=}" ;; *) echo "unknown key $k"; exit 2 ;; esac
done
for k in $KEYS; do [ -n "${!k:-}" ] || { echo "missing $k=..."; exit 2; }; done

cd "$ROOT"
export PYTHONPATH="$ROOT"
NCPU=$(nproc --all)
export OMP_NUM_THREADS=1
ST="$OUT/state_lang"
mkdir -p "$ST/logs"
STATUS="$ST/status.txt"
J=research/artifacts/r9t_lang_jobs.py
say() { echo "$1 $(date -u +%FT%TZ)" >> "$STATUS"; }
trap 'say "R9TL_FAILED line $LINENO (exit $?)"; exit 1' ERR

CFG=$(for k in $KEYS; do echo "$k=${!k}"; done)
if [ -f "$ST/config.txt" ]; then
  if [ "$CFG" != "$(cat "$ST/config.txt")" ]; then
    say "R9TL_FAILED restart with a different config (see $ST/config.txt)"; exit 1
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
    --format=csv > "$ST/logs/a_nvidia_smi.txt" 2>&1 || { say "R9TL_FAILED nvidia-smi"; exit 1; }
fi
if ! "$PY" $J check --seeds "$SEEDS" --cards "$CARDS" --device-kind "$DEVICE_KIND" \
    --min-free-gb "$MIN_FREE_GB" --data-root "$DATA_ROOT" --dry-subset "$DRY_SUBSET" \
    > "$ST/logs/a_check.log" 2>&1; then
  say "R9TL_FAILED checks (see $ST/logs/a_check.log)"; exit 1
fi
"$PY" $J plan --py "$PY" --out "$OUT" --state "$ST" --seeds "$SEEDS" --cards "$CARDS" \
  --device-kind "$DEVICE_KIND" --steps "$LANG_STEPS" --data-root "$DATA_ROOT" \
  --dry-subset "$DRY_SUBSET" --plan-out "$ST/plan.json" > "$ST/logs/a_plan.log" 2>&1 \
  || { say "R9TL_FAILED plan (see $ST/logs/a_plan.log)"; exit 1; }
if ! "$PY" $J preflight --plan "$ST/plan.json" > "$ST/logs/a_preflight.log" 2>&1; then
  say "R9TL_FAILED preflight (see $ST/logs/a_preflight.log)"; exit 1
fi
say "STAGE a_checks done $(sed -n 1p "$ST/logs/a_plan.log")"

QRC=0
OWN=$(for k in ${SEEDS//,/ }; do printf '%s,' "$OUT/lang_s$k"; done)"$ST/dry_inputs"
"$PY" $J run --plan "$ST/plan.json" --root "$ROOT" --own "$OWN" --logs "$ST/logs" \
  --status "$STATUS" --progress "$ST/progress.txt" --card-slots 1 --max-any 1 \
  --host-slots "$HOST_SLOTS" --max-procs "$MAX_PROCS" --poll-s "$POLL_S" > "$ST/logs/queue.log" 2>&1 &
QPID=$!
echo $QPID > "$ST/queue.pid"
wait $QPID || QRC=$?

say "STAGE h_manifest start"
ROOTS=$(for k in ${SEEDS//,/ }; do printf '%s,' "$OUT/lang_s$k"; done)"$ST"
"$PY" $J manifest --roots "$ROOTS" --out "$ST/MANIFEST.json" > "$ST/logs/h_manifest.log" 2>&1 \
  || { say "R9TL_FAILED manifest"; exit 1; }
say "STAGE h_manifest done $(cat "$ST/logs/h_manifest.log")"
if [ "$QRC" -ne 0 ]; then
  say "R9TL_FAILED queue exit $QRC (see this run's FAIL / BLOCKED / R9TL_QUEUE_FAILED lines above)"
  exit 1
fi
date -u +%FT%TZ > "$ST/CHAIN_DONE"
say "R9TL_DONE"
