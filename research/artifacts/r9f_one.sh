#!/bin/bash
# R9 amendment #15: one structured oracle run on its own box (TF32 products, compiled loop).
# usage: r9f_one.sh <repo root> <python> <data file> <out dir> <arm> <arch> <steps>
# Status lines go to <out>/status: R9F_ONE_DONE <arm> or R9F_ONE_FAILED <arm>.
set -u
ROOT=$1; PY=$2; DATA=$3; OUT=$4; ARM=$5; ARCH=$6; STEPS=$7
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT"
mkdir -p "$OUT"
echo "STAGE train $ARM start $(date -u +%FT%TZ)" >> "$OUT/status"
if "$PY" research/artifacts/r9d_oracle.py train --data "$DATA" --arch "$ARCH" --seed 0 --batch 512 --lr 3e-4 --sup-every 8 \
    --steps "$STEPS" --device cuda:0 --compile reduce-overhead --tf32 on --threads 2 --log-every 2000 \
    --out "$OUT/c_${ARM}_s0" > "$OUT/train_$ARM.log" 2>&1; then
  echo "R9F_ONE_DONE $ARM $(date -u +%FT%TZ)" >> "$OUT/status"
else
  echo "R9F_ONE_FAILED $ARM $(date -u +%FT%TZ)" >> "$OUT/status"
fi
