#!/bin/bash
# Box-side: disturbed census on the three BASE checkpoints (same flags as eval_take's pert_f5_both).
cd /home/ubuntu/toy-wm; ST=~/p4x/status; : > $ST
echo "STAGE base_pert start $(date -u +%FT%TZ)" >> $ST
if OMP_NUM_THREADS=1 python3 scripts/r6_jobs.py --plan ~/p4x/base_pert.json --concurrency 3 --log ~/p4x/base_pert.log > ~/p4x/base_pert.stdout 2>&1; then
  echo "STAGE base_pert done $(date -u +%FT%TZ)" >> $ST; echo P4X_DONE >> $ST
else echo "P4X_FAILED base_pert" >> $ST; fi
