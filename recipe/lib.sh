# Shared by the recipe's numbered scripts (source it, do not run it).
#   ROOT   where everything is written                     (default runs/recipe)
#   DEV    torch device of trainings and policy rollouts   (default cuda:0)
#   SEEDS  policy and language seeds                       (default "0 1 2")
#   DRY=1  print every command instead of running it
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT=${ROOT:-runs/recipe}
DEV=${DEV:-cuda:0}
SEEDS=${SEEDS:-0 1 2}
DRY=${DRY:-0}
D=$ROOT/data            # collected episodes
P=$ROOT/policy          # policy checkpoints
L=$ROOT/language        # language-layer checkpoints
W=$ROOT/predictor       # world-model checkpoints
C=$ROOT/census          # the policy's evaluation episodes

# the disturbance: three shoves of the objects and two bursts on the gripper
SHAKE="--shake-count 3 --shake-speed 16 --shake-window 60"
BURST="--perturb-bursts 2 --perturb-len 4 --perturb-motion 0.8 --perturb-grip-prob 0.3 --perturb-window 60"

step() {  # step <done file> <command...>: skipped when the done file exists
  local done=$1; shift
  if [ "$DRY" = 1 ]; then echo "$*"; return; fi
  if [ -e "$done" ]; then echo "have $done"; return; fi
  echo "+ $*"; "$@"
}
py() { local done=$1; shift; step "$done" uv run python "$@"; }

demos() {  # demos <dir> <task> <episodes> <namespace> <bands> <policy> [flags...]
  local out=$1 task=$2 n=$3 ns=$4 bands=$5 pol=$6; shift 6
  py "$out/index.json" -m toy_wm.data.collect --mode demos --task "$task" \
    --episodes "$n" --seed-namespace "$ns" --bands "$bands" --policy "$pol" \
    --action-noise 0.0 --out "$out" "$@"
}
suite() {  # suite <dir> <suite name> <policy> [flags...]: one episode per scene
  local out=$1 name=$2 pol=$3; shift 3
  py "$out/index.json" -m toy_wm.data.collect --mode suite \
    --suite "suites/suite_$name.json" --policy "$pol" --action-noise 0.0 \
    --out "$out" "$@"
}
train_policy() {  # train_policy <dir> <steps> <lr> <seed> <set,set,...> [flags...]
  local out=$1 steps=$2 lr=$3 seed=$4 sets=$5; shift 5
  py "$out/ckpt_$(printf %06d "$steps").pt" -m toy_wm.train.train \
    --demos "instr:$D/place" --train-only-demos "$sets" "$@" \
    --steps "$steps" --batch 64 --seed "$seed" --lr "$lr" --device "$DEV" \
    --out "$out" --dev-suite suites/suite_f5_dev_small_v1.json \
    --val-episodes 20 --warmup 500 --horizon 16 --cotrain-ground 16
}
instr() {  # instr <name>...: "instr:$D/a,instr:$D/b"
  local s=""; for n in "$@"; do s="$s,instr:$D/$n"; done; echo "${s#,}"
}
