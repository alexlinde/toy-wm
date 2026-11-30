# The recipe

How the live system was made, as plain scripts in running order. Each command
is one line of output with `DRY=1`:

```bash
DRY=1 bash recipe/3_policy_stage2.sh     # print the commands
bash recipe/1_teacher_data.sh            # run them (skips what is already there)
```

| script | makes | where | cost |
|---|---|---|---|
| `1_teacher_data.sh` | demonstrations by the scripted teachers | CPU | hours on one core; sets are independent |
| `2_policy_stage1.sh` | the policy from scratch (274,000 steps) and its take-over episodes | GPU | about 3.5 h (three seeds side by side on one A100) |
| `3_policy_stage2.sh` | the shipped policy (100,000 further steps) | GPU | about 55 min per seed |
| `4_language.sh` | the language layer (40,000 steps) | GPU | about 55 min per seed |
| `5_predictor.sh` | the world model's data and training (120,000 steps) | CPU, GPU | about 70 min per seed |
| `6_evaluate.sh` | every measurement | GPU | about 250 runs; hours |
| `read.py` | tables from `6_evaluate.sh` | CPU | seconds |

Settings (`ROOT`, `DEV`, `SEEDS`, `STAGE1`) are environment variables,
explained at the top of `lib.sh` and of the script that uses them.
`language_samples.md` explains the language layer's sampling flags and
`stack_goal.md` how the chooser scores a stack.

`tests/test_recipe.py` holds each training command to the one its shipped
checkpoint recorded, and every command to its program's flags.

## The shipped models

| model | seed | checkpoint | chosen by |
|---|---|---|---|
| policy `stku100_s0` | 0 of 3 | `runs/r9u/pol/stk100_s0/train/ckpt_100000.pt` | median seed on trained pairings |
| language layer `r9t_lang_s2` | 2 of 3 | `runs/r9t/lang_s2/ckpt.pt` | the only seed meeting every bar set beforehand |
| world model `r9t_slots_s0` | 0 of 2 | `runs/r9t/wm/slots_s0/ckpt.pt` | seed 0 |

They are kept, at those paths, in the dataset `toywm_essentials:v0` and in
`runs/_essentials/` (not in git; `RESULTS.md` has the hashes).

## World versions

Not everything the shipped models saw was made under today's world (v6, in
which a block has a flat top):

- Stage 1 and its near-miss sets were made under world v5 (commit a707f18),
  which had no "on the other object" destination. `scripts/grow_dest_emb.py`
  added that row to the stage-1 checkpoint before stage 2. Run from scratch
  today, stage 1 already has the row, so the step is not part of the scripts.
- Replayed under v6, 3 to 4% of the placement, take-over and pedestal
  episodes changed, so those sets were collected again; the near-miss sets
  were identical and kept (one episode of seed 2's near-miss take-over set differed and
  was dropped).
- To repeat stage 2 exactly, start it from the kept checkpoints:
  `STAGE1=runs/_essentials/runs/r9t/init/base_s%s_grown.pt`.

The shipped predictor's stacking episodes were driven by an earlier stage 2
(40,000 steps, no unstacking set); `5_predictor.sh` trains that one too. In
the evaluation, the `branch` set was built on an earlier policy's episodes; it
feeds the evaluator's action-following figures, which the page does not quote.

The chains that ran this on rented GPUs (queues, retries, pre-registered bars
and readers) are at tag `wm-v2` in `research/artifacts/`. The scripts here
replace them; run end to end they have only been exercised at toy scale.
