# R9 #44 box session: operator note (sync, start, watch, pull, read)

Chain: `research/artifacts/r9t_chain.sh` (queue and helpers: `research/artifacts/r9t_jobs.py`,
which imports the queue, the flag preflight, the manifest and verify from `r9m_jobs.py`).
Reader: `research/artifacts/r9t_read.py` (committed before any data; tests
`tests/test_r9t_read.py`). Box: `toywm-r9t`, `gpu_8x_a100` (40 GB cards, 124 vCPU), repo at
`/home/ubuntu/toy-wm`, system `python3`. Paths are relative to the repo root (`cd ~/dev/toy-wm`
on the VM). Output root on the box and locally: `runs/r9t`.

The session (#44 "Policy", nothing else): six fine-tunes, `stk40_s0..2` (40,000 steps) and
`stk100_s0..2` (100,000 steps), each r9p's FT-PED job with the grown init
(`runs/r9t/init/base_s<k>_grown.pt`), the v6 training sets and the four stack sets; fifteen
censuses per arm (held-out, near-miss, disturbed, arranged `onped`, `ontile`, `parked`, `top`,
`under`, `occupied`, `wall`; on the stack suite `stack`, `stack_dist`, `stack_arr_parked`,
`stack_arr_wall`, `stack_arr_onped`): 6 trainings + 90 censuses = 96 jobs. The controls
(`ft_ped_s0..2`, ten censuses each under world v6) are a separate run already on the box, writing
`runs/r9t/census_ctl/ft_ped_s<k>/<census>/`; this chain never touches them (the queue may remove
partial outputs only under `runs/r9t/pol`, `runs/r9t/census` and its own state).

## 0. One persistent ssh connection

```bash
IP=<box ip>; B=ubuntu@$IP
CM="-i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-r9t -o ControlPersist=180m"
until ssh $CM $B true; do sleep 10; done
```

## 1. What must be on the box before the start

| path | episodes / size | used by | record checked in stage a |
|---|---|---|---|
| repo code + `.git` (no `runs/`, `web/`, `.venv/`) | ~55 MB | everything; trainers call `git rev-parse` | the commit the dry run passed on |
| `suites/` | held-out 1,080, recovery 218, stack 600 scenes | censuses, trainer dev suite | scene counts |
| `runs/r9t/corpus_f5` | 3,000 (~85 MB) | `--demos` | argv `--task commanded`, `demos/r8/f5`, `--bands trained`, `teacher:auto4_v2`, `--action-noise 0.0`; current constants |
| `runs/r8p4/corpus_f5rec` | 600 (17 MB) | train-only | argv `commanded_rec`, `demos/r8/f5rec`, ...; v5 constants allowed (replay identical) |
| `runs/r9t/tko_s0..2` | 600 each | train-only, per seed | argv `r8pert/tko`, `teacher:auto4_v2`, r9m's disturbance flags; takeover lo 20 hi 100, driver `.../runs/r9t/init/base_s<k>_grown.pt`; current constants |
| `runs/r9t/rtk_s0..2` | 600, 600, 599 | train-only, per seed | argv `commanded_rec`, `r8pert/rtk`, ...; takeover lo 10 hi 60, driver `.../runs/r8p4/wide/base_s<k>/ckpt_274000.pt`; v5 constants allowed |
| `runs/r9t/set_onped` | 400, all successes | train-only | argv `r9o_onped`, `teacher:auto4_v3`, `--arrange onped`, `--bands trained`; current constants |
| `runs/r9t/set_stack` | 1,200, all successes | train-only | argv `--mode demos`, `--task commanded`, `demos/r9t/stack`, `--bands stack`, `teacher:auto4_v3`, `--action-noise 0.0`; every episode a stack instruction (band `<colour>-obj`); no arrangement, disturbance or takeover; current constants |
| `runs/r9t/set_stack_parked`, `_wall`, `_onped` | 134, 133, 133, all successes | train-only | as `set_stack`, namespace `demos/r9t/stack_<kind>` and `--arrange <kind>` (recorded arrangement exactly that kind) |
| `runs/r9t/init/base_s{0,1,2}_grown.pt` | 15 MB each | `--init-ckpt` | `grown_from`: `base_s<k>/ckpt_274000.pt`, step 274,000, 7 rows |

The v6 re-collection of `corpus_f5`, `tko_s<k>`, `rtk_s<k>` and `set_onped` and the collection of
the four stack sets are a pre-step outside this chain (and the 20 + 20 eyes on each new set before
the start). Stage a refuses any count, argv element, takeover driver, constants hash, stack-set
record or init record other than the table's, the suites' scene counts, and free disk; the
preflight diffs every command's flags against `--help` and checks every input path. Data from
the VM if it was made there (`-R` keeps the paths):

```bash
rsync -az -e "ssh $CM" --exclude /.venv/ --exclude /runs/ --exclude /web/ --exclude /.env \
  --exclude __pycache__/ --exclude .pytest_cache/ --exclude /.claude/worktrees/ ./ $B:toy-wm/
rsync -azR -e "ssh $CM" runs/r9t/corpus_f5 runs/r8p4/corpus_f5rec \
  runs/r9t/tko_s0 runs/r9t/tko_s1 runs/r9t/tko_s2 runs/r9t/rtk_s0 runs/r9t/rtk_s1 runs/r9t/rtk_s2 \
  runs/r9t/set_onped runs/r9t/set_stack runs/r9t/set_stack_parked runs/r9t/set_stack_wall runs/r9t/set_stack_onped \
  runs/r9t/init/base_s0_grown.pt runs/r9t/init/base_s1_grown.pt runs/r9t/init/base_s2_grown.pt $B:toy-wm/
```

Never rsync the chain script again once it is running.

## 2. Start (detached; the chain runs entirely on the box)

Layout (`GPUS=8 LANES=1`, the plan's own print in `runs/r9t/state/logs/a_plan.log`):

```
plan: 96 jobs {'d_train': 6, 'e_census': 90}
  lane 0-2 (cards 0-2): stk40_s0, stk40_s1, stk40_s2, then censuses
  lane 3-5 (cards 3-5): stk100_s0, stk100_s1, stk100_s2, then censuses
  lane 6-7 (cards 6-7): censuses from the start (none are ready until a training ends)
```

`CARD_SLOTS=15 MAX_ANY=96 HOST_SLOTS=2 MAX_PROCS=110` (r9p's 8-card values): stk40's 45
censuses can all run at once on cards 0-2, 6, 7 (75 slots) beside the three stk100 trainings
(~48 processes); after stk100, its 45 censuses on all 8 cards (the queue fills the card with
the most free slots first, so ~6 per card), plus any of stk40's still running; below 124 vCPU. If the controls' run is still going at the start, its census processes
share the CPUs: check `uptime` and `pgrep -fc '[c]ollect --mode suite'` first; the first 23 min
of this chain run only the six trainings, so overlap with a control run that is nearly done is
harmless.

```bash
ssh -n $CM $B "cd ~/toy-wm && (nohup bash research/artifacts/r9t_chain.sh \
  ROOT=/home/ubuntu/toy-wm PY=python3 OUT=runs/r9t SEEDS=0,1,2 \
  GPUS=8 LANES=1 DEVICE_KIND=cuda STEPS_STK40=40000 STEPS_STK100=100000 DATA_ROOT=runs/r9t \
  CENSUS_LIMIT=all DRY_SUBSET=0 \
  CARD_SLOTS=15 MAX_ANY=96 HOST_SLOTS=2 MAX_PROCS=110 MIN_FREE_GB=20 POLL_S=10 \
  < /dev/null > ~/r9t_chain.nohup 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
```

A restart is the same command (finished jobs skip on their done files: a training's final
`ckpt_040000.pt` / `ckpt_100000.pt`, a census's `index.json`; partial outputs under
`runs/r9t/pol` and `runs/r9t/census` are deleted and re-run; a changed config is refused: move
`runs/r9t/state/config.txt` aside consciously to change one). To stop: kill the queue by PID,
alone: `ssh $CM $B 'kill $(cat ~/toy-wm/runs/r9t/state/queue.pid)'` (it terminates its jobs; the
chain then writes the manifest and `R9T_FAILED`).

## 3. Watch (read-only)

```bash
ssh $CM $B 'tail -n 30 ~/toy-wm/runs/r9t/state/status.txt; cat ~/toy-wm/runs/r9t/state/progress.txt'
ssh $CM $B 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; uptime'
```

Terminal line of `status.txt`: `R9T_DONE` (and `runs/r9t/state/CHAIN_DONE` exists) or
`R9T_FAILED <what>`; the queue's own last line is `R9T_QUEUE_DONE` / `R9T_QUEUE_FAILED <...>`.
First check after start: `STAGE a_checks done plan: 96 jobs {'d_train': 6, 'e_census': 90}`,
`a_check.log` ends `CHECK_OK`, `a_preflight.log` ends `PATHS_OK`. Load shape: 0-23 min six cards
busy, two idle, ~6 processes; 23-56 min three trainings and up to 45 censuses; after 56 min up
to 90 censuses, CPU near the process count. Hourly direct audits per RUNBOOK (mtimes, `ps`,
both-direction load).

## 4. Pull, verify, read

Censuses come back whole (the reader's onped split reads `priv_state` from the onped episodes;
the eyes need episodes). Estimated: censuses ~4.5 GB (per arm r9p's ten ~290 MB plus the five
stack censuses ~150 MB), checkpoints 6 x ~44 MB.

```bash
rsync -az -e "ssh $CM" $B:toy-wm/runs/r9t/ runs/r9t/
uv run python research/artifacts/r9t_jobs.py verify --manifest runs/r9t/state/MANIFEST.json --map '' --skip ''
# the first arm while the second still runs (stk40's censuses end ~35 min before stk100's):
uv run python research/artifacts/r9t_read.py --root runs/r9t --ctl-root runs/r9t/census_ctl \
  --arms stk40 --out runs/r9t/read_stk40.json --expect registered
# both arms (the adoption line is final only here, unless stk40 meets both bars):
uv run python research/artifacts/r9t_read.py --root runs/r9t --ctl-root runs/r9t/census_ctl \
  --arms stk40,stk100 --out runs/r9t/read.json --expect registered
```

The verify line must read `verified N/N files (0 skipped, 0 bad)` before teardown (every `.pt`
and `.json` under `runs/r9t/pol`, `runs/r9t/census`, `runs/r9t/state`; the controls are checked
by their own run's manifest). For an early read, pull only `runs/r9t/census/stk40_s*` and
`runs/r9t/census_ctl` (no manifest yet; verify after the chain's end). The reader refuses a
missing census, a wrong scene count (held-out 1,080, near-miss 218, disturbed 1,080, onped 720,
ontile 705, parked 797, top 1,080, under 1,080, occupied 785, wall 606; stack 600, stack_dist
600, stack_arr_parked 542, stack_arr_wall 348, stack_arr_onped 600), a census whose recorded
suite / arrangement / disturbance is not its name's, censuses of different worlds, or an arm and
a control (or two seeds) on different scenes.

## 5. Time and cost (basis: r9m's 8-card session as r9p_sync section 5 gives it)

Measured on this box type (124 vCPU, ~110 processes at once): this recipe's training 20.0-22.5
min alone on a card for 40,000 steps, so 100,000 steps ~50-56 min; censuses side by side:
held-out 20-28 min, near-miss 5.5-5.8, disturbed 25-33, top 21-34, under 29-33, occupied 26-28,
wall 15-20; onped / ontile / parked ~28 / 20 / 19 (scaled by episode steps). Stack censuses not
measured: 600 scenes, carries onto a base, guessed at ~0.6-0.8 of held-out's minutes (~15-22),
the arranged ones by their scene counts.

| phase | minutes from start |
|---|---|
| stage a, sync of state | 0-1 |
| stk40 trainings (cards 0-2) | 1-23 |
| stk40's 45 censuses (cards 0-2, 6, 7), longest ~34 min | 23-~58 |
| stk100 trainings (cards 3-5) | 1-~56 |
| stk100's 45 censuses (all cards), longest ~34 min | ~56-~92 |
| manifest | ~92-93 |

Chain ~1.5 h (allow 1.75 h if the stack censuses run long); box time with ~10 min sync and
~5-10 min pull/verify ~1.8-2.0 h, **~$29-32 at $15.92/h** (read again at launch). Within #44's
plan of 6.5 box hours; the stk40 read can start ~1 h after the chain's start.

## 6. Dry run (VM CPU, how this chain was proven)

Tiny stand-ins collected the same way under `runs/r9t_dry/data` (30 episodes each: `corpus_f5`,
`set_onped`, `tko_s<k>` with the grown driver, the four stack sets with `--bands stack`;
`rtk_s<k>` as `filter_episodes.py --exclude-from` copies of the r8p4 sets keeping 30), the
controls' ten censuses run with grown copies of `ft_ped_s<k>` on the same first-8 suites under
`runs/r9t_dry/ctl/census_ctl`, then:

```bash
bash research/artifacts/r9t_chain.sh ROOT=$PWD PY=$PWD/.venv/bin/python OUT=runs/r9t_dry SEEDS=0,1,2 \
  GPUS=8 LANES=1 DEVICE_KIND=cpu STEPS_STK40=20 STEPS_STK100=30 DATA_ROOT=runs/r9t_dry/data \
  CENSUS_LIMIT=8 DRY_SUBSET=30 CARD_SLOTS=2 MAX_ANY=6 HOST_SLOTS=2 MAX_PROCS=8 MIN_FREE_GB=5 POLL_S=2
uv run python research/artifacts/r9t_read.py --root runs/r9t_dry --ctl-root runs/r9t_dry/ctl/census_ctl \
  --arms stk40,stk100 --out runs/r9t_dry/ctl/read.json --expect runs/r9t_dry/ctl/expect_first8.json
```

`DRY_SUBSET` must exceed the trainer's 20 validation episodes (the dry copies of `corpus_f5`
supply them), so every stand-in needs at least that many episodes.
