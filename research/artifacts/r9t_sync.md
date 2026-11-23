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
  --arms stk40 --out runs/r9t/read_stk40.json --bars 44 --expect registered
# both arms (the adoption line is final only here, unless stk40 meets both bars):
uv run python research/artifacts/r9t_read.py --root runs/r9t --ctl-root runs/r9t/census_ctl \
  --arms stk40,stk100 --out runs/r9t/read.json --bars 44 --expect registered
# #48 (every read from stk100 on): the corrected per-seed level, the unstacking bar, the shipped
# seed; one arm of a root at a time; the adoption line across roots is drawn outside the reader
uv run python research/artifacts/r9t_read.py --root runs/r9t --ctl-root runs/r9t/census_ctl \
  --arms stk100 --out runs/r9t/read_stk100.json --bars 48 --expect registered
uv run python research/artifacts/r9t_read.py --root runs/r9u --ctl-root runs/r9t/census_ctl \
  --arms stk40 --out runs/r9u/read_stk40.json --bars 48 --expect registered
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
  --arms stk40,stk100 --out runs/r9t_dry/ctl/read.json --bars 48 --expect runs/r9t_dry/ctl/expect_first8.json
```

`DRY_SUBSET` must exceed the trainer's 20 validation episodes (the dry copies of `corpus_f5`
supply them), so every stand-in needs at least that many episodes.

## 7. Chain A: the language layer (`r9t_lang_chain.sh`, jobs `r9t_lang_jobs.py`)

Three trainings, seeds 0-2: R8 Phase 4's `lang_train` command (`r8_p4_jobs.py`) on the corpora of
#46 (`--corpus` `runs/r9t/corpus_f5`, `runs/r8p4/corpus_f5rec`,
`runs/r9t/lang/{corpus_f5x2,nt_f5,nt_f5rec,nt_f5x2}`, `runs/r9t/{tko,rtk}_s0..2`,
`runs/r9t/set_stack{,_parked,_wall,_onped}`, `runs/r9t/lang/stack_x2`; `--eval-corpus`
`runs/r9t/lang/{dev_f5,dev_f5x2,dev_stack,dev_stack_x2}`) with the grammar note's TRAIN values
(`--grounding-stack-permille 250 --grounding-refusal-permille 250 --done-stack-permille 200
--whatnow-stack-permille 250 --whatnow-stack-two-permille 300 --question-new-permille 300
--question-stacked-permille 250`); all else R8 (40,000 steps, batch 64, lr 5e-4, R8's mix and
sampling flags, two-clause 500, eval every 2,000 on 1,024, bf16 on cuda). Outputs
`runs/r9t/lang_s<k>/` (`ckpt.pt`, done marker `TRAIN_DONE` written by the `mark` wrapper only
after a clean exit, R8's convention); state `runs/r9t/state_lang`; sentinel `R9TL_DONE` /
`R9TL_FAILED <what>`.

Stage a checks every corpus: counts (lang sets: corpus_f5x2 2,400, nt_f5 800, nt_f5rec 160,
nt_f5x2 600, stack_x2 800, dev_f5 144, dev_f5x2 144, dev_stack 200, dev_stack_x2 100; the
session-1 sets as in section 1), recorded argv elements (R8's commands; the stack sets'
`--bands stack`, namespaces, teachers), current constants hash (v5 only for `corpus_f5rec`,
`rtk_s<k>`), stack episodes all stack instructions. Inputs must exist: wait for `LSETS_DONE` in
`runs/r9t/lang/sets_status.txt` before the start.

`CARDS` = the cuda indices to use (seed k on the k-th listed card; R8: one training ~51 min on a
card for 40,000 steps, four validation sets now instead of two). Beside session 1 (stk100 on
cards 3-5 to ~19:10Z, censuses light), e.g. `CARDS=0,1,2`:

```bash
ssh -n $CM $B "cd ~/toy-wm && (nohup bash research/artifacts/r9t_lang_chain.sh \
  ROOT=/home/ubuntu/toy-wm PY=python3 OUT=runs/r9t SEEDS=0,1,2 CARDS=0,1,2 DEVICE_KIND=cuda \
  LANG_STEPS=40000 DATA_ROOT=runs/r9t DRY_SUBSET=0 HOST_SLOTS=2 MAX_PROCS=8 MIN_FREE_GB=20 POLL_S=10 \
  < /dev/null > ~/r9t_lang_chain.nohup 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
ssh $CM $B 'tail -n 8 ~/toy-wm/runs/r9t/state_lang/status.txt; cat ~/toy-wm/runs/r9t/state_lang/progress.txt'
```

First line after start: `STAGE a_checks done plan: 3 jobs {'d_train': 3}`. Each trainer uses 8
data workers + 8 load workers (R8's), so ~50 processes in all beside session 1's censuses: check
`uptime` at the first audit. Time ~55-60 min on free cards (slower if a card is shared with a
training). Pull `runs/r9t/lang_s*` and `runs/r9t/state_lang`; verify with
`r9t_lang_jobs.py verify --manifest runs/r9t/state_lang/MANIFEST.json --map '' --skip ''`.

Dry run (VM CPU; stand-ins `runs/r9t_dry/data/lang/*`, 14 episodes each, the dev censuses whole):
`bash research/artifacts/r9t_lang_chain.sh ROOT=$PWD PY=$PWD/.venv/bin/python OUT=runs/r9t_dry
SEEDS=0,1,2 CARDS=0,1,2 DEVICE_KIND=cpu LANG_STEPS=20 DATA_ROOT=runs/r9t_dry/data DRY_SUBSET=12
HOST_SLOTS=4 MAX_PROCS=8 MIN_FREE_GB=5 POLL_S=2`.

## 8. Chain B: the slot predictor (`r9t_wm_chain.sh`) — corpus D's sources (interim note)

Corpus D of record (`runs/r9m/state/corpus_d.json`: 15 sources, 7,900 episodes, 648,765 frames,
31.96 GB on the card of a 34 GB limit, no fallback applied, no filtering: the `arr_use`
exclusions of #24 fed FT-ALL's policy training, not corpus D). Recorded commands
(`index.json` `argv`) and what B does with each:

| source of record | episodes | recorded command (collect `--mode demos --action-noise 0.0 --task commanded --bands trained` unless said) | driver | under v6 |
|---|---|---|---|---|
| `runs/r8p4/corpus_f5@1500` | first 1,500 | `--episodes 3000 demos/r8/f5 teacher:auto4_v2` | teacher | first 1,500 of `runs/r9t/corpus_f5` (session 1's v6 re-collection, same command) |
| `runs/r9/cov` | 1,500 | `demos/r9/cov teacher:auto4_v2 --perturb-bursts 4 --perturb-len 6 --perturb-motion 1.0 --perturb-grip-prob 0.5 --perturb-window 60` | teacher | collect again, same argv |
| `runs/r8p4/corpus_f5rec` | 600 | `--task commanded_rec demos/r8/f5rec teacher:auto4_v2` | teacher | reused (replay under v6 identical) |
| `runs/r8p4/tko_s0` | 600 | `r8pert/tko teacher:auto4_v2 --takeover-driver ckpt:base_s0 (stage 1) lo 20 hi 100` + shake 3/16/60 + bursts | **policy: stage-1 base_s0** | `runs/r9t/tko_s0` (session 1's re-collection with `runs/r9t/init/base_s0_grown.pt`) |
| `runs/r8p4/rtk_s0` | 600 | `--task commanded_rec r8pert/rtk teacher:auto4_v2 --takeover-driver ckpt:base_s0 lo 10 hi 60` | **policy: stage-1 base_s0** | `runs/r9t/rtk_s0` (the r8p4 set, identical under v6) |
| `runs/r9/play_a` | 1,000 | `demos/r9/play_a play:v1 --shake-count 2 --shake-speed 16 --shake-window 150` | scripted play | collect again |
| `runs/r9/play_b` | 600 | `demos/r9/play_b play:v1 --takeover-driver teacher:auto4_v2 lo 5 hi 45` | teacher | collect again |
| `runs/r9/arr/{wall,top,under,occupied}_calm` | 300, 200, 200, 200 | `r9arr/<kind>_calm teacher:carry4_v2 --arrange <kind>` | teacher | collect again |
| `runs/r9m/play_arr_{wall,top,under,occupied}` | 150 each | `demos/r9/play_arr_<kind> play:v1 --shake-count 2 --shake-speed 16 --shake-window 150 --arrange <kind>` | scripted play | collect again |

Policy drivers: only `tko_s0` and `rtk_s0`, both the stage-1 checkpoint `base_s0`, whose grown
copy exists (`runs/r9t/init/base_s0_grown.pt`). No `p4_take` or `ft_ped` driver appears in
corpus D, so nothing has to be grown. Collected again by B: 11 sets (`cov`, `play_a`, `play_b`,
four `*_calm`, four `play_arr_*`), 4,700 episodes, all teacher or scripted (CPU jobs); the other
four sources are session 1's v6 sets. Plus (#46) the four teacher stack sets and 800 stack
episodes by `stk40_s0`. Corpus D's policy-driven episodes are the two takeover sets, one with
disturbance (shake 3/16/60 + bursts) and one without; B follows that half-and-half and the
brief's wording: 400 plain (`--seed-namespace r9t/wm/stack_pol`) and 400 with r9m's play-style
shake (`--shake-count 2 --shake-speed 16 --shake-window 150`, namespace
`r9t/wm/stack_pol_shake`), both `--bands stack --policy ckpt:runs/r9t/pol/stk40_s0/train/ckpt_040000.pt`.
**Size: decided in #47.** `MAX_GB=34` on a 40 GB card. Pinned corpus: `runs/r9t/corpus_f5@1000`,
`cov@750` (#28's fallback from the start), the other corpus-D sources whole, `set_stack@800`,
the three arranged stack sets whole, the policy's stack episodes 200 plain + 200 shaken. If still
above 34 GB, the corpus step applies `play_a@750`, then `play_a@500`, then `set_stack@600`, one
at a time until it fits, records them in `runs/r9t/state_wm/corpus_d.json`
(`reductions_applied`) and refuses if all three are not enough (logic checked on the VM with the
v5 sources as size proxies: 30.1 GB before the stack additions; limits 30 / 27 / 26 GB applied
one, two, three reductions). Estimate with the stack additions: ~32-33 GB, likely no reduction.

### Chain B start

Jobs: 13 collections (host CPU, start at once: the eleven corpus-D sources with their recorded
commands, embedded in `r9t_wm_jobs.py` and checked equal to the records on the VM; `stack_pol`
and `stack_pol_shake`, 200 each, on `COLLECT_DEVICE`), the corpus step, the start gate (a host job
polling `WAIT_FOR`), two trainings (r9m's `train_wm` command, `--variant slots`, 120,000 steps,
batch 64, lr 1e-4, warmup 500, `--compile reduce-overhead --tf32 on`, only `--demos` different;
seed 0 on the first of `CARDS`, seed 1 on the second; r9m's pace check kills a training projected
past `PACE_MAX_H`). The display read is in chain C (it needs the adopted arm). State
`runs/r9t/state_wm`, outputs `runs/r9t/wm/{src/*,slots_s0,slots_s1}`, sentinel `R9TW_DONE` /
`R9TW_FAILED <what>`.

```bash
ssh -n $CM $B "cd ~/toy-wm && (nohup bash research/artifacts/r9t_wm_chain.sh \
  ROOT=/home/ubuntu/toy-wm PY=python3 OUT=runs/r9t DATA_ROOT=runs/r9t CARDS=6,7 DEVICE_KIND=cuda \
  WAIT_FOR=runs/r9t/state/CHAIN_DONE STACK_POL_CKPT=runs/r9t/pol/stk40_s0/train/ckpt_040000.pt \
  COLLECT_DEVICE=cpu WM_STEPS=120000 WM_LOG_EVERY=2000 MAX_GB=34 PACE_MAX_H=2.5 \
  DRY_SUBSET=0 HOST_SLOTS=16 MAX_PROCS=24 MIN_FREE_GB=50 POLL_S=10 \
  < /dev/null > ~/r9t_wm_chain.nohup 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
ssh $CM $B 'tail -n 8 ~/toy-wm/runs/r9t/state_wm/status.txt; cat ~/toy-wm/runs/r9t/state_wm/progress.txt'
```

`CARDS` is chosen at launch (two cards free of session 1 and of chain A). `COLLECT_DEVICE=cpu`
keeps the 400 policy episodes off the cards session 1 still uses (~5 s per episode on one CPU
thread, so ~17 min per half); `cuda:N` is allowed. First line:
`STAGE a_checks done plan: 17 jobs {'b_collect': 13, 'c_corpus': 2, 'd_train': 2}`. Time: the
collections ~15-30 min (largest `cov` 1,500 and `play_a` 1,000 episodes, one process each), the
gate until session 1's `CHAIN_DONE`, then the trainings: r9m's `slots` took 64-66 min for 120,000
steps on a 40 GB A100 with `reduce-overhead` (its pace limit 2.5 h), so ~70 min here with a
slightly larger corpus. Pull `runs/r9t/wm` and `runs/r9t/state_wm`; verify with
`r9t_wm_jobs.py verify --manifest runs/r9t/state_wm/MANIFEST.json --map '' --skip ''`.

Dry run (VM CPU; WAIT_FOR an existing file, the dry stk40_s0 checkpoint):
`bash research/artifacts/r9t_wm_chain.sh ROOT=$PWD PY=$PWD/.venv/bin/python OUT=runs/r9t_dry
DATA_ROOT=runs/r9t_dry/data CARDS=0,1 DEVICE_KIND=cpu WAIT_FOR=runs/r9t_dry/state/CHAIN_DONE
STACK_POL_CKPT=runs/r9t_dry/pol/stk40_s0/train/ckpt_000020.pt COLLECT_DEVICE=cpu WM_STEPS=20
WM_LOG_EVERY=10 MAX_GB=34 PACE_MAX_H=100 DRY_SUBSET=12 HOST_SLOTS=6 MAX_PROCS=8 MIN_FREE_GB=5
POLL_S=2` -> `R9TW_DONE`.

## 9. Chain C: the reads that need the adopted arm (`r9t_fin_chain.sh`, jobs `r9t_fin_jobs.py`)

Keys `POL_ROOT` (the root holding the adopted arm's `pol/` and `census/`: `runs/r9t` or
`runs/r9u`, same layout and arm names), `ARM` (stk40 | stk100) with `ARM_STEPS` (40000 | 100000),
`POL_SEED` (the shipped policy seed, `r9t_read.py --bars 48`'s SHIPPED SEED line: the system runs
and the display read use it; the switch uses all three seeds), `LANG_SEED` (recorded),
`WM` (the switch's predictor; #38's test used `slots` seed 1) and `WM_ROOT` (both seeds for the
display read). `OUT` stays `runs/r9t` (language checkpoints, test sets, outputs `runs/r9t/fin`).
The predictor is AWAITED: a host job (`wait_wm`) polls until `train_done.json` exists in `WM`'s
run and in both `WM_ROOT/slots_s*` (wm.train writes it after `ckpt.pt`); only the `wm` switch parts
and the display jobs depend on it, so C can start the moment an arm is adopted. Jobs (247 with
`CHOOSER_PARTS=8`):
- `d_lang` (6): `toy_wm.lang.evaluate` per language seed, R8's `lang_eval` arguments (4,000 /
  8,000 / 3,000 / 3,000, seed 0, batch 256, max trace 120) with the grammar note's EVALUATE
  values, twice: existing strata (`--n-stack-* 0`) on `census/<ARM>_s0..2/{heldout,nearmiss}` +
  `lang/test_f5x2`; new strata (existing n's 0; 4,000 / 4,000 / 3,000 / 3,000 / 1,000) on
  `census/<ARM>_s0..2/stack` + `lang/test_stack_x2`. -> `fin/lang/lang_s<k>_{exist,new}.json`.
- `e_sys` (21): `toy_wm.lang.system` (r9r_sys.sh's command) with policy `<ARM>_s<POL_SEED>`, language
  seeds 0-2: sys2 on f5_heldout, f5_recovery, f5x2_heldout, f5_stack; sys2h on f5_heldout,
  f5_recovery, f5_stack. The instruction-id references are `<POL_ROOT>/census/<ARM>_s<POL_SEED>/
  {heldout,nearmiss,stack}` (same card arithmetic as these runs). -> `fin/sys/<arm>_l<k>_<suite>/`.
- `f_switch` (216): `r9h_chooser.py run`, K = 8, horizon 8, policies `<ARM>_s0..2`, arms k1 /
  wm (`wm:$WM`) / sim, sets dist (held-out suite, disturbed), top (held-out, stacked starts),
  stackdist (stack suite, disturbed), 8 scene ranges each. -> `fin/switch/s<k>/<set>_<arm>/p<i>/`.
- `g_disp` (3): E-arr (`filter_episodes --first 200` over `<POL_ROOT>/census/<ARM>_s<POL_SEED>/
  arr_{wall,top,under,occupied}`: the shipped policy's episodes, as #41 used the page's policy),
  then `toy_wm.wm.evaluate` (#41's arguments: branch `runs/r9/e_branch`, all
  episodes) on `pol:` held-out, `arr:` E-arr, `stack:` the stack census, for `slots_s0` and
  `slots_s1`. -> `fin/wm_disp/slots_s<k>/eval_disp/`.

Stage a checks: the arm's three checkpoints under `POL_ROOT`; its censuses held-out / near-miss /
stack / arr_wall / arr_top / arr_under / arr_occupied for seeds 0-2 with the registered scene
counts; `lang_s0..2/TRAIN_DONE`; `runs/r9/e_branch` (sync it: 1.9 MB); the predictor files are
listed as `ok` or `awaited` (not required);
`lang/test_f5x2` (432, teacher census of f5x2_heldout) and `lang/test_stack_x2` (300, `--bands
stack`, `r9t/lang_test/stack_x2`) with their records and the current constants hash.

```bash
rsync -azR -e "ssh $CM" runs/r9/e_branch $B:toy-wm/          # if not on the box yet
ssh -n $CM $B "cd ~/toy-wm && (nohup bash research/artifacts/r9t_fin_chain.sh \
  ROOT=/home/ubuntu/toy-wm PY=python3 OUT=runs/r9t POL_ROOT=runs/r9t ARM=stk100 ARM_STEPS=100000 \
  POL_SEED=<shipped seed> LANG_SEED=0 \
  WM=runs/r9t/wm/slots_s1/ckpt.pt WM_ROOT=runs/r9t/wm DATA_ROOT=runs/r9t EXPECT=registered \
  CARDS=0,1,2,3,4,5,6,7 DEVICE_KIND=cuda LANG_N=registered SYS_LIMIT=all CHOOSER_LIMIT=all \
  CHOOSER_PARTS=8 E_ARR_N=200 DRY_SUBSET=0 CARD_SLOTS=12 MAX_ANY=96 HOST_SLOTS=2 MAX_PROCS=110 \
  MIN_FREE_GB=20 POLL_S=10 < /dev/null > ~/r9t_fin_chain.nohup 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
ssh $CM $B 'tail -n 8 ~/toy-wm/runs/r9t/state_fin/status.txt; sed -n 1p ~/toy-wm/runs/r9t/state_fin/progress.txt'
```

First line: `STAGE a_checks done plan: 247 jobs {'c_gate': 1, 'd_lang': 6, 'e_sys': 21,
'f_switch': 216, 'g_disp': 3}`. Sentinel `R9TF_DONE` / `R9TF_FAILED <what>` in `runs/r9t/state_fin/status.txt`.
Time (r9m on this box: a 135-scene chooser part 3-4 min, about 90 at once; `toy_wm.lang.system`
70 min for 1,080 scenes on the VM CPU, faster on a card; #43's language evaluation 80 min on the
VM CPU per seed): about 1 h with all eight cards, the system runs being the longest. Pull
`runs/r9t/fin` and `runs/r9t/state_fin`, verify (`r9t_fin_jobs.py verify --manifest
runs/r9t/state_fin/MANIFEST.json --map '' --skip ''`), then read:

```bash
uv run python research/artifacts/r9t_read2.py lang   --root runs/r9t/fin --out runs/r9t/fin/read_lang.json
uv run python research/artifacts/r9t_read2.py switch --root runs/r9t/fin --out runs/r9t/fin/read_switch.json
uv run python research/artifacts/r9t_read2.py system --root runs/r9t/fin --tok-root <POL_ROOT>/census/<ARM>_s<POL_SEED> \
  --out runs/r9t/fin/read_system.json
uv run python research/artifacts/r9t_read2.py disp   --root runs/r9t/fin --out runs/r9t/fin/read_disp.json
```

Dry run (VM CPU, the dry arm's censuses and checkpoints, first-8 suites):
`bash research/artifacts/r9t_fin_chain.sh ROOT=$PWD PY=$PWD/.venv/bin/python OUT=runs/r9t_dry
POL_ROOT=runs/r9t_dry ARM=stk40 ARM_STEPS=20 POL_SEED=1 LANG_SEED=0
WM=runs/r9t_dry/wm_late/slots_s1/ckpt.pt WM_ROOT=runs/r9t_dry/wm_late DATA_ROOT=runs/r9t_dry/data
EXPECT=runs/r9t_dry/ctl/expect_first8.json CARDS=0,1 DEVICE_KIND=cpu LANG_N=8 SYS_LIMIT=2
CHOOSER_LIMIT=2 CHOOSER_PARTS=1 E_ARR_N=4 DRY_SUBSET=12 CARD_SLOTS=3 MAX_ANY=6 HOST_SLOTS=2
MAX_PROCS=8 MIN_FREE_GB=5 POLL_S=2`, with `wm_late` holding the checkpoints but not yet
`train_done.json` (copied in four minutes after the start: `wait_wm` then finished and only then
did the `wm` parts and the display jobs start; with the checkpoints hidden the preflight still
read `PATHS_OK`). The earlier full-size dry run (SYS_LIMIT=8, every read of `r9t_read2.py` on its
output) is the one before these keys.
