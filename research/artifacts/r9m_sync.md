# R9 #28 box session: operator note (sync, start, watch, pull)

Chain: `research/artifacts/r9m_chain.sh` (queue and helpers: `research/artifacts/r9m_jobs.py`).
Box: one `gpu_8x_a100` (40 GB cards). Repo on the box: `/home/ubuntu/toy-wm`, system `python3`.
This repo has no `scripts/cloud.py`; the commands below are the whole sync. All paths are
relative to the repo root on the VM (`cd ~/dev/toy-wm` first).

## 0. One persistent ssh connection (RUNBOOK: fresh boxes get MaxStartups-throttled)

```bash
IP=<box ip>; B=ubuntu@$IP
CM="-i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-r9m -o ControlPersist=120m"
until ssh $CM $B true; do sleep 10; done      # retry until the first connection lands
```

## 1. What must be on the box before the start (sizes from `du -sh`, 2026-11-19)

| path | size | used by |
|---|---|---|
| repo code + `.git` (no `runs/`, `web/`, `.venv/`) | ~50 MB (`.git` 45 MB) | everything; trainers call `git rev-parse` |
| `runs/r8p4/corpus_f5` | 84 M | policy `--demos`; corpus D (`@1500`) |
| `runs/r8p4/corpus_f5rec` | 17 M | policy; corpus D |
| `runs/r8p4/tko_s0`, `tko_s1`, `tko_s2` | 12 M, 12 M, 13 M | policy (per seed); corpus D (`tko_s0`) |
| `runs/r8p4/rtk_s0`, `rtk_s1`, `rtk_s2` | 9.3 M each | policy (per seed); corpus D (`rtk_s0`) |
| `runs/r8p4/wide/base_s{0,1,2}/ckpt_274000.pt` | 15 M each | policy `--init-ckpt` |
| `runs/r8p4/wide/take_s{0,1,2}/train/ckpt_040000.pt` | 15 M each | controls' censuses; chooser policy (`take_s0`) |
| `runs/r8p4/wide/take_s0/heldout_f5` | 32 M | WM eval set `pol` (and `eval_disp`) |
| `runs/r8p4/wide/take_s0/pert_f5_both` | 43 M | WM eval set `pert` |
| `runs/r9/cov`, `play_a`, `play_b` | 53 M, 70 M, 42 M | corpus D |
| `runs/r9/arr` (nine sets) | 88 M | corpus D and FT-CALM (`*_calm`); FT-ALL via `arr_use` (built on the box) |
| `runs/r9/arr0/s0_wall`, `s0_top`, `s0_under`, `s0_occupied` | 20 M, 46 M, 42 M, 25 M | E-arr (first 200 by file name, built on the box) |
| `runs/r9/e_teach`, `e_play`, `e_branch` | 30 M, 21 M, 1.9 M | WM evaluation |

Total data ≈ 0.85 GB. `suites/` and `research/artifacts/r9k_gates.json` travel with the code.
`runs/r9/arr_use` is NOT synced: the queue builds it on the box from `runs/r9/arr` + the gate
file in seconds (the VM copy, made by the same script, has the same counts: 294 / 166 / 169 /
180 / 581 successes, which stage a checks if it finds the sets present).

```bash
# code (ships .git; skips runs/, web/ (1.4 GB of web build), .venv/, .env, caches)
rsync -az -e "ssh $CM" --exclude /.venv/ --exclude /runs/ --exclude /web/ --exclude /.env \
  --exclude __pycache__/ --exclude .pytest_cache/ --exclude /.claude/worktrees/ ./ $B:toy-wm/
# data: -R keeps the runs/... paths under toy-wm/
rsync -azR -e "ssh $CM" \
  runs/r8p4/corpus_f5 runs/r8p4/corpus_f5rec \
  runs/r8p4/tko_s0 runs/r8p4/tko_s1 runs/r8p4/tko_s2 runs/r8p4/rtk_s0 runs/r8p4/rtk_s1 runs/r8p4/rtk_s2 \
  runs/r8p4/wide/base_s0/ckpt_274000.pt runs/r8p4/wide/base_s1/ckpt_274000.pt runs/r8p4/wide/base_s2/ckpt_274000.pt \
  runs/r8p4/wide/take_s0/train/ckpt_040000.pt runs/r8p4/wide/take_s1/train/ckpt_040000.pt runs/r8p4/wide/take_s2/train/ckpt_040000.pt \
  runs/r8p4/wide/take_s0/heldout_f5 runs/r8p4/wide/take_s0/pert_f5_both \
  runs/r9/cov runs/r9/play_a runs/r9/play_b runs/r9/arr \
  runs/r9/arr0/s0_wall runs/r9/arr0/s0_top runs/r9/arr0/s0_under runs/r9/arr0/s0_occupied \
  runs/r9/e_teach runs/r9/e_play runs/r9/e_branch \
  $B:toy-wm/
```

Before the start, on the box: the code must be the commit the dry run passed on, with the other
agent's `slots` / `--compile` / `--tf32` / `wm:` work committed (`git -C toy-wm log --oneline -1`).
Never rsync the chain script again once it is running.

## 2. Start (detached; the chain runs entirely on the box)

`COMPILE` / `TF32` are not pinned by #28: give the values the slots trainer was validated with
(the oracle runs of #15 used `reduce-overhead` / `on`); all three WM arms get the same.
`PACE_MAX_H` kills a WM training whose second logged window (steps/s; the first carries
compile warm-up) projects past that many hours
(step 1c's `step_wide`: 120k steps in 4,711 s ≈ 1.3 h without compile or TF32).

```bash
ssh -n $CM $B "cd ~/toy-wm && (nohup bash research/artifacts/r9m_chain.sh \
  ROOT=/home/ubuntu/toy-wm PY=python3 OUT=runs/r9m ARR_USE=runs/r9/arr_use \
  DEVICES=cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7 \
  WM_STEPS=120000 WM_BATCH=64 WM_LOG_EVERY=2000 POL_STEPS=40000 PLAY_EPS=150 EARR_N=200 \
  CENSUS_LIMIT=all CHOOSER_LIMIT=all CHOOSER_PARTS=8 WM_EVAL_MAX=0 DRY_SUBSET=0 \
  COMPILE=<c> TF32=<t> MAX_GB=34 PACE_MAX_H=2.5 \
  CARD_SLOTS=12 MAX_ANY=96 HOST_SLOTS=8 MAX_PROCS=110 EVAL_WEIGHT=4 MIN_FREE_GB=50 POLL_S=10 \
  < /dev/null > ~/r9m_chain.nohup 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
```

`MAX_PROCS=110` assumes the type's 124 vCPUs (read it from `nproc --all`, which the chain
records on its first status line; lower MAX_PROCS / MAX_ANY if the box has fewer).
A restart is the same command (finished jobs skip; partial outputs under `runs/r9m` and
`runs/r9/arr_use` are deleted and re-run; a changed config is refused: to change one, move
`runs/r9m/state/config.txt` aside consciously). To stop: kill the queue by PID, alone:
`ssh $CM $B 'kill $(cat ~/toy-wm/runs/r9m/state/queue.pid)'` (it terminates its jobs).

## 3. Watch (read-only)

```bash
ssh $CM $B 'tail -n 30 ~/toy-wm/runs/r9m/state/status.txt; cat ~/toy-wm/runs/r9m/state/progress.txt'
ssh $CM $B 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; uptime'
```

Terminal line of `status.txt`: `R9M_DONE` (and `runs/r9m/state/CHAIN_DONE` exists) or
`R9M_FAILED <what>`. Per-job lines: `START` / `FINISH <min>` / `FAIL rc=...` / `BLOCKED (needs ...)`
/ `PACE` / `KILL ... slow`; stage lines `STAGE <b..g> done n/n`. Each job's log:
`runs/r9m/state/logs/<job>.log`. First check after start: `STAGE a_checks done`, then corpus D's
size in `runs/r9m/state/logs/corpus_d.log` (expected 7,900 episodes, 648,765 frames, 31.96 GB,
no fallback). Hourly direct audits per RUNBOOK (mtimes, `ps`, both-direction load).

## 4. Pull (everything under `runs/r9m`; expected ~2-3 GB)

Census dirs are small (the R8 census of record: held-out 32 MB, near-miss 6 MB, disturbed
43 MB with frames), so all 49 come back whole: the sheets of #28 (20 episodes per arm per
arranged census) need their episode files. Estimated sizes: censuses ~1.7 GB, policy
checkpoints 4 arms x 3 x 15 MB, WM checkpoints and evals ~0.1 GB, chooser parts ~0.3 GB,
play_arr ~40 MB, e_arr ~30 MB.

```bash
rsync -az -e "ssh $CM" $B:toy-wm/runs/r9m/ runs/r9m/
# the box's arr_use: index.json only (episode files are hard links of runs/r9/arr)
rsync -az -e "ssh $CM" --include='*/' --include='index.json' --exclude='*' \
  $B:toy-wm/runs/r9/arr_use/ runs/r9m/arr_use_box/
uv run python research/artifacts/r9m_jobs.py verify --manifest runs/r9m/state/MANIFEST.json \
  --map runs/r9/arr_use=runs/r9m/arr_use_box --skip ''
```

The verify line must read `verified N/N files (0 skipped, 0 bad)` before teardown (it hashes
every `.pt` and `.json` the box's manifest lists: everything under `runs/r9m` and the
`index.json` files of `runs/r9/arr_use`). If space were a problem, the fallback is every census's `index.json` plus the episode
files of the arranged censuses' first 20 rows; at the sizes above it is not needed.
