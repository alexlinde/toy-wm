# R9 #36 box session: operator note (sync, start, watch, pull)

Chain: `research/artifacts/r9p_chain.sh` (queue and helpers: `research/artifacts/r9p_jobs.py`,
which imports the queue, the flag preflight, the manifest and verify from `r9m_jobs.py`).
Reader: `research/artifacts/r9p_read.py` (committed before any data). Repo on the box:
`/home/ubuntu/toy-wm`, system `python3`. All paths are relative to the repo root on the VM
(`cd ~/dev/toy-wm` first). Output root on the box and locally: `runs/r9p`.

The session (#36, nothing else): six fine-tunes (`ft_ped_s0..2`: + `runs/r9o/set_onped`;
`ft_pt_s0..2`: + `set_onped` and `runs/r9/arr/top_calm`), each r9m's FT-CALM job with only the
added train-only sets different; ten censuses (held-out, near-miss, disturbed, arranged
`onped`, `ontile`, `parked`, `top`, `under`, `occupied`, `wall`) for the six arms and the three
`p4_take` controls: 6 trainings + 90 censuses = 96 jobs.

**Procedure of record since #36's box change (2026-11-20): three `gpu_1x_a100_sxm4` boxes, one
per seed, section 6.** Sections 0-5 are the one-box procedure (`SEEDS=0,1,2`); section 6 reuses
their pieces per box and says what differs.

## 0. One persistent ssh connection (RUNBOOK: fresh boxes get MaxStartups-throttled)

```bash
IP=<box ip>; B=ubuntu@$IP
CM="-i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-r9p -o ControlPersist=120m"
until ssh $CM $B true; do sleep 10; done      # retry until the first connection lands
```

## 1. What must be on the box before the start (sizes from `du -sh`, 2026-11-20)

| path | size | used by |
|---|---|---|
| repo code + `.git` (no `runs/`, `web/`, `.venv/`) | 53 MB (`.git` 47 MB) | everything; trainers call `git rev-parse` |
| `suites/` (travels with the code) | 1.3 MB | censuses (held-out 1,080, recovery 218), trainer dev suite |
| `runs/r8p4/corpus_f5` | 84 M | trainings `--demos` (3,000) |
| `runs/r8p4/corpus_f5rec` | 17 M | trainings, train-only (600) |
| `runs/r8p4/tko_s0`, `tko_s1`, `tko_s2` | 12 M, 12 M, 13 M | trainings, per seed (600 each) |
| `runs/r8p4/rtk_s0`, `rtk_s1`, `rtk_s2` | 9.3 M, 9.4 M, 9.3 M | trainings, per seed (600 each) |
| `runs/r9o/set_onped` | 16 M | FT-PED and FT-PT (400) |
| `runs/r9/arr/top_calm` | 5.2 M | FT-PT (200) |
| `runs/r8p4/wide/base_s{0,1,2}/ckpt_274000.pt` | 15 M each | trainings `--init-ckpt` |
| `runs/r8p4/wide/take_s{0,1,2}/train/ckpt_040000.pt` | 15 M each | the controls' censuses |

Data total 271 MB. Nothing is built on the box (no `arr_use`, no corpus D). Stage a checks every
episode count above (index rows = `.npz` files), that the two added sets carry #36's recorded
argv (`teacher:auto4_v3 --arrange onped`, namespace `r9o_onped`; `--arrange top`; bands
`trained`), the suites' scene counts and the free disk; the preflight checks every command's
flags against `--help` and every input path a command names.

```bash
# code (ships .git; skips runs/, web/, .venv/, .env, caches)
rsync -az -e "ssh $CM" --exclude /.venv/ --exclude /runs/ --exclude /web/ --exclude /.env \
  --exclude __pycache__/ --exclude .pytest_cache/ --exclude /.claude/worktrees/ ./ $B:toy-wm/
# data: -R keeps the runs/... paths under toy-wm/
rsync -azR -e "ssh $CM" \
  runs/r8p4/corpus_f5 runs/r8p4/corpus_f5rec \
  runs/r8p4/tko_s0 runs/r8p4/tko_s1 runs/r8p4/tko_s2 runs/r8p4/rtk_s0 runs/r8p4/rtk_s1 runs/r8p4/rtk_s2 \
  runs/r9o/set_onped runs/r9/arr/top_calm \
  runs/r8p4/wide/base_s0/ckpt_274000.pt runs/r8p4/wide/base_s1/ckpt_274000.pt runs/r8p4/wide/base_s2/ckpt_274000.pt \
  runs/r8p4/wide/take_s0/train/ckpt_040000.pt runs/r8p4/wide/take_s1/train/ckpt_040000.pt runs/r8p4/wide/take_s2/train/ckpt_040000.pt \
  $B:toy-wm/
```

Before the start, on the box: the code must be the commit the dry run passed on
(`git -C toy-wm log --oneline -1`), and the rest of `set_onped`'s 20 sampled episodes looked at
(#36). Never rsync the chain script again once it is running.

## 2. Start (detached; the chain runs entirely on the box)

Seeds. `SEEDS` (required, part of the config a restart compares) = the seeds this box holds:
`0,1,2` = the whole session (96 jobs); one seed k = a per-seed box (ft_ped_s<k>, ft_pt_s<k>,
p4_take_s<k>: 2 trainings + 30 censuses; check then needs only seed k's inputs). Job names and
output paths do not depend on it.

Cards. `GPUS` = the physical cards (read at launch; any number >= 1). `LANES` = training lanes
per card: the plan makes `GPUS x LANES` logical cards, lane i on `cuda:(i % GPUS)`; the six
trainings take lanes 0-5 (training k on lane k mod lanes when there are fewer than six, one
after another on a lane); a lane with no training takes censuses from the start, a training
lane once its trainings are done. `CARD_SLOTS` = censuses per free LANE (so per physical card up
to `LANES x CARD_SLOTS` once its trainings are done); `MAX_ANY` caps censuses box-wide and
`MAX_PROCS` caps all jobs (every job is one CPU process: keep it below `nproc --all`, which
stage a refuses to exceed and the first status line records). The plan's layout is in
`runs/r9p/state/logs/a_plan.log`.

| box | GPUS | LANES | CARD_SLOTS | MAX_ANY | MAX_PROCS | layout |
|---|---|---|---|---|---|---|
| `gpu_8x_a100` (40 GB, 124 vCPU) | 8 | 1 | 15 | 96 | 110 | one training per card on 0-5; censuses on 6-7 from the start (30 slots = the 30 control censuses at once), on all after |
| 4 cards (40 GB) | 4 | 2 | 12 | <= vCPU-6 | <= vCPU-4 | cards 0-1 two trainings each, 2-3 one training + a census lane each |
| 1 card, 40 GB (`gpu_1x_a100`, 30 vCPU) | 1 | 3 | 9 | 26 | 28 | three trainings at once (R8: 31.9 GB), two rounds; censuses after |
| 1 card, 80 GB | 1 | 7 | 8 | 22 | 24 (26 vCPU H100) | six trainings at once (~64 GB) and one census lane from the start; censuses on all lanes after |

The memory of one census process on the card has not been measured (r9m ran 12 per 40 GB card
next to nothing else); on a shared card read `nvidia-smi` at the first audit and restart with
fewer slots if it nears the card's size.

```bash
ssh -n $CM $B "cd ~/toy-wm && (nohup bash research/artifacts/r9p_chain.sh \
  ROOT=/home/ubuntu/toy-wm PY=python3 OUT=runs/r9p SEEDS=0,1,2 \
  GPUS=8 LANES=1 DEVICE_KIND=cuda POL_STEPS=40000 CENSUS_LIMIT=all DRY_SUBSET=0 \
  CARD_SLOTS=15 MAX_ANY=96 HOST_SLOTS=2 MAX_PROCS=110 MIN_FREE_GB=20 POLL_S=10 \
  < /dev/null > ~/r9p_chain.nohup 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
```

A restart is the same command (finished jobs skip on their done files: a training's final
`ckpt_040000.pt`, a census's `index.json`; partial outputs under `runs/r9p` are deleted and
re-run; a changed config is refused: to change one, e.g. fewer `CARD_SLOTS`, move
`runs/r9p/state/config.txt` aside consciously; finished jobs still skip). To stop: kill the
queue by PID, alone: `ssh $CM $B 'kill $(cat ~/toy-wm/runs/r9p/state/queue.pid)'` (it terminates
its jobs; the chain then writes the manifest and `R9P_FAILED`).

## 3. Watch (read-only)

```bash
ssh $CM $B 'tail -n 30 ~/toy-wm/runs/r9p/state/status.txt; cat ~/toy-wm/runs/r9p/state/progress.txt'
ssh $CM $B 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; uptime'
```

Terminal line of `status.txt`: `R9P_DONE` (and `runs/r9p/state/CHAIN_DONE` exists) or
`R9P_FAILED <what>`; the queue's own last line is `R9P_QUEUE_DONE` / `R9P_QUEUE_FAILED <...>`.
Per-job lines: `START` / `FINISH <min>` / `FAIL rc=...` / `BLOCKED (needs ...)`; stage lines
`STAGE d_train|e_census done n/n`. Each job's log: `runs/r9p/state/logs/<job>.log`. First check
after start: `STAGE a_checks done plan: 96 jobs {'d_train': 6, 'e_census': 90}`, then
`a_check.log` ends `CHECK_OK` and `a_preflight.log` ends `PATHS_OK`. Load shape: during the
trainings six cards busy and up to 30 census processes; after them up to `MAX_ANY` census
processes, CPU near `MAX_PROCS`. Hourly direct audits per RUNBOOK (mtimes, `ps`, both-direction
load).

## 4. Pull (everything under `runs/r9p`; expected ~3 GB)

Censuses come back whole, episode files included: the reader's `onped` split reads `priv_state`
from the onped episodes and #36's eyes need 20 episodes per arm of seed 0 on `onped`, `top`,
`occupied`. Estimated sizes: censuses ~2.7 GB (per policy ~300 MB: r9m's seven censuses
~210 MB, r9o's onped / ontile / parked 36 / 25 / 24 MB), checkpoints 6 x 44 MB (three per
training).

```bash
rsync -az -e "ssh $CM" $B:toy-wm/runs/r9p/ runs/r9p/
uv run python research/artifacts/r9p_jobs.py verify --manifest runs/r9p/state/MANIFEST.json --map '' --skip ''
uv run python research/artifacts/r9p_read.py --root runs/r9p --out runs/r9p/read.json --expect registered
```

The verify line must read `verified N/N files (0 skipped, 0 bad)` before teardown (every `.pt`
and `.json` under `runs/r9p`). The reader refuses a missing census, a wrong scene count (held-out
1,080, near-miss 218, disturbed 1,080, onped 720, ontile 705, parked 797, top 1,080, under 1,080,
occupied 785, wall 606) or an arm and control on different scenes.

## 5. Time and cost estimate (basis: r9m's recorded session, `runs/r9m/state/status.txt`)

Measured in r9m (8 x A100 40 GB, 124 vCPU, ~110 processes at once): the FT-CALM training of
this recipe 20.0-22.5 min alone on a card (40,000 steps); census minutes, all nine policies'
censuses running side by side: held-out 20-28, near-miss 5.5-5.8, disturbed 25-33, top 21-34,
under 29-33, occupied 26-28, wall 15-20. The three new censuses are scaled by their total
episode steps against held-out (r9o's base census: onped 1.20x held-out's steps, ontile 0.78x,
parked 0.73x): about 28, 20 and 19 min. One policy's ten censuses: about 230 process-minutes;
nine policies about 34 process-hours. R8 (RUNBOOK): three of these trainings on one 40 GB A100
side by side take 92 s per 2,000 steps each, 31 min for 40,000.

| box | trainings | censuses | chain | box time (+ ~10 min launch/sync, ~5 min pull/verify) | GPU-hours | $ at the last read price |
|---|---|---|---|---|---|---|
| 8 x A100 40 GB, LANES=1 | 0-23 min (controls' 30 censuses beside them on cards 6-7, done by ~35 min) | the arms' 60 from ~23 min, longest ~34 min | ~60 min | ~75 min (r9m: 73-min chain, 82 min billed) | ~10 | ~$20 at $15.92/h; $30 if it runs 1.9 h |
| 1 x A100 40 GB, LANES=3 | 2 rounds x ~31 min = ~62 min | 90 x ~25 min on ~26 processes, ~75-90 min after | ~2.4-2.6 h | ~2.7 h | ~2.7 | ~$5-6 at $1.99/h |
| 1 x 80 GB, LANES=7 | 6 at once, ~60 min on an A100-class card (3 at once = 31 min, scaled) | controls beside them on lane 6; the arms' 60 on ~22 processes, ~70 min after | ~2.2 h | ~2.5 h | ~2.5 | read at launch |

The censuses are CPU-bound (one process each, the card mostly waiting) and the trainings
GPU-bound, so the big box buys wall time, not GPU-hours: about 10 GPU-hours on 8 cards against
2.5-3 on one. The single-card figures assume r9m's per-process census speed with fewer vCPUs and
one card serving 20-26 processes; that card sharing is not measured. #36's cap: estimate $15 to
$30, stop at $40 (program ≈ $440 of $600 before it).

## 6. Three single-card boxes, one per seed (`gpu_1x_a100_sxm4`: one 40 GB A100, 30 vCPU)

Box k holds seed k's two fine-tunes (`ft_ped_s<k>`, `ft_pt_s<k>`), its control `p4_take_s<k>` and
the ten censuses of those three policies: 32 jobs. Every paired comparison the reader makes (an
arm against its own seed's control; `ft_pt_s0` against `ft_ped_s0`) stays on one box; only the
pooled counts add pairs from different boxes of the same type. Name the boxes `toywm-r9p-s0`,
`-s1`, `-s2`.

Plan of one box (`SEEDS=<k> GPUS=1 LANES=3`):
```
plan: 32 jobs {'d_train': 2, 'e_census': 30}
seeds: k; cards: 1 x 3 lanes = 3 logical cards
  lane 0 (card 0, cuda:0): ft_ped_s<k>, then censuses
  lane 1 (card 0, cuda:0): ft_pt_s<k>, then censuses
  lane 2 (card 0, cuda:0): censuses from the start      <- p4_take_s<k>'s ten censuses
  trainings run in 1 round(s); 1 lane(s) take censuses from the start
```

Settings per box: `LANES=3 CARD_SLOTS=6 MAX_ANY=18 MAX_PROCS=24 HOST_SLOTS=2`.
- GPU memory, assumed: two trainings ~21 GB (R8: three at batch 64 = 31.9 GB). A census process
  has never been measured on a card (a 1.9 M-parameter policy, batch-1 DDIM: CUDA context plus a
  few hundred MB is expected; r9m ran 12 per 40 GB card alone without trouble). Budgeted at
  1.5 GB each: during the trainings 21 + 6 x 1.5 = 30 GB; after them 18 x 1.5 = 27 GB. Both
  under 40 GB with room for that guess being 50% low.
- CPU: 8 processes during the trainings, at most 18 after (30 vCPU); MAX_PROCS 24 is a cap only.
- First check, once lane 2's six censuses run beside the trainings:
  `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader` (per-process MiB: two
  trainers ~10-11 GB, six census processes) and
  `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader`. Above
  ~36 GB used: an out-of-memory job fails alone (FAIL line), the queue goes on, and a restart
  with the same config re-runs only what failed; to lower `CARD_SLOTS` move
  `runs/r9p/state/config.txt` aside after the trainings have finished (a restart while they run
  kills them and starts them again). Comfortably below: leave it; more slots would save ~10 min.

```bash
# 0. one control path per box (short paths); retry until each first connection lands
IP0=<ip>; IP1=<ip>; IP2=<ip>
cm() { echo "-i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-r9p$1 -o ControlPersist=120m"; }
ipof() { eval echo \$IP$1; }
for k in 0 1 2; do until ssh $(cm $k) ubuntu@$(ipof $k) true; do sleep 10; done; done

# 1. sync: the code to every box; the shared data plus seed k's files to box k (~175 MB each)
for k in 0 1 2; do
  B=ubuntu@$(ipof $k)
  rsync -az -e "ssh $(cm $k)" --exclude /.venv/ --exclude /runs/ --exclude /web/ --exclude /.env \
    --exclude __pycache__/ --exclude .pytest_cache/ --exclude /.claude/worktrees/ ./ $B:toy-wm/
  rsync -azR -e "ssh $(cm $k)" runs/r8p4/corpus_f5 runs/r8p4/corpus_f5rec \
    runs/r9o/set_onped runs/r9/arr/top_calm runs/r8p4/tko_s$k runs/r8p4/rtk_s$k \
    runs/r8p4/wide/base_s$k/ckpt_274000.pt runs/r8p4/wide/take_s$k/train/ckpt_040000.pt $B:toy-wm/
done

# 2. start box k (detached), each with its own seed
for k in 0 1 2; do
  ssh -n $(cm $k) ubuntu@$(ipof $k) "cd ~/toy-wm && (nohup bash research/artifacts/r9p_chain.sh \
    ROOT=/home/ubuntu/toy-wm PY=python3 OUT=runs/r9p SEEDS=$k \
    GPUS=1 LANES=3 DEVICE_KIND=cuda POL_STEPS=40000 CENSUS_LIMIT=all DRY_SUBSET=0 \
    CARD_SLOTS=6 MAX_ANY=18 HOST_SLOTS=2 MAX_PROCS=24 MIN_FREE_GB=20 POLL_S=10 \
    < /dev/null > ~/r9p_chain.nohup 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
done

# 3. watch (read-only), every box
for k in 0 1 2; do echo "== box $k"; ssh $(cm $k) ubuntu@$(ipof $k) \
  'tail -n 5 ~/toy-wm/runs/r9p/state/status.txt; sed -n 1p ~/toy-wm/runs/r9p/state/progress.txt;
   nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; uptime'; done

# 4. pull each box into its own tree and verify it there against its own manifest
#    (each box's manifest names runs/r9p/...; the map points it at runs/r9p_box<k>/)
for k in 0 1 2; do
  rsync -az -e "ssh $(cm $k)" ubuntu@$(ipof $k):toy-wm/runs/r9p/ runs/r9p_box$k/
  uv run python research/artifacts/r9p_jobs.py verify --manifest runs/r9p_box$k/state/MANIFEST.json \
    --map runs/r9p/=runs/r9p_box$k/ --skip ''
done
```

Each box's first status line must say `STAGE a_checks done plan: 32 jobs {'d_train': 2,
'e_census': 30}` and its last `R9P_DONE`; tear a box down by name as soon as its verify line reads
`verified N/N files (0 skipped, 0 bad)` (the others may still run).

Assemble the reader's root once all three are verified: `pol/` and `census/` hard-linked from the
three trees, each box's state kept as `state_s<k>`, and every box's manifest checked again
against the assembled tree. `cp -al` REPLACES a file that already exists without a word (tried
on the VM), so the trees are first checked for a shared path, and `runs/r9p` must not exist yet:

```bash
dup=$(for k in 0 1 2; do (cd runs/r9p_box$k && find pol census -type f); done | sort | uniq -d | sed -n 1p)
if [ -e runs/r9p ] || [ -n "$dup" ]; then
  echo "STOP: runs/r9p exists or the box trees share a path (${dup:-none})"
else
  mkdir -p runs/r9p/pol runs/r9p/census
  for k in 0 1 2; do
    cp -al runs/r9p_box$k/pol/. runs/r9p/pol/
    cp -al runs/r9p_box$k/census/. runs/r9p/census/
    cp -al runs/r9p_box$k/state runs/r9p/state_s$k
  done
  for k in 0 1 2; do
    uv run python research/artifacts/r9p_jobs.py verify --manifest runs/r9p/state_s$k/MANIFEST.json \
      --map runs/r9p/state/=runs/r9p/state_s$k/ --skip ''
  done
  uv run python research/artifacts/r9p_read.py --root runs/r9p --out runs/r9p/read.json --expect registered
fi
```

The reader is unchanged: it reads `runs/r9p/census/<policy>/<census>` and refuses a missing
census, a wrong scene count or different scene lists across the nine policies.

Estimate (basis as section 5; $1.99/h per box, read again at launch). Per box: the two
trainings side by side ~25 min (alone 20-22.5 min in r9m; three at once 31 min in R8); the
control's ten censuses beside them, six at a time; the arms' twenty from ~25 min on 18 slots,
the longest (top, under, disturbed: ~30-34 min in r9m) ending at about 60 min; 18 census
processes on one card is more than r9m ever ran per card, so allow 1.3x: chain 60-80 min. Box
time chain + ~15 min launch and sync + ~5 min pull and verify = 1.3-1.7 h. Three boxes side by
side: wall time 1.3-1.7 h, 4-5 GPU-hours, **$8-10** in all (the amendment's $7-10; $40 stop).
Pull ~1 GB per box.
