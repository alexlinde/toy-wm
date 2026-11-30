# RUNBOOK — boxes, monitoring, teardown
(founded 2026-08-20; inherits the parent's paid-for rules, scaled to a
single-GPU-first project)

## Compute placement

Default LOCAL for: the world, collectors at R0 scale, evals on 20–40
scene suites, unit tests, video renders. The whole point of this world
is that most of it fits on a laptop/workstation CPU.

Rent a GPU only when a rung's training grid warrants it:

| Task | Where |
|---|---|
| R0 substrate, teachers, suites, videos | local |
| Single training run (R1-scale, small nets; 128 px since world v4) | local if <~30 min, else 1×A100 |
| Seed grids / lever grids (R2+) | 1×A100 first; 4×/8× flat-rate only when the grid is wide (width is free per GPU-h — the parent's rule) |
| Independent arms on one card | RUN CONCURRENTLY (paid for at R3: our nets use ~40% GPU / 1.3 GB VRAM / one CPU core per run — serial chains waste half the card. Two nohup chains with separate logs, e.g. `R3_W2_ARMS=x` per shell, halved wave-2 wall-clock and cost at zero science change. Author future chain scripts arm-parallel by default. At 128 px (R8) three seeds of the full recipe fill one A100-40GB: 31.9 GB at batch 64, 92 s per 2,000 steps each.) |
| Anything reproduction-bearing | pin the GPU CLASS in the read's record (the parent measured A100-vs-H100 trajectory divergence; class is scope) |

## Lambda Cloud

The vendored skill lives at `.claude/skills/lambda-cloud/` (copied from
the parent 2026-08-20 — SKILL.md, gotchas.md, reference.md, CLI). Use
`scripts/lambda_cli.py` directly; this project has no cloud.py wrapper
yet — write one only when a rung actually needs the
sync/setup/fetch/push cycle, and crib the parent's
(`~/dev/toy-jepa/scripts/cloud.py`) rather than reinventing.

Setup: `.env` (gitignored) with `LAMBDA_API_KEY`, `LAMBDA_SSH_KEY_NAME`
(the Lambda-registered key name — the parent uses `space-audio`, shared
across projects, not a typo), `LAMBDA_SSH_KEY_PATH`
(`~/.ssh/id_ed25519` — note: NOT id_rsa). Name instances
`toywm-<run>` (e.g. `toywm-r8-p4`) so teardown targeting never
collides with the parent's `jepawm*` boxes. Read the hourly price from
`lambda_cli.py types` at each launch and use that figure in the
estimate (1×A100 was $1.99/h on 2026-11-16).

Standing launch rules (each one paid-for upstream):
1. Check https://status.lambda.ai (`curl -s
   https://status.lambda.ai/api/v2/summary.json`) BEFORE region choice
   and before debugging any dark box — the API sells capacity in
   region-wide outages.
2. US regions first; ask the user before remote regions.
3. Use the NEWEST image family build (stale images ship stale drivers;
   parse driver versions from `nvidia-smi`, never
   /proc/driver/nvidia/version — the open-kernel-module line format
   breaks seds).
4. Present GPU choice + spend estimate at a LAUNCH GATE and stop for
   the user's go. Cap named. **Budget CHECK, not wind-down** (user
   directive 2026-11-07): track $ at every stage transition and hourly
   audit; WARN the user at 90% of the rung cap and before any step
   projected to cross it. The hard gate is the overall project cap
   ($600 as of 2026-11-19, raised from $500 by the user): never launch anything that would take
   cumulative program spend past it without explicit user approval.
5. Before relaunching anything: verify the prior run is dead via
   `ps auxf` + nvidia-smi BOTH (log silence ≠ crashed; pgrep alone
   lies).

## Monitoring (the parent's standing rules, condensed)

- Every detached chain: truncate its log at start, dated stage
  markers, unique terminal sentinel (`<NAME>_DONE` /
  `<NAME>_FAILED: reason`), set -euEo pipefail + ERR trap that emits
  the FAILED sentinel.
- **The whole chain runs ON THE BOX** (nohup, its own status file),
  from the first stage to the last, including stage-to-stage hand-offs.
  Nothing a chain needs may live in a local session: local waiters die
  with the session. (Paid for at R7, 2026-11-11: the local waiter
  died, step 2 was never launched and the box idled 39.5 h ≈ $79.)
  The local side
  is a READ-ONLY watcher that polls the status file and exits on the
  sentinel. Reference: `p4_all.sh` + `p4_seed.sh` (`research/artifacts/` at
  tag `wm-v2`)
  (status lines `STAGE <name> start|done <time>`, final line
  `P4_DONE` | `P4_FAILED <what>` | `P4_STOP <why>`).
- Monitors grep the SENTINEL and watch log/artifact MTIME (stall
  detection); never pgrep-only (ssh self-match), never reusable
  markers.
- Both-direction load check at launch and each stage transition: GPU
  util AND cpu load must match the stage's shape; idle-while-billing
  is the failure whichever chip is idle.
- HOURLY direct audits while anything is live: expected-artifact
  mtimes, `pgrep -f '[b]racketed'` process table, load.
  (Paid for AGAIN at R4: an ssh `tail -f` monitor stalled silently
  past chain-done — the DONE sentinel never arrived and the box idled
  ~2 h ≈ $3.7. Monitor silence ≠ still-running; audit directly.)
- Kill commands travel ALONE (see LEARNINGS B4).
- Ship `.git` to the box (or exclude it CONSCIOUSLY): the trainer
  calls `git rev-parse HEAD` at every checkpoint save and CRASHES the
  chain without a repo (R4: first checkpoint, both chains, caught with
  seconds to spare on the concurrent one).

## Chain-authoring pitfalls (bash)

- `$(ls glob | wc -l)` dies on SUCCESS under pipefail → use
  `find -maxdepth 1 -name`.
- `cmd | head -1` SIGPIPEs the producer (racy rc 141) → `sed -n 1p`.
- Per-item resume guards on every slow item (if/fi form, never
  `[ ] && …` tails — set -e eats them).
- Preflight diffs every driven CLI's REQUIRED args (from --help)
  against the chain's invocations before anything runs.
- Never edit/rsync a script file a remote bash is executing.
- Fixture-run every chain path (success/kill/fail/resume) locally
  BEFORE the box launches; heredoc fixtures pre-written.

## Artifacts

- **State since 2026-11-23 (project finished, tag `wm-v2`).** On the
  owner's decision the raw run outputs were deleted, locally and in
  the bucket. What exists: `toywm_essentials:v0` and
  `toywm_human_demos:v0` under
  `gs://toy-wm-artifacts/toy-wm/datasets/`, mirrored in
  `runs/_essentials/` (contents and manifest hashes: the note at the
  top of RESULTS.md). The datasets named in the list below are gone;
  the procedure stands for any new round.

- Small (<0.5 GB) run records: keep in-repo under runs/ (gitignored)
  and archive per-rung summaries in RESULTS.md.
- **Archive (standing round-close step, SPEC §7 addendum; since
  2026-11-07).** `runs/` lives only on the jepawm-dev VM disk, so every
  round close pushes that round's new `runs/` dirs as a new immutable
  dataset with `scripts/archive_runs.py`:
  `manifest` → `push` (re-hashes first; MANIFEST.json uploaded last) →
  `verify` into a fresh dir.
  - Bucket and prefix: `gs://toy-wm-artifacts/toy-wm/datasets/`. The
    bucket is shared with the parent, so always use the `toy-wm/`
    prefix.
  - The round is not closed until the `verified N/N files` line is
    recorded in RESULTS.
  - Baseline snapshot: `toywm_runs_r0r5:v0` (R0–R5, 18,492 files,
    3.17 GB, manifest sha256 `6254c63b…`), verified 2026-11-07.
  - R6 close: `toywm_r6:v0` (R6 dirs only, staged by hardlink copy;
    38,082 files, 9.33 GB, manifest sha256 `d9a5fa29…`), verified
    2026-11-07.
  - R8 close (2026-11-17), one dataset per rung, all `v0`, all
    verified: `toywm_r7` (59,155 files, 6.15 GB), `toywm_r7b` (32,300,
    4.60 GB), `toywm_r7c` (89,345, 3.63 GB), `toywm_r8` (94,318,
    4.39 GB; includes runs/bind and runs/r8p4). Manifest sha256s are
    in `archive/vla/RESULTS.md` R8.
  - The tool refuses symlinks. Stage with `cp -al` into a scratch dir
    on the same filesystem, write the links and their targets to a
    `SYMLINKS.tsv` in the staged root, delete the staged links, then
    `manifest` on the staged root. About 700 upload commands per
    dataset; the four ran side by side in about 1.5 h.
- Pull renders/JSONs to local before teardown, always; boxes are
  transient.

- **SSH on a fresh box can be throttled (R9, 2026-11-17).** Internet
  scanners filled the box's unauthenticated slots (`MaxStartups`) and
  most new connections were dropped for ten minutes at $15.92/h. Open
  one persistent connection and run everything through it:
  `-o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-<box>
  -o ControlPersist=120m` (the path must be short), for ssh, scp and
  `rsync -e`. Retry until the first connection lands.
- **World-model runs (R9):** one run needs about 15 GB on the card
  (frames held on the GPU) and does 80,000 steps in 30 min alone on an
  A100.

## Teardown checklist (every session)

0. **Idle rule (user directive 2026-11-07): any box idle > 1 h is torn
   down** (idle = no job running on it). Within that hour a box may
   be kept after a run for a fast restart (user directive, R7c). Extra
   capacity (another 1×A100, or 2×/4×A100) is fine when it shortens a
   phase; tear down by name only.
1. Terminal sentinel read + artifacts pulled + (if GCS) push
   verified-line checked.
2. `lambda_cli.py down --name toywm-<run>` (never --all; the parent
   may have boxes up), then `lambda_cli.py status` to confirm it is
   gone.
3. Stop local monitors; note $ spent vs cap in the rung's record.

## Web viewer

https://toy-wm.alexlinde.com is re-exported and redeployed when a new
model ships (median-seed checkpoints). Procedure: `web/README.md`.
