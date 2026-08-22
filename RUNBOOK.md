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
| Single training run (R1-scale, 64px, small nets) | local if <~30 min, else 1×A100 |
| Seed grids / lever grids (R2+) | 1×A100 first; 4×/8× flat-rate only when the grid is wide (width is free per GPU-h — the parent's rule) |
| Independent arms on one card | RUN CONCURRENTLY (paid for at R3: our nets use ~40% GPU / 1.3 GB VRAM / one CPU core per run — serial chains waste half the card. Two nohup chains with separate logs, e.g. `R3_W2_ARMS=x` per shell, halved wave-2 wall-clock and cost at zero science change. Author future chain scripts arm-parallel by default.) |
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
(`~/.ssh/id_ed25519` — note: NOT id_rsa). Name instances `toywm-dev` so
teardown targeting never collides with the parent's `jepawm*` boxes.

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
   the user's go. Cap named; wind-down armed at 90% of cap (on-box
   `sleep N && touch <marker>` the chain checks between stages).
5. Before relaunching anything: verify the prior run is dead via
   `ps auxf` + nvidia-smi BOTH (log silence ≠ crashed; pgrep alone
   lies).

## Monitoring (the parent's standing rules, condensed)

- Every detached chain: truncate its log at start, dated stage
  markers, unique terminal sentinel (`<NAME>_DONE` /
  `<NAME>_FAILED: reason`), set -euEo pipefail + ERR trap that emits
  the FAILED sentinel.
- Monitors grep the SENTINEL and watch log/artifact MTIME (stall
  detection); never pgrep-only (ssh self-match), never reusable
  markers. The parent's `scripts/watch_remote_run.py` is the reference
  implementation — copy it in when the first detached chain exists.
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
- Fixture-run every chain path (success/kill/fail/resume/wind-down)
  locally BEFORE the box launches; heredoc fixtures pre-written.

## Artifacts

- Small (<0.5 GB) run records: keep in-repo under runs/ (gitignored)
  and archive per-rung summaries in RESULTS.md.
- Heavy artifacts, if any rung produces them: the parent's GCS bucket
  pattern (SHA-256-manifested versions, never overwritten; serialize
  fetches; trust the verified-N/N line). Provision a `toy-wm/` prefix
  in the same bucket only when first needed — coordinate with the
  parent's `.env` GCS credentials.
- Pull renders/JSONs to local before teardown, always; boxes are
  transient.

## Teardown checklist (every session)

1. Terminal sentinel read + artifacts pulled + (if GCS) push
   verified-line checked.
2. `lambda_cli.py down --name toywm-dev` (never --all; the parent may
   have boxes up).
3. Stop local monitors; note $ spent vs cap in the rung's record.
