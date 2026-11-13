# toy-wm — entry point

Orientation order (every session): SPEC.md → THESIS.md → LEARNINGS.md
(section B before writing code) → RUNBOOK.md → research/README.md.
**REOPENED 2026-11-07 (user gate, SPEC §7):** toy-wm is the ACTIVE lab
until frontier parity at this scale (the parent toy-jepa is paused as
the step-up target). **R6 CLOSED 2026-11-07** (outcome-reward RL on the
R5 base): RESULTS.md R6 + `research/2026-11-07_r6_design.md`
(amendments #1–#6) + THESIS B11 annotation. Open residual for R7: the
F2 endgame stop class (no R6 arm removed it); teacher-free acquisition
needs a foothold; continual carry forgets. Closed ladder R0–R5:
RESULTS.md + `research/2026-08-22_r5_stepup_memo.md`.
Grep research/ before designing anything (LEARNINGS B11).

## Commands

```bash
uv run python -m pytest                       # <60 s, must stay green
uv run python scripts/make_suites.py --out-dir suites
uv run python -m toy_wm.data.collect --mode demos --episodes N \
    --seed-namespace NS --bands A,B,C --policy teacher:push_v1 \
    --action-noise 0.0 --out runs/DIR
uv run python -m toy_wm.eval.evaluate --suite suites/suite_dev_v1.json \
    --policy teacher:push_v1 --out runs/truth.json
uv run python scripts/r6_sheets.py --arm-dir runs/DIR --out runs/eyes \
    --n-sample 20 --n-flip 0 --frames-per-ep 10 --eps-per-sheet 5 \
    --mp4 0 --fps 10 --seed 0
# trainer (torch: uv sync --group train; CPU local, CUDA on the box).
# The only arm is dp; --trunk ssm|ssm_aux; --demos is famLabel:dir[,...]
# ("instr:dir" for F4 marker corpora). R1-R4 features (act/l1 heads,
# task/stage tokens, R4 channels, ssm_feat) were deleted 2026-11-10 —
# check out 13b0256 for them.
uv run python -m toy_wm.train.train --arm dp --demos 0:runs/r1_corpus_v1 \
    --steps 60000 --batch 64 --seed 0 --lr 1e-4 --device cpu \
    --out runs/x --dev-suite suites/suite_dev_v1.json \
    --val-episodes 20 --warmup 500 --horizon 16 --trunk ssm
# trained-policy eval = collect --mode suite --policy ckpt:<path> (or
# rl:<path>, ddim10 only) --sampler ddim10 --device cuda:0
```

## Iron rules (each one paid for upstream — see LEARNINGS)

- Physics/truth constants live ONLY in `toy_wm/world/constants.py`,
  changed ONLY via a dated design-doc amendment + world_version bump.
- Teachers receive ONLY `ObservableState` (toy_wm/world/world.py) and
  must be pure functions of it. Field additions require an amendment
  arguing pixel-recoverability. `priv_state` is EVAL-ONLY, forever.
- No default parameter values outside argparse (AST-linted by tests).
  Missing inputs fail loudly.
- No videos → no trust: every collection/training round runs the 20+20
  video protocol and someone looks at the output before anything
  downstream consumes it.
- Suites are censuses: per-scene truth tables and paired tests, never
  sampling CIs over a fixed scene list.
- Seeded scene generation runs on the in-repo PCG32
  (`toy_wm/world/rng.py`) — the cross-language web contract, twinned
  with toy-cot. Integer draws, 0.25-u grids, pinned draw order; change
  only with an amendment + golden-vector update + web-twin update.
- R0–R1 seed namespaces: suites use "suite/...", demos use anything
  else (collision-checked). Demo/train/eval namespaces stay disjoint.
