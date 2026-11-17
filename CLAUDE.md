# toy-wm — entry point

Orientation order (every session): SPEC.md → THESIS.md → LEARNINGS.md
(section B before writing code) → RUNBOOK.md → research/README.md.
**REOPENED 2026-11-07 (user gate, SPEC §7):** toy-wm is the ACTIVE lab
until frontier parity at this scale (the parent toy-jepa is paused as
the step-up target). **R7, R7b, R7c CLOSED 2026-11-13/14** (RESULTS.md
entries, newest first; `research/2026-11-10_r7_design.md`,
`2026-11-13_r7b_retrain_design.md`, `2026-11-13_r7c_instruction_design.md`):
R7 joint RL cleared the F2 endgame class but cost F4 and failed
distillation; R7b's recovery bundle (R3) stands, RL not adopted; R7c
swapped the marker for instruction tokens (FILMG-J + TAKE). **R6
CLOSED 2026-11-07:** RESULTS.md R6 + `research/2026-11-07_r6_design.md`
(amendments #1–#6) + THESIS B11 annotation. **R8 CLOSED
2026-11-17** (RESULTS.md R8; `research/2026-11-14_r8_design.md`
amendments #43, #44): 128 px world, wider instruction space, a
language layer that owns "done"; the from-scratch retrain is the
shipped pair (`p4_take_s0` + `p4_lang_s0`). No rung is active: whether
this is frontier parity, and what comes next, is the user's gate
(SPEC §7). Closed ladder
R0–R5: RESULTS.md + `research/2026-08-22_r5_stepup_memo.md`.
Grep research/ before designing anything (LEARNINGS B11).

## Commands

```bash
uv run python -m pytest                       # ~80 s, must stay green
uv run python scripts/make_suites.py --out-dir suites
# demos (world v5). --task commanded|commanded_rec|commanded2; --bands is
# trained | heldout | all, or pairing labels like red-cyan,green-ped
# (commanded2: cells like red-cyan+green-ped). The POLICY takes one
# instruction; commanded2 is teacher data / language-layer eval only.
uv run python -m toy_wm.data.collect --mode demos --task commanded \
    --episodes N --seed-namespace NS --bands trained \
    --policy teacher:auto4_v2 --action-noise 0.0 --out runs/DIR
uv run python -m toy_wm.data.collect --mode demos --task commanded2 \
    --episodes N --seed-namespace NS --bands trained \
    --policy teacher:auto4x2_v2 --action-noise 0.0 --out runs/DIR
uv run python -m toy_wm.eval.evaluate --suite suites/suite_f5_dev_v1.json \
    --policy teacher:auto4_v2 --out runs/truth.json
uv run python scripts/r6_sheets.py --arm-dir runs/DIR --out runs/eyes \
    --n-sample 20 --n-flip 0 --frames-per-ep 10 --eps-per-sheet 5 \
    --mp4 0 --fps 10 --seed 0
# trainer (torch: uv sync --group train; CPU local, CUDA on the box).
# One recipe (dp head, ssm_aux trunk, filmg instruction, cosine schedule);
# --demos is famLabel:dir[,...] (the label is a report key only); the
# takeover fine-tune adds --init-ckpt and --train-only-demos;
# --cotrain-ground K (default 0 = off; the recipe uses 16, R8 #40).
uv run python -m toy_wm.train.train --demos instr:runs/DIR \
    --steps 60000 --batch 64 --seed 0 --lr 1e-4 --device cpu \
    --out runs/x --dev-suite suites/suite_f5_dev_small_v1.json \
    --val-episodes 20 --warmup 500 --horizon 16
# trained-policy eval (DDIM-10 is the only sampler) = collect --mode suite
# --suite suites/suite_f5_*.json --policy ckpt:<path> --device cuda:0
# --action-noise 0.0
```

## Iron rules (each one paid for upstream — see LEARNINGS)

- Physics/truth constants live ONLY in `toy_wm/world/constants.py`,
  changed ONLY via a dated design-doc amendment + world_version bump.
- Teachers receive ONLY `ObservableState` (toy_wm/world/world.py) and
  must be pure functions of it. Field additions require an amendment
  arguing pixel-recoverability. `priv_state` is NEVER A MODEL INPUT,
  forever (policy or language layer, training or run time). Besides
  evaluation truth it may supply TRAINING LABELS, only for quantities
  a single frame shows (SPEC §9); anything else needs an amendment.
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
