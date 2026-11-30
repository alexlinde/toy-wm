# toy-wm — entry point

**Phase: WORLD MODEL (reopened 2026-11-17, SPEC §11); final system
tagged `wm-v2` on 2026-11-23.** The VLA phase is closed and tagged
`vla-v1`; the user counts its frontier parity as a success. The
world-model question was worked in R9: design
`research/2026-11-17_r9_design.md` (amendments #1 to #54; the next is
#55), headline results in RESULTS.md. What stands: a pixel predictor
that picks among the policy's own plans (the page's "World model"
switch), stacking under world v6, and the live system `stku100_s0` +
`r9t_lang_s2` + `r9t_slots_s0`. No rung is open; new work starts with
an amendment there or a new design. Occlusion has not been started.

Orientation order (every session): this file → SPEC.md §11 and the
"in force" list at its top → LEARNINGS.md (A6 on world models;
section B before writing code) → RUNBOOK.md → the active design.

The VLA phase's records are closed and NOT part of orientation; open
them only when a question needs them: `archive/vla/README.md` (one
page: what was built, the recipe of record, what carries over),
`archive/vla/RESULTS.md`, `archive/vla/THESIS.md`, SPEC §1–§10, the
R0–R8 designs in `research/` (index: research/README.md). Grep
research/ before designing anything (LEARNINGS B11).

## Commands

```bash
uv run python -m pytest                       # several minutes, must stay green
uv run python scripts/make_suites.py --out-dir suites
# demos (world v6: a block has a flat top, so a ball or a block can rest
# on a block; R9 #44). --task commanded|commanded_rec|commanded2; --bands
# is trained | heldout | all (placement instructions only), stack (a
# scene's legal "A on the other object" instructions; teacher
# teacher:auto4_v3 serves them), or pairing labels like
# red-cyan,green-ped (commanded2: cells like red-cyan+green-ped). The
# POLICY takes one instruction; commanded2 is teacher data /
# language-layer eval only.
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
# --action-noise 0.0   (stacking: suites/suite_f5_stack_v1.json)
# The policy of record (R9 #48, #52) is a second stage from a stage-1
# checkpoint whose destination embedding was grown by
# scripts/grow_dest_emb.py; its sets and steps are in those amendments,
# its chain is research/artifacts/r9t_chain.sh.
# world model: trainer toy_wm.wm.train, evaluator toy_wm.wm.evaluate, the
# page's switch (wm picks among the policy's plans) toy_wm.wm.chooser.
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
  One scoped exception is recorded: the R9 state-oracle probe (R9
  design #11), an evaluation reference, never a model of record, a
  label source or a teacher; its code is at tag `wm-v2`.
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
