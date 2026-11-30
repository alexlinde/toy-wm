# The VLA phase (R0–R8), closed 2026-11-17, tag `vla-v1`

One page for a reader who needs the outcome, not the history. The
user declared frontier parity at this scale on 2026-11-17 (SPEC §10)
and counts the phase a success.

## What was built

A small vision-language-action system in a 64-unit 2D world rendered
at 128 px, live at https://toy-wm.alexlinde.com (write-up at `/model`).
- **Policy** (`p4_take_s0`, 1.9 M parameters): two frames,
  proprioception and one instruction (object colour, destination) →
  16-step action chunks from a diffusion head, 8 executed. Imitation
  only.
- **Language layer** (`p4_lang_s0`, 5.2 M parameters, from scratch):
  reads a typed sentence, grounds it, splits two-instruction
  sentences, answers questions about the scene, declares done.

## Recipe of record (R8 design #44)

1. Base stage, 274k steps on 3,000 teacher demonstrations and 600
   near-miss starts: separate object and destination FiLM generators,
   an auxiliary head that reports where things are in the current
   frame, and grounding co-training (that head trained under every
   instruction of the scene, no action loss).
2. Takeover fine-tune, 40k steps: the same data plus 1,200 teacher
   takeovers from states the base policy reached. Kept by user
   decision against the pre-registered rule; its measured value is
   robustness when shoved (93.6% against 84.9%), not undisturbed
   success, and that support was not pre-registered.

## Headline numbers (three seeds pooled)

- Trained instructions 2,544 / 2,550; near-miss starts 519 / 522.
- Never-demonstrated pairings 687 / 690 (blue → pedestal 303 / 303).
- Whole system from typed instructions 3,062 / 3,072; false "done"
  4; wrong object or destination 0; two instructions in one sentence
  765 / 816.

## What carries into the next phase

- **Supervised grounding is the lever.** Labels that are true of the
  frame they sit on made actions compose over pairings never
  demonstrated. Labels of the start position, gone stale once the
  object moved, broke trained rows.
- **The hold-outs are never demonstrated but are located in
  training**, and the location labels come from the simulator.
- **Reward learning did not earn its place** (R6, R7, R7b); the
  second stage that did is teacher correction from the policy's own
  states.
- **Imitation absorbs what a scripted teacher can do.** Undisturbed
  success is at its ceiling, so new mechanisms have to be measured
  where there is room: disturbance, wall-side starts, two-instruction
  timeouts.
- **Measurement habits:** per-scene censuses with paired tests,
  bars pinned before data, episode sheets looked at before counts
  are used.

## Where the records are

- `RESULTS.md` (this folder): every rung's numbers, newest first.
- `THESIS.md` (this folder): the beliefs and how each rung annotated
  them.
- `../../SPEC.md` §1–§10: the contract and its amendments.
- `../../research/`: designs of record with amendment logs
  (`2026-11-14_r8_design.md` is R8), read scripts and per-scene JSON
  in `research/artifacts/` at tag `wm-v2` (removed from the tree
  2026-11-30).
- Run directories: `gs://toy-wm-artifacts/toy-wm/datasets/`
  (`toywm_runs_r0r5`, `toywm_r6`, `toywm_r7`, `toywm_r7b`,
  `toywm_r7c`, `toywm_r8`, all `v0`).

Paths written inside the archived files are as they were at the tag:
`RESULTS.md` and `THESIS.md` there mean the copies in this folder.
