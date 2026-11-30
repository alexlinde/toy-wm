# toy-wm

A small 2D robot world, and a system that learns to act in it from pixels.
You type an instruction or a question; a language layer works out what you
meant, a policy moves the gripper, and, if you switch it on, a world model
looks ahead and picks among the policy's own plans. Everything is trained from
scratch on data made in this world. It runs in the browser, with no server, at
[toy-wm.alexlinde.com](https://toy-wm.alexlinde.com); its
[`/model`](https://toy-wm.alexlinde.com/model) page is the long write-up.

## The world

A 64 x 64 unit arena seen from the side at 128 x 128 px: two objects (blocks
or balls, four colours), two coloured tiles, a pedestal, and a floating
gripper. An action is `(dx, dz, grip)` at 15 steps per second; an instruction
has 150 steps (10 seconds). Instructions: put an object on a tile, on the
pedestal, or on the other object if that is a block. The physics
(`toy_wm/world/engine.py`) is bit-exact between Python and the TypeScript twin
in `web/lib`.

## The three models

| model | reads | gives | size |
|---|---|---|---|
| **Language layer** `toy_wm/lang` | one frame and the typed words | the instruction as (object colour, destination); later, "is it done?", answers to questions, refusals | 5.2 M |
| **Policy** `toy_wm/train` | two frames, the gripper's state, the instruction's two ids | a 16-step plan, of which 8 are executed (a small diffusion head, 10 denoising steps) | 1.9 M |
| **World model** `toy_wm/wm` | two frames, the gripper's state, a candidate plan | where each object and the gripper will be after it | 1.0 M |

```
 words + frame ──> language layer ──> (object, destination)
                        ▲                     │
                        │ every 8 steps:      ▼
                        │ "done?"     policy ──> 1 plan ──────────────> 8 actions ──> world
                        │               │                                  ▲            │
                        │               └─> 8 plans ─> world model ─> best ┘            │
                        │                   (only with the switch on)                   │
                        └───────────────── frame, gripper ──────────────────────────────┘
```

The models see only pixels and the gripper's own state. The simulator's
privileged state (`priv_state`) is used for scoring and as training labels
for things a single frame shows, never as an input.

## Results

The live models, on fixed lists of scenes (every feasible scene of a list
counted; `RESULTS.md` has the rest, with three seeds):

| | solved |
|---|---|
| trained instructions, fresh scenes (policy alone) | 845 of 850 |
| pairings never demonstrated | 229 of 230 |
| trained instructions while being shoved | 787 of 850 |
| stacking, fresh scenes | 592 of 600 |
| taking a pile apart | 1,053 of 1,080 |
| whole system from typed words, trained instructions | 1,018 of 1,024 (the policy given the ids directly: 1,019) |
| whole system, phrasings never seen | 687 of 694 |
| two instructions in one sentence | 249 of 272 |
| said "done" when it was not | 1 of 1,024 |

The world model's choice against the policy alone (three policy seeds
pooled): +2.8 points while shoved, +1.6 on piles, +5.6 on stacking while
shoved.

## Where things are

| path | what |
|---|---|
| `toy_wm/world` | physics, scene generation, rendering; `constants.py` is the only home of physics and success constants |
| `toy_wm/teachers` | scripted demonstrators (read only what pixels could show) |
| `toy_wm/data` | rollouts and the episode collector |
| `toy_wm/eval` | what counts as success |
| `toy_wm/train` | the policy: model, dataset, trainer |
| `toy_wm/lang` | the language layer: data, model, trainer, evaluation, and the loop that drives the policy |
| `toy_wm/wm` | the world model: model, trainer, evaluation, and the chooser |
| `recipe` | how the live models were made and measured, as plain scripts |
| `scripts` | suite generation, web exporters, contact sheets of episodes |
| `suites` | the fixed scene lists |
| `web` | the page (Next.js), with twins of the engine and the model loops |
| `tests` | Python tests; `web/tests` has the page's |

A reading order for the code: `world/world.py`, `data/rollout.py`,
`train/model.py`, `train/policy.py`, `lang/loop.py`, `wm/model.py`,
`wm/chooser.py`, then `recipe/README.md`.

## Running it

```bash
uv sync --group train
uv run python -m pytest                       # about 3 minutes
cd web && npm install && npm run dev          # the page (needs exported models)
```

## Words used in the code

| word | meaning |
|---|---|
| F4, F5 scene | a scene with one instruction (F5 is F4 with the present colours; suites carry the name) |
| F4x2, x2 | two instructions in a row |
| teacher | a scripted demonstrator |
| census | a run over every feasible scene of a suite |
| near-miss start | an object already close to, but not at, its goal |
| arranged start | an awkward start (against a wall, one object on the other, the goal occupied, ...) |
| take-over | a trained policy drives first, then a teacher finishes |
| System 2 | the language layer |
| never-trained / held-out pairing | four (object colour, destination) pairs kept out of the policy's data |
| proprio | the gripper's own state: position, last grip command, whether it holds something |
| u | world unit; 2 px |

## History

The page's figures (`web/app/content.ts`) and `RESULTS.md` cite the design
each came from as "R9 #44" (round 9, amendment 44):
`research/2026-11-17_r9_design.md`, or the R8 design for earlier ones.
`research/` and `archive/vla/` hold the designs
and results of every round; tag `wm-v2` has the code and evidence files of
the closed ones. `LEARNINGS.md` is what was learned, `SPEC.md` the project's
contract, `RUNBOOK.md` the rules for rented GPUs, and `CLAUDE.md` the
instructions for the coding agent that worked on it.
