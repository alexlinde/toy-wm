# RESULTS — world-model phase (from 2026-11-17)

Headline numbers per rung, newest first. The VLA phase (R0–R8, closed
2026-11-17, tag `vla-v1`) is in `archive/vla/RESULTS.md`.

## R9 oracle, second question — more data or a structured predictor — **READ 2026-11-19: BOTH ARE LEVERS, STRUCTURE THE LARGER; BEST 85% OF HELD-OUT EVENTS (TARGET 90%), ON TRUE STATE**

**Records:** design amendments #14–#17; `research/artifacts/r9d_oracle.py`
(still an evaluation reference under the scoped `priv_state` exception),
`r9f_chain.sh`, `r9f_one.sh`, `r9f_read.json`, `r9f_h2h_vs_mlp_d16.json`;
runs `runs/r9/oracle/c_{mlp,slots}*_s0`; sheets
`runs/r9/eyes/slots_d16_s0_play`. $27.82 on six A10 boxes.

**Setup.** The oracle (true state in, same loss and cases) with (a) 4×,
16×, 64× the play episodes, collected state-only, and (b) the single MLP
replaced by a predictor over six entities and their pairs (`slots`;
`slots_rel` is also handed relative positions). One seed. Pre-registered:
≥ 90% of held-out events = adequate.

| arm (seed 0) | play data | events, held-out | events, training episodes | follows a changed action |
|---|---|---|---|---|
| unstructured (reference) | 1× | 56.6% | 92.7% | 69.3% |
| unstructured | 4× | 67.9% | 82.3% | 71.2% |
| unstructured | 16× | 74.9% | 76.8% | 69.6% |
| unstructured | 64× | 75.7% | 73.4% | 67.6% |
| unstructured, 3× steps | 64× | 79.2% | 78.9% | 69.4% |
| unstructured, 5× parameters | 64× | 77.4% | 75.9% | 68.8% |
| structured + relative positions | 1× | 80.0% | 86.2% | 79.9% |
| structured | 16× | **85.4%** | 86.1% | 76.8% |
| structured + relative positions | 16× | 85.3% | 86.1% | 76.6% |

- **None adequate; all partial.** No second seeds were run.
- **Data closes the generalisation gap** (36 → 14 → 2 → 0 points) and
  then stops near 75%; more steps or a larger MLP add 2–4 points.
- **Structure is the larger lever:** at the present data it beats the
  unstructured predictor at 64 times the data, and it is the first thing
  to move "follows a changed action" (69% → 77–80%; grip flip 54% →
  66–69%).
- **The structured run without relative positions at 1× failed** (training
  collapsed at step 55,000); that cell is missing, not low.
- **What is left** is mostly one event: which object the gripper takes
  when it closes (a 0.5-u threshold the position regression averages
  across).
- **Still true state only.** Whether a pixel model can form the slots
  is untested.

## R9 state-oracle probe — the adopted predictor on true simulator state — **READ 2026-11-18: STALLS. THE PIXEL LATENT IS NOT THE LIMIT; WITH A PERFECT STATE THE PREDICTOR MEMORISES TRAINING EVENTS (93%) AND DOES NOT GENERALISE THEM (57–59%) (R9 open: direction is the user's decision)**

**Records:** design amendments #11–#13; `research/artifacts/r9d_oracle.py`
(an evaluation reference under a scoped exception to the `priv_state`
rule; never a model of record), `r9d_read.json`, `r9d_read_extra.json`;
runs `runs/r9/oracle`.

**Setup.** Step 1c's adopted predictor, loss, data and seeded batches,
with the image encoder replaced by an MLP on the simulator's true
state (positions, velocities, shapes, latch). Pre-registered: held-out
play events ≥ 90% = the latent is the limit; ≤ 65% = the predictor or
its loss is.

| arm (seed 0) | events, held-out | events, training episodes | follows a changed action |
|---|---|---|---|
| pixel model (`step_wide`) | 50.5% | 58.2% | 66.8% |
| oracle | 49.5% | 61.3% | 66.7% |
| oracle, targets every step | 51.4% | 68.7% | 67.6% |
| oracle, batch 512 | 54.1% | 69.6% | 69.4% |
| oracle, batch 512, lr 3e-4 | 56.6% | 92.7% | 69.3% |
| oracle, 360k steps | 58.8% | 87.9% | 70.0% |

- **STALLS:** oracle, two seeds pooled, 49.8% of 5,010 event cases
  (pixel model 50.9%, p = 0.057). True state buys nothing.
- **Step 1c's "failure to fit" was a training budget.** Given more
  samples the oracle fits its training events and still misses four
  in ten on new episodes: it learns trajectories, not contact rules.
- Opening or closing the gripper is followed 52–55% in every arm.
- Play episodes replay exactly from their recorded actions, so the
  futures are fully determined by the oracle's input.
- Not separated: more interaction data, or a predictor structured
  over objects. Both can be tried on the oracle first (about $2 a run).

**Cost.** Two single-A100 boxes, 3.63 h in all, $7.23. Program ≈ $390 of $500.

## R9 step 1c — a predictor pilot on the play data — **READ 2026-11-18: NO MODEL FOR EVERY VARIANT; A PER-STEP PREDICTOR AND A WIDER ONE BOTH HELP AND STACK, BUT THE MODEL MISSES FOUR IN TEN EVENTS EVEN ON ITS OWN TRAINING EPISODES (R9 open: a free state-oracle probe proposed)**

**Records:** design amendments #8–#10; `research/artifacts/r9c_read.json`
(script `r9c_read.py`), head-to-head `r9c_h2h_*.json`, jobs
`r9c_jobs.py`; runs `runs/r9/wm/c_<variant>_s{0,1}`.

**Setup.** Step 1b's PLAY data, loss and bars; only the predictor
changes. Four variants, two seeds each, 120k steps: one control step
per application (`step`), the same three layers of 512 wide
(`step_wide`), the same with targets every 4 steps (`step_dense`),
and the old 8-step jump made wide (`jump_wide`). Baseline: step 1b's
`jump` runs. Primary read: events on held-out play (a moving object
that is free, in contact or released; within 2 u at 8 steps).

| | `jump` (1b) | `step` | `step_dense` | `jump_wide` | `step_wide` |
|---|---|---|---|---|---|
| parameters (predictor) | 138k | 132k | 132k | 669k | 659k |
| held-out play events (primary) | 39.6% | 45.6% | 46.9% | 46.4% | **50.9%** |
| follows a changed action (bar 85%) | 61.4% | 64.8% | 64.1% | 65.9% | **67.9%** |
| invents no change (bar 95%) | 70.3% | 68.7% | 69.7% | 67.1% | 68.0% |
| one chunk, moved within 2 u (bar 95%) | 79.9% | 82.0% | 82.0% | 83.8% | 84.2% |
| 32-step roll, moved within 3 u (bar 90%) | 90.9% | 91.8% | 91.5% | 91.9% | 92.5% |

- **Verdict: NO MODEL for every variant** (no bar newly met). Every
  variant beats the baseline on both pre-registered reads (pooled
  p < 1e-11, each seed p < 1e-4); **`step_wide` is adopted**.
  (The first two rows pair seeds 0 and 1; `jump`'s bar rows are
  step 1b's three seeds.)
- Per-step and width each add about five points on events and stack
  (`step_wide` over `jump_wide`: p = 8e-14; over `step`: p = 1e-20).
  Denser targets add nothing. Five times the parameters bought five
  to seven points against a bar forty away.
- **The shortfall is a failure to fit.** On 300 of its own training
  episodes `step_wide` gets 58.2% of events (held-out 50.5%). A
  quarter of event forecasts cover less than half the true motion:
  the model hedges between "it moves" and "it stays".
- Opening or closing the gripper is followed 54–55% of the time in
  every variant; holding still 91%, mirrored motion 73%.
- Not separated by this run: whether the latent lacks what the
  dynamics need (the encoder is only asked for positions) or an MLP
  regression cannot learn them from any state. A state-oracle probe
  (free, local) would separate them.

**Cost.** One 8×A100 box, 1.696 h, $27.00. Program ≈ $383 of $500.

## R9 step 1b — the same model on play data — **READ 2026-11-17: NO MODEL AGAIN; PLAY IS A LEVER BUT THE PREDICTOR DOES NOT LEARN CONTACT, RELEASE OR FLIGHT EVEN ON ITS OWN TRAINING DISTRIBUTION (R9 open: step 1c, a model-class pilot, proposed)**

**Records:** design amendments #5–#7; `research/artifacts/r9b_read.json`;
play policy `toy_wm/data/play.py`; runs `runs/r9/wm/play*_s*`,
corpora `runs/r9/{play_a,play_b,e_play}`.

**Setup.** Step 1's model and bars. PLAY arm: step 1's COV data plus
1,000 shaken play episodes and 600 play episodes started from
mid-task teacher states (6,400 episodes, about half play); PLAYONLY:
the play episodes alone. 120k steps, 3 seeds each.

| bar | need | PLAY | step 1 (COV) |
|---|---|---|---|
| read-out, disturbed set | 99% | 99.7% (met) | 98.6% |
| one chunk: moved within 2 u / still within 1 u | 95% / 99% | 79.9% / 95.9% | 77.1% / 93.5% |
| 32-step roll: moved within 3 u / still within 1.5 u | 90% / 98% | 90.9% (met) / 94.9% | 87.2% / 90.8% |
| identity, close pairs | 99.5% | 97.5% | 97.5% |
| follows a changed action | 85% | 60.7% | 50.6% |
| invents no change | 95% | 70.3% | 59.8% |

- **Verdict: NO MODEL.** PLAY beats COV on action-following (7,395 vs
  6,166 of 12,189, p = 6e-138); PLAYONLY is worse than PLAY on every
  bar.
- On teacher and policy episodes alone the rollout bars would be met
  (97.5% / 99.1%) and the one-chunk bars just missed (92.6% / 98.8%);
  the disturbed set stays at 57.9% / 62.4% for moving objects.
- **Held-out play, the model's own training distribution:** moving
  objects within 2 u at 8 steps 69.6% — carrying 96%, but contact
  onset, pushes and releases 38–40%. The predictor (one 8-step jump
  by a small MLP) does not learn event dynamics; more data of this
  kind is not the remedy.

**Cost.** One 8×A100 box, 0.917 h, $14.60. Program ≈ $356 of $500.

## R9 step 1 — a grounded world model, measured as a model — **READ 2026-11-17: NO MODEL BY THE PRE-REGISTERED BARS; A STABLE PREDICTOR OF DEMONSTRATED BEHAVIOUR THAT DOES NOT TRACK THE ACTION; COVERAGE IS A LEVER (R9 open: step 1b proposed)**

**Records:** design `research/2026-11-17_r9_design.md` (amendments
#1–#4; #4 is the read); `research/artifacts/r9_read.json` (script
`r9_read.py`), chain `r9_all.sh` + `r9_jobs.py`; runs in `runs/r9`
(not yet archived: R9 is open).

**Setup.** From two frames, proprioception and the next 8 executed
actions, predict every object's position 8 steps on; longer horizons
by rolling on its own output. 441,963 parameters, from scratch, 80k
steps, 3 seeds. Arms of 4,800 episodes: COV (1,500 teacher episodes
with random action bursts) and DEMO (demonstrations only). Scored on
teacher, policy and disturbed-policy episodes of the held-out suite
and on 1,500 counterfactual anchors where the simulator ran five
different action sequences.

**Bars (COV, three seeds pooled; every seed had to meet every bar).**

| bar | need | got |
|---|---|---|
| read-out of the current frame, disturbed set | 99% | 98.6% |
| one chunk ahead: moved within 2 u / still within 1 u | 95% / 99% | 77.1% / 93.5% |
| 32-step roll: moved within 3 u / still within 1.5 u | 90% / 98% | 87.2% / 90.8% |
| identity, close pairs | 99.5% | 97.5% |
| median moved error at 8 / 16 / 32 steps | ≤ 2.8 / 3.5 / 5.9 u | 0.45 / 0.40 / 0.40 u (met) |
| follows a changed action | 85% | 50.6% |
| invents no change | 95% | 59.8% |

- **Verdict: NO MODEL.**
- **The roll is stable** (the parent's collapse does not reproduce):
  median error does not grow from 8 to 48 steps; open loop over a
  whole episode the commanded object ends within 5 u on 96.1%.
- **It fails on the disturbed set** (moved within 2 u at 8 steps:
  52.6%, against 91.2% on teacher and policy episodes) **and on
  changed actions** (recorded continuation median 0.25 u, alternatives
  0.84 u; grip flip 36%, transplant 35%).
- **Coverage is a lever:** COV 6,166 vs DEMO 4,344 of 12,189
  action-following hits (p = 2e-234).
- Never-demonstrated pairings forecast worse than trained ones
  (78.6% against 96.3%) under the same physics: the model learned the
  demonstrated behaviour more than the dynamics.

**Cost.** One 8×A100 box, 0.824 h, $13.11. Program ≈ $341 of $500.
