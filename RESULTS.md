# RESULTS — world-model phase (from 2026-11-17)

Headline numbers per rung, newest first. The VLA phase (R0–R8, closed
2026-11-17, tag `vla-v1`) is in `archive/vla/RESULTS.md`.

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
