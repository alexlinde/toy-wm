# RESULTS — world-model phase (from 2026-11-17)

Headline numbers per rung, newest first. The VLA phase (R0–R8, closed
2026-11-17, tag `vla-v1`) is in `archive/vla/RESULTS.md`.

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
