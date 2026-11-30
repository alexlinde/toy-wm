# RESULTS — world-model phase (from 2026-11-17)

Headline numbers per rung, newest first. The VLA phase (R0–R8, closed
2026-11-17, tag `vla-v1`) is in `archive/vla/RESULTS.md`.

**Project finished 2026-11-23 (tag `wm-v2`); raw run outputs deleted on
the owner's decision.** `runs/` and the bucket's earlier run datasets
(`toywm_runs_r0r5`, `toywm_r6`, `toywm_r7`, `toywm_r7b`, `toywm_r7c`,
`toywm_r8`) no longer exist, so the `runs/...` paths cited below and
in the designs are provenance, not files. Kept, in
`gs://toy-wm-artifacts/toy-wm/datasets/` and locally in
`runs/_essentials/` (its README lists the contents):
- `toywm_essentials:v0` — the checkpoints of the three tagged systems
  (`wm-v2` with all seeds of its models and the stage-1 checkpoints,
  `wm-v1`, `vla-v1`), the browser exports as deployed, and the read
  summaries, status files and manifests of R8 phase 4 and R9, at their
  original paths. 104 files, 312,912,339 bytes, manifest sha256
  `07fdbabd…779aaab9`; **verified 104/104 files**.
- `toywm_human_demos:v0` — the two demonstrations recorded by hand on
  the page (R9 #22, `runs/human`). 6 files, manifest sha256
  `bfecd2f3…26fef451`; **verified 6/6 files**.
Everything else (corpora, census episodes, sheets, other arms) can be
regenerated from the repo at GPU cost.

**Evidence files removed from the tree 2026-11-30 (clean-up).** The read
JSONs, readers, job generators and chains of closed rungs are no longer in
`research/artifacts/`; the paths cited below and in the designs resolve at
tag `wm-v2` (`git show wm-v2:research/artifacts/<file>`). What made
and measured the live system is rewritten as plain scripts in `recipe/`
(`scripts/r6_sheets.py` is now `scripts/episode_sheets.py`). Also at the tag
only: the flat predictor variants of amendment #8, the state oracle
(`r9d_oracle.py`) and the chooser's `kin` / `oracle` / `ens` forecasts; the
chooser itself (`r9h_chooser.py`) is now `toy_wm/wm/chooser.py`.

## R9 stacking — a third kind of destination, new scene questions, world v6 — **READ 2026-11-23: STACKING WORKS (592 OF 600 FRESH SCENES ON THE PAGE'S SEED, 1,782 OF 1,800 OVER THREE); NO REGRESSION ON THE EARLIER TASKS; UNSTACKING DEMONSTRATIONS LIFT TAKING A PILE APART FROM 2,706 TO 3,172 OF 3,240; THE PAGE RUNS `stku100_s0` + `r9t_lang_s2` + `r9t_slots_s0`**

**Records:** design amendments #44 (design, bars), #45 to #47 (world
v6 replay, truth extension, corpora), #48 (first arm's read, the
unstacking bar), #49 to #51 (`stk100` adopted and on the page), #52
(`stku100` replaces it), #53 (final reads); chains
`research/artifacts/r9t_chain.sh`, `r9t_lang_chain.sh`,
`r9t_wm_chain.sh`, `r9t_fin_chain.sh` with their `_jobs.py`; readers
`r9t_read.py`, `r9t_read2.py`, `r9u_replace_rule.py`; runs under
`runs/r9t` and `runs/r9u`; sheets `runs/r9t/eyes_*`, `runs/r9u/eyes`.

**What was built.** World v6: a block has a flat top (a ball or a
block rests on a block; nothing rests on a ball). A destination "on
the other object" (24 pairings; the 4 never-trained ones unchanged),
a teacher for it (2,000 of 2,000 at its gate), a 600-scene stack
suite. The language layer gains stack instructions, a refusal with
its reason, and the questions "what is on" and "is ... on". The
policy is a second stage of 100,000 steps from the grown stage-1
checkpoint on stage 1's data plus take-over, pedestal-start, stacking
(1,200 + 400 from awkward starts) and 400 unstacking demonstrations.
Three seeds of each model; predictor retrained on 8,250 episodes.

**Bars (#44, #48) and the policy** (`stku100`, seeds 0 / 1 / 2;
control = the policy before stacking):

| census | need | got |
|---|---|---|
| fresh stacking (600) | 540 per seed | 592 / 599 / 591 |
| trained rows (850) | pooled not lower by > 1.0 point | 845 / 848 / 845; +8 / -7 |
| never-demonstrated rows (230) | same | +4 / -4 |
| near-miss starts (218) | same | 218 / 218 / 218 |
| pedestal starts (720) | same | 691 / 704 / 697; +0.97 points |
| on top of the other (1,080) | pooled not lower by > 2.0 | 1,053 / 1,079 / 1,040; +13.67 points |
| stacking while shoved (600) | no bar | 462 / 537 / 473 |

- **All bars met; seed 0 ships** (median by trained rows).
- **Training length is a lever:** at 40,000 steps one seed left
  finished-looking piles alone (668 of 1,080 on top); 100,000 steps
  without unstacking demonstrations gave 878 / 950 / 878.
- **Unstacking demonstrations are a lever with a price** (#52, same
  length, three seeds pooled): on top 3,172 against 2,706 of 3,240;
  stacking while shoved 1,472 against 1,534 of 1,800; under the
  other 2,826 against 2,880; disturbed 2,986 against 3,030; fresh
  stacking 1,782 against 1,791. Adopted under a rule fixed before
  the read. The rule's script first cut six-instruction censuses to
  one instruction per scene; on that subset one clause failed, on
  the full censuses all are met (#52 states both).
- **Language layer** (seed 2, on the shipped policy's episodes):
  every earlier task within 0.5 points of its figure; stack
  instructions 1,969 and 1,961 of 2,000 (trained and unfamiliar
  phrasings), refusals 839 of 855, the new questions 1,503 of 1,503
  and 1,497 of 1,497.
- **Whole system:** 1,018 of 1,024 trained rows against 1,019 for
  instruction ids; stacking 592 of 600 typed, the same as ids; false
  done 3 of 3,072 over three language seeds.
- **The switch helps and stays** (three seeds pooled, learned
  forecast against none): disturbed +2.84 points, on top +1.60,
  stacking while shoved +5.61; it recovers 67%, 95% and 81% of the
  simulator's gain.
- **Predictor** on the shipped policy's episodes: moved objects
  within 2 u at 8 steps 94.9% ordinary, 68.4% arranged starts, 99.9%
  stacking.
- **A truth rule had to change (#45):** a block carrying another
  object never read as settled under the old rule; it is now tested
  on horizontal speed alone.

**Cost.** One 8xA100 box, 5 h 25 min, about $86. Program ≈ $535 of $600.

## R9 follow-up starts — a fine-tune for objects that start on the pedestal — **READ 2026-11-21: ADOPT (`FT-PED`, SEED 0: 689 OF 720 PEDESTAL STARTS AGAINST 482; NO OTHER CENSUS LOWER ON SEED 0); THE ARM THAT ADDS STACK DEMONSTRATIONS IS NOT ADOPTED**

**Records:** design amendments #33 to #36 (the gap, the teacher
`auto4_v3`, the baseline, the pre-registration), #37 (read);
`research/artifacts/r9p_chain.sh`, `r9p_jobs.py`, `r9p_read.py`,
`r9p_sync.md`; runs and read under `runs/r9p` (`read.json`); sheets
`runs/r9p/eyes`.

**Test.** From `base_s<k>` at 274k, 40,000 steps, the take-over
recipe plus one train-only set: `FT-PED` = 400 teacher episodes with
the instructed object starting on the pedestal; `FT-PT` = those plus
200 stacked-start episodes. Seeds 0, 1, 2; control `p4_take_s<k>`;
ten censuses per policy; words fixed before training.

| census (feasible) | control s0 | `FT-PED` s0 | `FT-PT` s0 |
|---|---|---|---|
| object starts on the pedestal (720) | 482 | **689** | 686 |
| held-out, calm (1,080) | 1,077 | 1,074 | 1,076 |
| disturbed (1,080) | 999 | 997 | 977 |
| object starts on the other tile (705) | 702 | 699 | 697 |
| other object parked on a place (797) | 796 | 793 | 797 |
| stacked, instructed on top (1,080) | 928 | 931 | 1,027 |
| stacked, instructed underneath (1,080) | 951 | 932 | 909 |
| destination occupied (785) | 762 | 763 | 770 |
| against the wall (606) | 580 | 578 | 581 |

- **`FT-PED`: ADOPT.** Pedestal starts +28.8, +18.3, +28.3 points on
  the three seeds; no other census lower at p < 0.05 on seed 0.
- **`FT-PT`: NOT ADOPTED.** Stacked starts gain 6 to 9 points on every
  seed, but the disturbed census (p = 0.035) and stacked-underneath
  (p = 1e-4) are lower on seed 0.
- **Beside the words.** Pooled over three seeds `FT-PED` is 2 points
  lower than the controls on stacked-underneath, wall and parked starts
  (parked nearly all one seed) and 0.3 lower on the held-out census;
  seed 0 alone shows none of these.
- The policy now pushes most objects off the pedestal on the tiles'
  side (539 of 720, 523 solved) where the control carried (482) or
  pushed off the wall's side (181, 15 solved).
- **The switch with the new policy (#38, #39): LEARNED CHOOSER
  HELPS.** Three seeds pooled: disturbed +151 / −105 (+1.4 points,
  p = 0.0048; simulator +4.2), stacked starts +332 / −156 (+5.4,
  p = 1e-15; simulator +9.5). With the page's own pair the disturbed
  set is 44 gained and 40 lost. VM, no spend; `runs/r9q`.
- **The whole system with the new policy (#39, #40): no regression.**
  Shipped pair 1,020 of 1,024 trained rows against 1,021 for
  instruction ids (p = 1.0); false done 1, missed done 0, wrong pair
  0; two instructions 252 of 272; unfamiliar phrasings 692 of 694.
  Pooled over three language seeds 3,060 against 3,063 and 759 of
  816. VM, no spend; `runs/r9r`.
- **The page runs `ft_ped_s0` from 2026-11-21** (#40).

**Cost.** Three 1×A100 boxes, 1.549 h each, $9.25. Program ≈ $449 of $600.

## R9 phase 2 — the chooser with the pixel forecast, replicated — **READ 2026-11-20: LEARNED CHOOSER HELPS (DISTURBED +1.5 POINTS, STACKED STARTS +4.8, THREE POLICY SEEDS; THE SIMULATOR GIVES +4.1 AND +10.5); THE PAGE GETS A LOOK-AHEAD SWITCH**

**Records:** design amendments #30 (pre-registration), #32 (read);
`research/artifacts/r9n_chain.sh`, `r9n_read.py`, `r9n_eyes.py`; runs
and read under `runs/r9n` (`read.json`); sheets `runs/r9n/eyes`. VM CPU,
no spend.

**Test** (K = 8 plans per re-plan, 8-step score; `slots` seed 1, which
had not been used as a chooser; policy seeds 0, 1, 2; 1,080 scenes
each; against no chooser on the same scenes).

| scenes | pixel forecast, gained / lost of 3,240 | points | simulator, gained / lost | points |
|---|---|---|---|---|
| disturbed | 154 / 105 (p = 0.003) | +1.5 | 171 / 37 | +4.1 |
| `top` starts | 327 / 173 (p = 5e-12) | +4.8 | 398 / 58 | +10.5 |

- **HOLDS on both sets** (p < 0.01 pooled and higher on each policy
  seed): **LEARNED CHOOSER HELPS**.
- The pixel forecast gets 37% (disturbed) and 45% (`top`) of the
  simulator's gain, and loses scenes the plain policy solves.
- On disturbed scenes the result rests on the pooled count: per seed
  53 / 47, 34 / 21, 67 / 37.
- `slots` seed 0 (the copy the page ships; reported, not the test):
  146 / 105 (+1.3 points, p = 0.011) and 311 / 162 (+4.6). With policy
  seed 0 alone, the page's pair: 45 / 49 on disturbed scenes (no gain;
  #29's box run of the same pair was 59 / 31) and 97 / 64 on `top`.
- Sheets (10 gained and 10 lost per set, policy seed 0): the chooser's
  failures are the plain policy's kinds; nothing new to it was seen.

**Page.** A "Look ahead" switch (off by default) runs the chooser in
the browser with `slots` seed 0 and draws the instructed object's
forecast under each of the 8 plans; `/model` has a section on the
predictor and the look-ahead.

## R9 phase 1 — the structured predictor from pixels, and the policy on arranged starts — **READ 2026-11-19: PREDICTOR PARTIAL (58% / 57% OF HELD-OUT EVENTS, FLAT 52%, TARGET 70%); FORECAST GOOD ON ORDINARY EPISODES, POOR ON STACKS; FINE-TUNE NOT ADOPTED (GAINS ON `top`, COLLAPSES ON `occupied`); CHOOSER WITH THE PIXEL FORECAST MEASURED AT ABOUT HALF THE SIMULATOR'S GAIN (replication registered, #30)**

**Records:** design amendments #28 (pre-registration), #29 (read), #30
(phase 2 registered); `research/artifacts/r9m_chain.sh`, `r9m_jobs.py`,
`r9m_read.py`; runs and reads under `runs/r9m` (`read_policy.json`,
`read_wm.json`, `read_chooser.json`); sheets `runs/r9m/eyes`. One
8×A100 box, 82 minutes, $21.82.

**World model** (corpus D: 7,900 episodes with arranged starts; 120,000
steps).

| arm | held-out play events (8 steps, within 2 u) | forecast of moved objects, ordinary episodes | same, arranged starts |
|---|---|---|---|
| `slots` from pixels, seed 0 | 58.3% | 95.2% | 54.9% |
| `slots` from pixels, seed 1 | 56.9% | 94.9% | 54.3% |
| flat (`step_wide`), seed 0 | 52.4% | 95.2% | 54.2% |
| structured, on true state (#17, for scale) | 80.0% | | |

- **PARTIAL:** above the flat model (560 gained / 301 lost, p = 8e-19),
  below the 70% target on both seeds.
- **NOT DISPLAYABLE** on the pooled bars; on the policy's ordinary
  episodes alone both seeds pass (read-out 99.9%, moved 95%, still 99%).
- On stacks the commonest miss is moving the wrong one of the two
  objects when the gripper takes one.

**Chooser, measured** (K = 8, 8-step score, policy of record, `slots`
seed 0; no word registered).

| scenes (1,080 each) | no chooser | pixel forecast | simulator |
|---|---|---|---|
| disturbed | 999 | 1,027 (p = 0.004) | 1,051 |
| `top` starts | 928 | 979 (p = 0.0002) | 1,041 |

**Policy second stage with the arranged teacher sets** (`FT-CALM`, three
seeds, each against its control on the same box).

| census | seed 0 | seed 1 | seed 2 | pooled |
|---|---|---|---|---|
| `top` (1,080) | 928 → 1,054 | 999 → 1,071 | 882 → 967 | +8.7 points, p = 3e-37 |
| `under` (1,080) | 951 → 910 | 951 → 1,032 | 907 → 876 | +0.3, p = 0.76 |
| `wall` (606) | 580 → 589 | 589 → 598 | 576 → 580 | +1.2, p = 0.039 |
| `occupied` (785) | 762 → 379 | 529 → 587 | 438 → 390 | −15.8, p = 6e-32 |
| held-out (1,080) | 1,077 → 1,074 | 1,078 → 1,078 | 1,076 → 1,062 | −0.5, p = 0.003 |
| disturbed (1,080) | 999 → 984 | 1,033 → 1,042 | 975 → 946 | −1.1, p = 0.07 |

- **PARTIAL by the registered words, not adopted.** The policy of
  record stays `p4_take_s0`.
- **The recipe is unstable on `occupied`:** the three control seeds
  score 97%, 67%, 56%; failures are the gripper hovering and never
  descending.
- Adding the shaken sets (`FT-ALL`) beats `FT-CALM` on the disturbed
  census (1,011 against 984, p = 0.007) but not the control (999).

## R9 chooser and phase 0 — the policy's own candidates scored by a forecast — **READ 2026-11-19: THE SIMULATOR AS CHOOSER HELPS (K = 8: 1,050 OF 1,080 DISTURBED SCENES AGAINST 1,003); NO LEARNED FORECAST ON TRUE STATE DOES; 2,290 TEACHER EPISODES FROM ARRANGED STARTS COLLECTED**

**Records:** design amendments #18–#27; `research/artifacts/r9g_streams.py`,
`r9h_chooser.py`, `r9h_chooser_k{4,8}.json`, `r9i_*.json`,
`r9k_gates.json`; runs `runs/r9/chooser`, `runs/r9/arr`, `runs/r9/arr0`.
VM CPU, no spend.

| chooser's forecast (K = 8, 1,080 disturbed held-out scenes; mean single stream 1,003.4) | successes | word |
|---|---|---|
| simulator, 16 steps | 1,050 | HELPS |
| simulator, 8 steps | 1,053 | HELPS |
| hand-written motion, no contact | 1,024 | MARGINAL |
| structured predictor on true state | 1,020 | MARGINAL |
| the same, 8-step score | 1,032 | MARGINAL |
| unstructured predictor on true state | 1,001 | NO HELP |
| three structured predictors, most pessimistic | 1,012 | NO HELP |

- The look-ahead that pays is short (8 steps lose nothing).
- **Data round (#22–#24):** teacher `carry4_v2` from starts against a
  wall, stacked on top, underneath, and with the destination occupied,
  calm and shaken: 2,290 usable episodes.
- **Policy of record on arranged starts (#26, VM):** wall 95.2%, top
  86.1%, under 87.9%, occupied 97.8%.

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
(deleted 2026-11-23, see the note at the top).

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
