# RESULTS — headline numbers per rung
(created at R0 close, 2026-08-20, per SPEC §6)

## R5 — the step-up memo — **CLOSED: THE LADDER IS COMPLETE**
   (2026-08-22)

research/2026-08-22_r5_stepup_memo.md — the written recipe (trunk
with attribute-reconstruction aux as the non-negotiable ingredient;
head by demonstrator-ambiguity regime; goal-in-pixels with a
success-template cue; 10² pure-teacher demos; the instrument pair as
standing method), the seven measured boundaries, the frontier map as
this ladder reads it, and the pre-registered w2 step-up design
(S1 probes → S2 minimal flat retry with a ≥60%-where-G2-measured-0
bar → S3 compressed ladder). Program: ~$72 of $150–200; 2 falsifiers
fired, 1 resolved positive; every negative priced. R5 closes the
project per SPEC §2.

## R4.5 — the binding ladder — **CLOSED: B10 SUPPORTED (revised form)
   — supervised binding transforms variable binding (p≈0, +45 median
   scenes, clears R4's floor); availability alone is NULL; mechanism
   confirmed by the decodability instrument** (2026-08-22)

Design: research/2026-08-22_r45_design.md (+ amendments). Read:
research/artifacts/r45_read.json; probes: r45_probes.json. 27 dp runs:
{ssm control, ssm_feat (+0.13M per-keypoint descriptors), ssm_aux
(+0.01M attribute-reconstruction head, weight 0.1, discarded at
deploy)} x {T1 landmark, T2 static-convention, T3 = R4's marker task
on the SAME XL corpus} x 3 seeds. Teacher v3 (composite push/carry
with wall-pinned grab-and-move and near-miss re-engage; 72/72 smoke;
15% recovery-state spawns in T1/T2 corpora).

| cell (med) | T1 /36 | T2 /36 | T3 trained /180 | T3 held-out /36 |
|---|---|---|---|---|
| ssm | 25 | 28 | 113 (63%) | 18,29,26 |
| ssm_feat | 27 | 24 | 113 (63%) | 29,27,27 |
| **ssm_aux** | 27 | 23 | **158 (88%)** | 32,25,6 |

**Findings (paired exact McNemar, pooled 3 seeds):**
1. **The auxiliary transforms variable binding:** T3 aux vs control
   +194/−49 (p≈0); aux vs feat +184/−54 (p≈0); trained-cell medians
   63% → 88%, every aux seed 87–94% — clearing the 80% floor that
   killed R4, with 0.01M params discarded at deploy. Eyes: the
   wrong-object class is GONE; residue = near-misses + carry-stalls.
2. **Availability is NULL:** feat vs control p=0.32 on T3 despite the
   attributes sitting in its input descriptors. B10's verb is wrong as
   drafted — binding must be SUPERVISED, not merely supplied: action
   gradients do not select available information.
3. **The instrument confirms the mechanism exactly:** binding
   decodability from trunk features — ssm 0.59–0.62 (= chance),
   ssm_feat 0.62–0.68, **ssm_aux 1.00/1.00/1.00** — the
   pre-registered decodability↔success correlation in its sharpest
   possible form.
4. **T2 measured a different thing than designed** (recorded
   deviation): the fixed color convention is STATIC binding, solvable
   by color-selective keypoints — no trunk separation (aux trend
   −26/+14, p=0.08 = a mild supervision tax). The strict B10
   condition ("both binding tasks") is void; binding discrimination
   lives entirely in per-scene VARIABLE binding. Static vs variable
   binding is itself a finding.
5. **T1 missed its 80% floor for every trunk** (~70–80%, clustered):
   landmark goals cost ~20 points vs R1's self-binding marker, and
   the failure profile is a wall at 3.0–3.3 u (46/54 in (3,6]) — the
   marker's success-template (object nested in outline) was doing
   endgame-precision work; a floor-level tile gives no distinctive
   "delivered" appearance. Goal-CUE GEOMETRY is worth ~20 points of
   endgame precision before any binding enters. (An earlier occlusion
   hypothesis was geometrically wrong — user-caught; tiles live in
   the ground band, objects rest above it.)
6. **Honest caveat — the supervision's prior leaks:** aux held-out
   {32, 25, 6} is high-variance; aux labels only ever pair objects
   with commanded goals, and seed 2's trunk absorbed "o1 never goes
   to tile_b", collapsing exactly the novel combination. Supervised
   binding buys the trained distribution; its label statistics can
   constrain what "possible tasks" look like.
7. Sanity anchor: t3_ssm reproduced R4's marker_dp SCENE-FOR-SCENE in
   all three seeds (deterministic training) — the trunk was provably
   the only delta.

**THESIS consequences:** B10 SUPPORTED in revised form (supervision,
not availability); B4's objective family now has a measured +25-point
instance at 0.01M params; the scene-report convergence note
(2026-08-22) ties this to toy-cot's enumerate-then-reason and the
frontier's reasoning axis.

**Cost:** ≈ $9.75 (1×A100, 4.9 h, three concurrent trunk chains; both
prior ops pitfalls closed — .git shipped, sentinels observed). Program
spend ≈ $62 of $150–200.

## R4 — the channel rung — **CLOSED: RUNG KILL (pre-registered) with a
   located mechanism; B6 falsifier FIRED; compositional generalization
   CONFIRMED; the bottleneck probe-isolated to the TRUNK** (2026-08-22)

Design: research/2026-08-22_r4_design.md (+ amendments; #3 = the
mid-flight re-gate). Read: research/artifacts/r4_read.json. Probes:
research/artifacts/r4_probes.json (+ note 2026-08-22_perception_
binding_probes.md). World v3 (tiles; physics = v2 bit-exact). F4:
2 objects x 2 tiles x pedestal, instruction = (object, goal) — 6/scene,
held-out combination o1->tile_b excluded from ALL training. Wave 1
(l1, 100 demos/cell) was mooted by its own ceiling (marker 36%) and
re-gated mid-flight; wave 1' = dp + 300/cell (13 runs + guard).

| arm (dp/XL, /180 trained · /36 held-out) | trained (med) | held-out |
|---|---|---|
| marker (goal-in-pixels ceiling) | 98,118,113 → **63%** | 18,29,26 |
| tok-comp (object+goal tokens) | 42,46,48 → 26% | **9,7,13** |
| tape (8-frame demo prompt) | 44,46,47 → 26% | 4,5,5 |
| tok-flat (6-way id) | 43,44,42 → 24% | 3,4,8 |
| marker-l1-XL guard | 108/216 (50%) | — |

**Findings (paired exact McNemar):**
1. **RUNG KILL fired** (every channel arm < 40% trained): channel-borne
   tasking fails at this scale. All floors missed (ceiling 63% < 80%).
2. **Q1 — the price of the channel:** marker vs each channel ≈
   +230/−35, p≈0. Moving the task spec from pixels to ANY channel
   costs ~38 points.
3. **Q2 — B6's falsifier FIRED:** tape ≈ flat token on the never-
   trained combination (p=1.0) and LOSES to comp (p=0.0026); 14% «
   the 40% bar. In-context conditioning collapses into ordinary
   (weaker-than-compositional) conditioning at trainable toy scale.
4. **Q3 — compositional generalization CONFIRMED:** comp vs flat on
   the held-out combination +22/−8 (p=0.016) at trained-cell parity
   (p=0.55); comp's held-out rate ≈ its trained rate. Structure
   transfers; enumeration cannot. The marker ceiling does the held-out
   cell at ~72% of trained — goal-in-pixels composes for free.
5. **Q4 — dropout-trained NULLs degrade gracefully** (29–31/216 vs ~46
   channeled; R3's untrained NULL collapsed to 0/36): the delegation
   trap is closed by construction.
6. **Carrier: dp 63% vs l1 50% on identical data** — R2's expressive-
   head lever reappears under METHOD multimodality (the teacher's
   geometry-determined push-vs-carry choice), refining R1/R3 parity.
7. **PROBES (the mechanism):** (a) perception readout localizes
   object x to **0.15 u mean** from single 64 px frames — perception
   is NOT the constraint anywhere in the ladder (the R2/R3 "aliased at
   64 px" attribution is corrected on the record); (b) the commanded
   object is decodable from raw pixels at **100%** but from the
   trained trunk's cond vector at **60% = majority rate** — the
   SpatialSoftmax trunk extracts positions and DISCARDS attribute
   binding. R1–R3 succeeded on position proxies; F4 removed them.
   One result explains the wrong-object class, the ceiling, and the
   channel collapse. **The next lever is the trunk.**
8. Eyes: ceiling failures = wrong-object pick-places executed
   perfectly (argument-binding, the GEN-1.5 signature class); tape
   held-out successes are legitimate but mostly short-range geometry.

**Deviations:** wave-2 B7 rider skipped by user gate (R2 precedent —
few-shot-adapting a sub-floor recipe reads nothing); B7's shape
question remains open. Wave-1 (l1/500) seed-0 cells retained as
recorded diagnostics (marker 36%, tok-flat 9%).

**THESIS consequences:** B6 third family closed at toy scale
(falsifier); B1/B2 sharpened (head lever is regime-dependent on
DEMONSTRATOR-method multimodality); new representation-bottleneck
finding feeds the thesis revision (user-gated, in flight).

**Cost:** ≈ $16.70 (1×A100, ~8.4 h incl. ~$3.7 idle after a monitor
stall — RUNBOOK hourly-audit rule vindicated), cap $30. Program spend
≈ $52.

### R3 addendum — wave 3 (amendment #4a), closed 2026-08-22
Recovery-state lever on F2: spec_push2+rec vs twins +17/−14 (p=0.72,
nil); united+rec vs twins +18/−11 (p=0.26, positive trend); both
united-rec seeds clear the 18/36 F2 floor the twins missed (23, 22 vs
22, 16); no side-family regressions. Priced: targeted boundary-state
coverage joins uniform noise as a measured non-lever for F2's residual
— which probe 1 now re-attributes to BEHAVIOR (imitated disengagement
+ small-action floor), not perception.

## R3 — the breadth rung — **CLOSED: F2 floor missed; B5 CHALLENGED;
   first positive implicit-HL read; token-delegation finding**
   (2026-08-22)

Design: research/2026-08-21_r3_design.md (+ amendments). Read:
research/artifacts/r3_read.json. World v2 (owned bit-exact engine,
pymunk deleted — amendment #1). Families: F1 push / F2 push-push /
F3 pick-place, per-family heldout censuses (36 each). Corpora: 200
demos/family (plain + σ=0.05 noise sets). 24 runs across two waves
(dp carrier; l1 + noise arms wave 2). Carrier-arm cells, successes/36
(seeds 0/1/2, median bold in read JSON):

| cell | F1 | F2 | F3 |
|---|---|---|---|
| united-token (dp) | 33,30,34 · med 33 | 22,16,12 · med 16 | 34,31,31 · med 31 |
| specialists (dp) | 30,31,33 · med 31 | 25,20,22 · med 22 | 35,36,36 · med 36 |
| united no-token | 34,33,32 · med 33 | 23,20,19 · med 20 | 32,33,33 · med 33 |
| united iHL (null) | 32,34,31 · med 32 | 24,22,20 · med 22 | 35,33,33 · med 33 |
| united iHL (oracle) | 33,34,31 | 23,19,22 | 35,32,32 |
| l1-united | 35,33,34 · med 34 | 21,18,19 · med 19 | 30,32,32 · med 32 |
| united on noise corpora | 30,31,29 · med 30 | 20,17,22 · med 20 | 33,34,33 · med 33 |

**Findings (paired exact McNemar, 108 trials/contrast):**
1. **B5 CHALLENGED (Q1): specialists superior on 2 of 3 families at
   matched content.** F2: spec +32/−15 (p=0.019); F3: spec +12/−1
   (p=0.003, specialists near-ceiling 35–36/36); F1 parity (p=0.45).
   Breadth is NOT free at 600 demos / fixed capacity+steps —
   opposite sign to the parent's G1-(f). Underfit signature: united
   train loss ~0.0105 vs ~0.0066 single-family. Eyes localize the
   breadth tax: F2 = post-boundary idle/perseveration, incl. observed
   cross-family leakage (a LIFT at the stage boundary); F3 =
   place-point endgame fumbles (off-center release → re-grab
   oscillation). The tax lands on decision points and precision
   endgames, not on nominal-path control.
2. **Floors: F1 92% ✓, F2 44% ✗ (< 50%), F3 86% ✓.** No rung kill
   (no family < 40%). F2 remains the program's hard family — even
   specialists sit at 61%.
3. **First positive implicit-HL read (Q2):** iHL-null beats plain
   united on F2 +33/−17 (p=0.033); oracle ≈ null (p=0.86) → the gain
   is a TRAINING-TIME scaffold effect (π0.7 form: supervise stages,
   deploy null), not runtime stage information. Nil on F1/F3
   (p=1.0/0.30). Where R2 (2 stages, single task) measured nil, R3's
   richer stage structure pays on exactly the sequencing family —
   consistent with the structure-depth hypothesis. Modest
   significance; single family; B3 comes off notice but is not
   confirmed.
4. **The task token is redundant but TRUSTED (Q3 + confusion):**
   correct-token vs no-token ≈ parity everywhere (p≥0.11; no-token
   trends better on F2). But the confusion diagnostic shows
   delegation: wrong token collapses F2 to 2/36 (p=1e-05) and F3 to
   5/36 (p≈3e-09); eyes confirm right-skill-wrong-task in BOTH
   directions (push-servos into the pedestal base under tok0;
   latch-lift-hover on push scenes under tok2). F1 is immune (push =
   default behavior). Null-token cells are confounded — no task-token
   dropout was trained, so the NULL row is an untrained embedding
   (F3 0/36 overstates). Design rule exported to R4: channel dropout
   at train time is mandatory, or delegation is built in.
5. **Head regimes converge at multitask:** l1-united ≈ dp-united on
   all families (p≥0.18), with l1 far more stable on F2 ({21,18,19}
   vs {22,16,12}) and ~3× cheaper to train. R2's decisive dp lever
   does not transfer to the v2-world + teacher-v2 + pooled regime;
   attribution (capacity split vs reduced demo multimodality)
   unresolved — flagged as an open question, not a reversal of R2's
   within-regime record.
6. **DART noise lever (σ=0.05): nil everywhere** (p≥0.14) — the
   funded lever prices out as a clean negative at this scale.
7. **Stage-1 completion 31–35/36 across every F2 cell** — the failure
   mass stays post-boundary; multitasking did not change R2's
   mechanism, only its rate.

**THESIS consequences:** B5 annotated CHALLENGED at toy scale (the
central surprise of the rung); B3 annotated with its first positive
(training-time scaffold, structure-proportional); B1 gains the R3
regime-dependence wrinkle (l1 ≈ dp at multitask); B6 gains the
delegation mechanism note (redundant channels capture control).

**Cost:** ≈ $20.50 (1×A100 us-east-1, ~10.3 h, both waves; wave 2 run
as two concurrent chains — see RUNBOOK). Cap $50 (raised from $40
mid-flight, amendment #2). Program spend to date ≈ $35.

**Web:** https://toy-wm.vercel.app rebuilt for v2 — v1/R2 models
deleted (user directive); bit-exact TS engine replaces the approximate
browser physics; united dp (seed 1, median) + l1 (seed 2, median)
selectable across all three families; a token-override control
reproduces the delegation finding live in the browser.

## R2 — the sequencing rung — **CLOSED: bar missed, decisive ingredient
   read** (2026-08-21)

Design: research/2026-08-21_r2_design.md (+ amendments). Read:
research/artifacts/r2_read.json. Task: push_push_v1 (two-stage
conjunctive), suite_r2_heldout_v1 census (36), bar ≥25/36 each of 3
seeds. Corpora: 200 primary (deterministic order) + 200 secondary
(seeded-coin order). 21 runs across two pre-registered waves.

| cell | seeds (of 36) | med | stage-1 done |
|---|---|---|---|
| l1 × primary | 14, 16, 15 | 15 | 28–31 |
| l1 × secondary | 11, 21, 17 | 17 | 27–31 |
| **dp × primary** | 20, 26, 29 | **26** | 32–36 |
| **dp × secondary** | 26, 25, 23 | **25** | 31–34 |
| l1+stage-token × primary (null) | 21, 16, 13 | 16 | 29–34 |
| … same ckpts, oracle token | 17, 22, 20 | 20 | 30–34 |
| l1+stage-token × secondary (null) | 16, 17, 19 | 17 | 28–34 |
| … oracle | 18, 18, 18 | 18 | 31–33 |
| l1 chunk-32 × primary | 14, 13, 11 | 13 | 22–31 |

**Findings (paired exact McNemar, 108 trials/contrast):**
1. **G2-(ii) transfers, softened:** flat BC completes stage 1 at
   ~85% but converts only ~42% of episodes — the boundary is the
   binding failure, not perception or single-stage control. Eyes:
   the failure is a POST-BOUNDARY IDLE TRAP — after stage 1 the
   policy retreats (imitating the teacher's disengage) and parks, or
   leaves stage 2 one nudge short; at 64px/2 frames, "go start stage
   2" and "all done, hold" are nearly aliased.
2. **The expressive head is THE sequencing lever at this scale:**
   dp vs l1 +43/−13 (p=7e-05) primary, +34/−9 (p=2e-04) secondary.
   R1's head-parity inverts exactly where the theory says: the
   boundary reintroduces same-obs-different-action mass. dp's
   residual failures are endgame-precision parks, not boundary
   misses.
3. **Order ambiguity is a non-factor** (secondary ≈ primary for both
   heads, p=0.68): the episode-level order latent self-resolves once
   the effector commits.
4. **Implicit HL (π0.7-form stage token, l1 carrier) measured ≈ nil:**
   null-token ≈ plain l1 (p=0.51); oracle ≈ null (p=0.12 primary /
   0.80 secondary). The parent's Ln lift did NOT reproduce at this
   scale/form. Lever (d) commitment/hysteresis stayed unfunded per
   its pre-registered rule (oracle did not decisively beat null).
5. **Longer chunks hurt:** T_p=32/T_a=16 trends below plain (p=0.37)
   and damages stage-1 itself (22–31 vs 28–31) — the BID
   reactivity trade-off, measured.
6. **No cell passes the bar; kill condition clears easily** (dp
   medians 25–26 ≥ 18): R2 closes as a priced partial — end-to-end
   two-stage sequencing at 200 demos reaches ~70% with a diffusion
   head and no hierarchy machinery, and the deficit is concentrated
   in boundary re-engagement + second-goal endgame.

**THESIS consequences:** B2 sharpened (boundary confirmed binding;
but the resolving ingredient here is head expressivity, not the
hierarchy decomposition); B3 scoped (Ln/π0.7 form not reproduced at
toy scale); B1's expressivity claim re-enters at multi-stage
boundaries. Deviation recorded: the R1-deferred N=100 demo-scale read
was skipped (l1 washed in R2 — N-scaling a washing arm reads nothing;
re-registerable at R3).

**Cost:** $9.15 (1×A100 us-east-1, 4 h 35 m, both waves incl. oracle
rows), vs cap $30. Program spend to date ≈ $14.45.

**Observed anomaly (R1 viewer, user-found):** seed web/188619806/A/0 —
both R1 arms wedge-launch the target and fail recovery; replayed
byte-exactly from the browser seed into the lab (the seed contract
working as designed). Filed under the R1 overshoot/wrong-object
failure family.

## R1 — the literature rung — **CLOSED, RUNG PASS** (2026-08-20)

Design: research/2026-08-20_r1_design.md (+ amendment #1). Fidelity
contract: research/2026-08-20_pseudocode_diff_r1_methods.md. Read:
research/artifacts/r1_read.json. Corpus: 200 scripted demos (200/200
success), noise 0.0. Bar: ≥29/36 on suite_r1_heldout_v1 on EACH of 3
seeds. 60k steps, batch 64, final-checkpoint-only evaluation.

| arm | heldout per seed | bar | vs l1 (paired exact McNemar, 108 trials) |
|---|---|---|---|
| **l1_mini** (deterministic chunked L1) | **34, 29, 31** | **PASS** | — |
| dp_mini (DDPM-100) | 28, 31, 29 | miss (s0 by one scene) | p=0.31 — indistinguishable (9 vs 15 discordants) |
| act_mini (CVAE+transformer) | 12, 14, 17 | miss | p≈0 — worse (3 vs 54 discordants) |

**Headline finding (the B1 regime read):** with the goal rendered into
pixels and a deterministic, observability-clean scripted teacher (zero
demonstrator action-ambiguity by construction — the R0 A7 design), the
parent's own unimodal head class under chunking + receding-horizon
matches the diffusion head. Expressive heads compensate for
DEMONSTRATOR ambiguity, not task difficulty; this corpus poses none.
THESIS B1 is annotated (scoped to human/stochastic-demo settings), not
rewritten. R2 re-poses the head question where multimodality is real
(stage order/switching).

- **dp_mini** is at-bar in all but the letter: min seed 28/36, one
  scene short; its misses include a 3.8 u near-miss and stall/park
  signatures. dp≈l1 statistically.
- **act_mini** is a **scoped negative**: "our act-mini variant at the
  named deltas" (chunk 16 vs 100 — D2; lr 1e-4/batch 64/d128 vs
  1e-5/8/512 — D4), NOT "ACT fails." Pre-registered D3 fallback
  (full-chunk open-loop deploy, ACT's own protocol) did not rescue:
  11/20/16 vs 12/14/17 → execution exonerated, the trained policy
  underperforms. Failure signature: systematic undershoot (pushes die
  a few u short; d=3.4/3.6 just-outside-tol cases), worst on band C.
  Same trunk as dp, so head/objective-specific.
- **Eyes-pass** (all 324 heldout episodes sheeted; every failure of
  bar-relevant runs + full l1_s0 read): l1 failures are color-binding
  errors (wrong object into wrong marker), marker-poking, wrong-side
  stalls, unrecovered overshoot — no freezing epidemic; successes
  reproduce the teacher's full approach-descend-push-retreat shape.
- Design §8 demo-scale read (N=50/100): ELIGIBLE (bar passed, spend
  21% of cap) but deferred into R2's design, which needs its own
  corpus sizing anyway. Head-regime read: done (the McNemar above).

**Cost:** $5.30 (1×A100 us-east-1, 2 h 40 m incl. act fallback), vs
cap $25. Wall-clock launch→teardown ≈ 2 h 45 m. GPU class A100 pinned
for all reads. Artifacts: runs/r1 (local), truth tables in each run's
heldout/index.json, sheets in runs/r1_sheets.

**Web viewer** (instrument, research/2026-08-20_web_viewer_design.md):
**https://toy-wm.vercel.app** — l1_s2 (median seed) exported to ONNX
(torch↔ort parity 1.7e-06), scenes/rendering byte-exact TS ports,
approximate tolerance-gated browser physics. Redeployed at each rung
close with that rung's model.

## R0 — substrate + instruments — **CLOSED, GATE PASS** (2026-08-20)

Design of record: research/2026-08-20_r0_design.md (amendments #1–#3).
Gate record: research/artifacts/r0_gate.json. Sweep:
research/artifacts/r0_sweep.json.

Gate was run twice, PASS both times: once at the original close, and in
full again the same day after amendment #3 (cross-language PCG32 seed
contract, toy-cot twin — `toy_wm/world/rng.py`) regenerated every scene
and suite. The committed gate record and the table below are the re-run.

| Check | Result |
|---|---|
| G1 collect determinism (30 eps, 2 processes) | 30/30 identical content hashes |
| G2 replay determinism (10 eps) | 10/10 byte-identical obs |
| G3 suite regeneration vs committed hashes | match (dev_v1, r1_heldout_v1) |
| G4 teacher truth, suite_dev_v1 (bar ≥23/24) | **24/24**, all bands 1.00 |
| G4 teacher truth, suite_r1_heldout_v1 (bar ≥35/36) | **36/36**, all bands 1.00 |
| G5 anti-idle lint (30 demos) | worst idle run = 0 steps |
| G6 20+20 videos + eyes-pass | PASS (checklist in gate record) |
| G7 tests | 19 passed, 6.2 s (<60 s budget) |

Pinned world: constants hash in gate record; substeps=12 (10 Hz control,
episodes ≤15 s), max_step=2.5, friction_object=0.4,
ball_angular_damping=0.95 (sweep: 54 cells, 16 passed P1–P4, chosen cell
P5=60/60). Teacher push_v1 median T=90 on smoke.

**Cost:** $0 (local CPU, 8-vCPU EPYC). Wall-clock: sweep 14 s, full gate
1 m 46 s, tests 6 s. Collection throughput ≈ 1.1 s/episode with obs
rendering, ≈ 0.01 s/episode truth-only.

**Pre-registered R1 bar** (design §11): ≥80% (≥29/36) on
suite_r1_heldout_v1 on EACH of 3 training seeds; pixels(≤2 frames)+proprio;
no planner. R1 failure routes to instrument audit → reimplementation diff
→ substrate amendment, never to a method finding.
