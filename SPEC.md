# toy-wm — SPEC (founded 2026-08-20)

> **How to read this file (2026-11-17).** §1–§10 are the contract and
> history of the VLA phase, closed and tagged `vla-v1`. In force for
> the world-model phase: §4 (discipline), §5 (compute posture, with
> the program cap: $500, raised to $600 on 2026-11-19), §9 (`priv_state` is never a model input;
> labels only for what a single frame shows), §11 (this phase), and
> the iron rules in CLAUDE.md. Code comments that cite "SPEC §N" or
> "SPEC A7" mean this file.

**The contract.** This project is a RECIPE LAB. Its product is mechanism
knowledge — which ingredients make end-to-end learned control work, and
where each one stops — not checkpoints, not a deployed system. It exists
because its parent project (`~/dev/toy-jepa`, the w2 world) proved that
frontier-form parity is NOT reachable there by the recipes we tried, at
the per-read prices that world charges ($100–250/read). This world is
built so a read costs $10–30 and most rungs run on a single GPU or CPU.

**North star:** pixels (+ a language token) → chunked actions,
END-TO-END LEARNED — no hand-written planner, no per-step plan scaffold,
no grammar — in a deliberately minimal 2D world; then a written,
evidence-backed recipe for stepping the result back up to w2 scale
(the step-up itself is out of scope here; it belongs to the parent).

## 1. The world (minimal by design; every axis pinned)

- 2D physics (pymunk), **64×64 px** observations, fixed camera.
- **Floating circular end-effector** (position-controlled, no
  articulated arm, no IK): action = (dx, dz, grip) at a fixed control
  rate. Reach is unlimited; the arm-band/occlusion complexities of w2
  are deliberately absent until a rung re-introduces them.
- 1–3 rigid objects (blocks/balls), flat ground, no containers until
  the ladder demands them.
- Episodes **T ≤ 150** control steps.
- Physics constants live in ONE module, sweep-pinned once, never
  hand-tuned mid-round (the w2 rule).
- Determinism per code version; SCHEMA_VERSION on the episode format
  from day one; bump on any breaking change.

## 2. The ladder (rungs pre-registered; each rung = one round with a
   design-of-record, bars, and a kill condition BEFORE launch)

- **R0 — substrate + instruments** (local, ≈$0): world, collector,
  scripted demo policies (the teachers), per-scene truth evaluation,
  the 20+20 video protocol, seeded suites (20–40 scenes). No learning.
  Gate: replay determinism + video eyes-pass.
- **R1 — the literature rung** (single-stage push-to-pose, ~100–300
  demos): reproduce the Push-T-class result IN OUR SUBSTRATE —
  end-to-end visuomotor BC with an EXPRESSIVE action head (diffusion
  head and/or ACT-style chunked transformer decoder; both are new to
  this program — the parent only ever ran unimodal regression + CE
  dense heads). Bar: ≥80% on the held-out band, 3 seeds, no planner
  anywhere in the loop. If R1 fails, the substrate or our
  reimplementation is wrong — fix before climbing; do NOT reinterpret
  as a finding about methods the literature has already validated.
- **R2 — THE SEQUENCING RUNG (the program's reason to exist):**
  two-stage tasks (push A to x then B to y; later pick-then-place).
  The parent's G2-(ii) result predicts flat BC collapses here.
  Pre-registered levers, one at a time: (a) action chunking length,
  (b) expressive heads (do they absorb stage multimodality?),
  (c) **implicit HL** — training-time subtask supervision, NULL at
  runtime (the parent's Ln result, its π0.5 analog — the one
  hierarchy form that measured POSITIVE there), (d) **commitment/
  hysteresis** on any learned switching signal (the parent measured
  33× stream oscillation as the runtime-hierarchy killer). The rung's
  question: which minimal ingredient set makes end-to-end sequencing
  work, and what is each worth? This rung is the deliverable even if
  everything above it never runs.
- **R3 — multi-task + language token:** 2–3 task families, one policy,
  a task token from a fixed tiny vocabulary (no grammar — the token IS
  the command at this rung). Reads: multitask transfer at matched
  content (the parent's (f) found POSITIVE transfer; does it hold
  without the scaffold?), token-vs-implicit-HL interaction.
- **R4 — prompt conditioning (the GEN-1.5 form, trained explicitly):**
  condition the policy on ONE demo tape (state-action prefix) instead
  of / alongside the task token. At this scale nothing "emerges" —
  train for it (episodic corpus pairing prompt-tape with target-task
  episodes). Read: one-shot task acquisition on held-out task variants
  vs the token baseline. This is the third consolidation-mechanism
  family the parent never tested (its seven exclusions were all
  distillation-shaped).
- **R5 — the step-up memo:** no training. The written recipe: what
  worked, at what data/model scale, with which failure boundaries —
  and the pre-registered design for attempting it at w2 scale in the
  parent. R5 closes this project.

Rungs may be re-ordered or split by a design-of-record amendment;
adding a rung ABOVE R5 (scope growth) requires an explicit user gate.

## 3. What this project deliberately does NOT have

- No certification stack, no runtime monitors, no adoption gates, no
  deployment. (The parent has these; they are its product, not ours.)
- No fine-perception claims (64px; centimeter precision is a w2 fact).
- No WM-based planning or plan-time rehearsal. A world model may enter
  ONLY as a training-time objective (the DYNA-2/U4 form: predict the
  future as an auxiliary loss, act reactively) — never on the control
  path. The parent's G3 zero-rollout verdict is assumed, not re-litigated.
- No pretrained models. From scratch, like the parent — the point is
  the recipe, and our worlds have no pretraining reservoir.
- No hand-written runtime planner or per-step goal scaffold ANYWHERE in
  a measured arm. Scripted logic is allowed in exactly two places:
  demo-generation teachers (R0) and evaluation truth.

## 4. Discipline carried from the parent (non-negotiable; the cheap 20%
   that bought 80% of its integrity)

- **Design-of-record before any build**; amendment log with dates;
  pre-registered bars and kill conditions; priced negatives are
  results, honored as such.
- **≥3 seeds** on any adoption-bearing read; per-scene truth tables;
  paired per-scene comparisons (McNemar-style) with a DOMINANCE rule,
  never bare count deltas; fixture matrices for any verdict layer
  include MIXED cases.
- **The 20+20 video protocol** on every collection/training round,
  goal-marker overlaid, INSPECTED before any downstream trust. A run
  that skipped the videos is not gate-eligible.
- **No default parameter values outside argparse.** Missing must fail
  loudly. Val-split composition is PRINTED on every training run and
  is part of the recipe (see LEARNINGS — the G4 kill).
- **Instruments are audited before models are blamed.**
- Budget cap named at every launch gate; budget CHECKS with a user
  warning at 90% (amended 2026-11-07 by user directive: no automatic
  wind-down; approval required before cumulative program spend exceeds
  the overall project cap, $500); GPU-hours and $ recorded per rung in
  RESULTS.

## 5. Compute posture

Local CPU for the world, collectors, and evals wherever wall-clock
allows; **1×A100 ($1.99/h)** as the default box; multi-GPU only when a
rung's seed grid warrants it (then 4×/8× flat-rate per the parent's
width-is-free rule). Estimated rung costs: R0 ≈ $0; R1 ≈ $10–25;
R2 ≈ $30–80 (the lever grid); R3 ≈ $20–40; R4 ≈ $20–40; R5 ≈ $0.
Program envelope proposed: **$150–200 total** — subject to user
approval at each rung's launch gate.

## 6. Documents

- `THESIS.md` — what we believe going in, with the literature.
- `LEARNINGS.md` — the parent project's transferable lessons (start
  here before designing anything).
- `research/` — mechanism/literature docs copied from the parent
  (provenance in `research/README.md`) + this project's own notes.
- `RUNBOOK.md` — boxes, monitoring, teardown.
- `RESULTS.md` — created at R0 close; headline numbers per rung.

**When in doubt:** this SPEC is the contract; if a rung's reality
diverges, raise it at the rung gate rather than silently amending.

---

## 7. Amendment 2026-11-07 — REOPENED above R5 (user gate, scope growth)

**Decision (user, 2026-11-07):** toy-wm becomes the ACTIVE lab and
proceeds **until frontier parity at this scale**; only then does work
return to the parent (`~/dev/toy-jepa`, now paused as the step-up
target). R5 no longer closes the project; this is the explicit user
gate §2 requires for rungs above R5. Basis:
`research/2026-11-07_toy_wm_review.md` (+ the three 2026-11-07 sweeps):
every structural stance of §3 held up against Aug–Nov 2026 literature,
but the ladder stopped one rung short of the frontier pattern — every
policy here is BC from a scripted teacher, and nothing learns from its
own experience.

**Frontier parity at toy-wm scale — the target (to be pinned with bars
in the R6 design of record, not here):** the frontier's 2026 LEARNING
PATTERN reproduced end-to-end in this world —
1. **imitation base** — the R5 recipe (done);
2. **post-imitation learning from the policy's own experience against
   an outcome reward**, closing the measured student–teacher residuals
   (R2/F2 endgame, R3 decision points) that BC cannot (the inherited
   stop distribution, R5 §2.6);
3. **teacher-free task acquisition** — a task family with NO scripted
   teacher, defined only by a success predicate, learned from reward on
   top of the base (the Skild self-play / outcome-only shape); needing
   a scripted bootstrap is itself a priced finding;
4. **one generalist** carrying 2–3 across the funded families (breadth
   with capacity accounting, R3).

**Rung map (provisional; each rung keeps §2's design-of-record + bars +
kill before launch):**
- **R6 — outcome-reward RL on the R5 base.** Candidate forms
  (pseudo-code diffs 2026-11-07; corrected 2026-11-10, user-approved):
  a small off-policy learner over a fixed base, in three readings —
  value-based selection among base draws (Q-Planning, 2608.21204;
  control), a learned bounded edit of base chunks with a chunk-level
  critic (EXPO-FT line, 2609.18207/2605.25477; primary — note the paper
  default also BC-updates the base on successful online episodes), and
  ACCRUE's actor-distillation anchor (2610.18596) as the continual
  mechanism when the learner moves to a new family. None of the three
  RLs the base itself. Reads (a) residual closure, (b) the teacher-free
  family. **CLOSED 2026-11-07** (RESULTS R6).
- **R7+** — consolidation of R6 gains into one generalist; learned
  reward/progress model replacing the truth predicate; B4
  future-prediction aux (now literature-backed, see the WM sweep).

**Iron-rule amendment (A7 / priv_state).** `priv_state` stays out of
every POLICY INPUT, forever. The ONE new training-time use: the
existing eval-truth success predicate may be evaluated at episode end
as a **sparse terminal reward** for RL (the "score only" /
`reward == 1.0` shape of the frontier's own sim post-training). No
shaped rewards from privileged state, no privileged critic inputs
unless a design-of-record argues it explicitly (asymmetric-critic is a
recorded option, not a default). Train/eval scene namespaces stay
disjoint; reward-generating scenes are never suite scenes.

**Unchanged:** §3 (no WM on the control path, no pretrained models, no
runtime planner/scaffold), §4 discipline in full, §5 compute posture.
**Budget:** the original $150–200 envelope had ≈$72 spent; a new
envelope is named at the R6 launch gate (user approval).

**Addendum (2026-11-07, corrected same day) — where the artifacts live.**
R0–R5 ran on the GCP dev VM **`jepawm-dev`**, which lives in project
**`toy-wm`** (zone us-east1-b, e2-standard-8: 8 vCPU / 31 GB / 96 GB
disk) and is accessed with account **`alex.linde@aescape.com`**. Its
`~/dev/toy-wm/runs/` (3.0 GB) is INTACT: 240 ckpts, plus every corpus
R1–R4.5 (`r1_corpus_v1` … `r45_corpus_t2rec`) and the chain logs.
(An earlier same-day note called these lost. That was wrong: it
confused this VM with a deleted one in the parent's old `toy-wm-jepa`
project.) Consequences:
1. **"Local" in RUNBOOK means this VM**, not the user's Mac (Apple
   M3 Pro, which carries the parent's standing no-training /
   no-collection rule). Run sessions there, in tmux.
   ```
   gcloud compute ssh jepawm-dev --zone=us-east1-b --project=toy-wm \
     --account=alex.linde@aescape.com
   ```
2. **Single copy ⇒ archive.** `runs/` exists only on that VM's disk.
   Before R6 spends anything, push the R5-recipe ckpts and corpora to
   durable storage with a SHA-256 manifest (crib the parent's GCS flow,
   `~/dev/toy-jepa/scripts/cloud.py push-dataset-gcs`). Make that a
   standing round-close step from now on.
3. **R6 step 0 is still a reproduction ANCHOR**, but a cheap one. Re-eval
   the archived R5-recipe ckpts against the committed per-scene reads
   (`research/artifacts/r4*_read.json`, `r3_read.json`) at the current
   code version before any RL. This is not a retrain.

## 8. Amendment 2026-11-14 — observations 128 × 128 px (user, R8)

**Decision (user, 2026-11-14):** "include the pixel resize to address
the done detection issue". From world version 4 the observation is
128 × 128 px, 2 px per unit; the arena, physics and truth are
unchanged (§1's "64×64 px" and §3's "64px" describe R0–R7c). Why: at
1 px per unit the distances that decide contact and finish (latch gap
0.5 u, push stop radius 1 u) were at or below one pixel. Design of
record: `research/2026-11-14_r8_design.md`. Corpora and checkpoints
from before world v4 are refused at load; there is no compatibility
path.

## 9. Amendment 2026-11-17 — `priv_state` as a label source; the rungs since R6 (user)

**Decision (user, 2026-11-17).** Told that the policy's per-frame
position labels are read from the stored `priv_state` and asked
whether to ship that: "why would i not ship it if they're only used
as training labels?", then "yes, update CLAUDE.md". This replaces the
"ONE new training-time use" sentence of §7's iron-rule amendment.

**The rule as it now stands.** `priv_state` never enters any model's
INPUT — policy or language layer, at training or at run time. It has
three permitted uses:
1. evaluation truth (unchanged);
2. the sparse terminal reward of §7 (R6, R7; the current recipe has
   no RL);
3. **training labels for quantities a single frame shows.** Two users
   today: the language layer's answers and "done" labels
   (`toy_wm/lang/facts.py`; R8 design §5 "Training signal" note and
   amendment #9), and the policy's auxiliary object-x labels, per
   frame (`toy_wm/train/dataset.object_x_frames`; R8 #38–#40). The
   object x is `ObsObject.x`, which teachers already receive.

A label for anything a frame does not show (a velocity, a force)
needs a new amendment. What this means for claims: the policy is
trained from demonstrations PLUS per-frame object-position labels,
not from demonstrations alone; on a real robot those labels would
come from a tracker or from annotation.

**The rungs since §7's map (a record of decisions already made, with
their designs of record; headline numbers are in RESULTS).**
- **R7** (closed 2026-11-13, `research/2026-11-10_r7_design.md`):
  joint RL removed the endgame class; distilling it into the base
  failed.
- **R7b** (closed 2026-11-13, `2026-11-13_r7b_retrain_design.md`):
  from-scratch retrain with recovery starts; imitation only, RL not
  adopted.
- **R7c** (closed 2026-11-14, user decision 2026-11-13,
  `2026-11-13_r7c_instruction_design.md`): the visual goal marker is
  replaced by an instruction given to the policy — two tokens (object
  colour, destination). The north star's "a language token" is these
  two tokens, and §4's "goal-marker overlaid" no longer applies: the
  video sheets carry no overlay on the frame (their header gives the
  scene id and band).
- **R8** (active, user decisions 2026-11-14,
  `2026-11-14_r8_design.md`): 128 px observations (§8); a wider
  instruction space (world v5: two objects drawn from four colours,
  two tiles drawn from four colours, a pedestal; 20 pairings, four of
  them never demonstrated); and a LANGUAGE LAYER — a small
  vision-language model trained from scratch that turns a typed
  sentence into the two instruction tokens, answers questions about
  the frame and declares "done" (two consecutive yes answers).
  Against §3: it is learned and from scratch and it is not a
  hand-written planner. Its training sentences are template-generated;
  the fixed code at deploy time is the tokenizer, the reading of its
  answer into the two tokens, and the two-yes rule. Episodes are
  still T ≤ 150 steps (300 for two instructions).

**Superseded wording elsewhere in this file:** §5's "$150–200 total"
envelope (the program cap is $500, §4 and §7); §1's object count and
"no containers" (see R8 above).

## 10. Amendment 2026-11-17 — frontier parity declared; the project is closed (user gate)

**Decision (user, 2026-11-17, after the R8 close):** "I think it counts
as frontier parity so this project is done. I might refine the ux a
bit later." This is the gate §7 reserved for the user. No rung is
active and none is planned; later work on the web page's user
experience is not a rung and needs no design of record.

**Against §7's four-point target, as measured (the declaration is the
user's judgement, not a claim that every point was met):**
1. Imitation base: done (R5; rebuilt from scratch in R8).
2. Learning from the policy's own experience against an outcome
   reward: tested in R6 and R7. It closed the measured residual (R6)
   and removed the endgame failure class (R7), but cost another
   family and failed distillation; R7b did not adopt it. The shipped
   recipe's second stage is the takeover fine-tune: the policy's own
   states with teacher corrections, no reward.
3. Teacher-free task acquisition: R6, one family not acquired, one
   partial on one seed. Not in the shipped model.
4. One generalist: the R8 model, one policy over 20 object →
   destination pairings (4 never demonstrated) with a language layer.

**What the shipped system is.** A reactive imitation policy with a
language layer. It predicts actions and, as a training target, where
things are in the current frame. It does not predict future
observations or states and does not plan through predictions, so it
is not a world model in the usual sense; THESIS B4's full
future-prediction objective was never run here.

## 11. Amendment 2026-11-17 — reopened for a world-model phase (user gate)

**Decision (user, 2026-11-17, the same day as §10):** asked whether
the result counts as a world model and told it does not, the user
chose to "label this version as 'VLA' and continue in this project to
see if we can train a future prediction target", then: "Occlusion is
a good test, we can consider if step 1 is successful. Let's apply the
VLA tag and write a spec for step 1." And: "I still consider the
frontier parity for the VLA phase a success for the project."

- §10's parity declaration stands. The VLA phase is closed at tag
  `vla-v1`; the shipped pair and the live page are unchanged by this
  phase until a design says otherwise.
- The project keeps its name. A rename to toy-vla was considered and
  dropped.
- **The world-model phase.** Question: can a model that predicts
  what happens next be built in this world and trusted as a model.
  Step 1 is `research/2026-11-17_r9_design.md` (R9). Each later step
  (a job for the model; an occlusion world) needs its own design and
  the user's go.
- **Rules carried unchanged:** the iron rules (CLAUDE.md), §9's label
  rule, design of record with pre-registered bars before data, the
  RUNBOOK launch gate, the program cap ($500 then; raised to $600 by
  the user on 2026-11-19, about $418 spent at that date).
- **Records.** The VLA phase's THESIS.md and RESULTS.md moved to
  `archive/vla/` with a one-page summary. RESULTS.md at the top level
  starts again for this phase.
