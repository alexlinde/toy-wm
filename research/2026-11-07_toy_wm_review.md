# toy-wm — first-principles review against the Aug–Nov 2026 literature (2026-11-07)

**Subject.** `~/dev/toy-wm` (github.com/alexlinde/toy-wm), founded
2026-08-20 as this project's cheap "recipe lab" and closed 2026-08-22 at
R5. The record:
- 43 commits;
- ~7.8 k lines of Python plus a Next.js web twin;
- five experimental rungs, ~66 GPU runs, **≈$72 total**;
- tree clean, `main` level with origin.

Read for this review: SPEC.md, THESIS.md (B0–B10 + the 2026-08-22
revision), RESULTS.md rung headers, and
`research/2026-08-22_r5_stepup_memo.md`.

Literature inputs are the same as `research/2026-11-07_three_month_review.md` §2.

---

## 1. What toy-wm is, and what it established

A deliberately minimal world:
- pymunk 2D physics, **64×64 px** observations;
- a floating circular effector (no arm, no IK), action = (dx, dz, grip);
- 1–3 objects, T ≤ 150 steps;
- deterministic PCG32 scenes;
- bit-exact physics twinned in the browser.

Its contract is **pixels (+ token) → chunked actions, end-to-end
learned, no planner, no scaffold, no pretraining**. A world model is
allowed only as a training-time objective, never on the control path.
A read costs $10–30, against $100–250 in w2.

**The recipe it wrote down (R5 §1):**
- small CNN → SpatialSoftmax-32 trunk;
- **plus an attribute-reconstruction auxiliary**: predict per-slot
  identity, position and goal; 0.01 M params, weight 0.1, dropped at
  deploy;
- Diffusion Policy head *when the demonstrator is multimodal*, otherwise
  chunked L1 at a third of the cost;
- chunk 16, execute 8;
- 10² demos per task-context from observability-pure scripted teachers;
- goal specified **in pixels**, with a success-template cue;
- census + paired McNemar throughout.

**Results:**

| Rung | Result |
|---|---|
| R1 push-to-pose | 92%; literature reproduced |
| R2 two-stage sequencing | ~65%+ with the DP head (bar missed; head decisive, p ≤ 2e-4) |
| R3 multitask | 86–92% on position-borne families; breadth **not** free at fixed capacity (specialists win 2/3) |
| R4 attribute binding | killed at ~63% |
| R4.5 attribute binding | same task, binding aux added: **63→88%** (p≈0); concatenating attribute features does nothing (p = 0.32) |

**The seven measured boundaries (R5 §2)** come down to three:
1. **Action gradients do not install binding.** Supervision does.
2. **Channel-borne task specification is expensive (−38 points).**
   In-context demo tapes are ordinary conditioning at trainable scale.
3. **The endgame residual is behavioural.** In the memo's words, "the
   student inherits the demonstrator's stop distribution". Neither
   perception nor coverage explains it.

**What toy-wm achieved that toy-jepa never did:** a *flat* end-to-end
policy with no plan scaffold, at frontier-shaped success rates, on
sequencing and multitask problems. It also has a priced, mechanistic
account of why the w2 flat arms collapsed (G2-(ii)).

---

## 2. First principles: the same structural gap as the parent

**Every toy-wm policy is BC from a scripted teacher.** The teachers are
pure functions of observable state (iron rule A7), success-filtered, and
**perfect on every suite**: teacher truth 24/24 and 36/36. RL is
explicitly parked; no rung trains on the policy's own experience against
an outcome reward.

The consequences compound:
- **"Past the teacher" is structurally unavailable in toy-wm.** A
  perfect teacher leaves only the student–teacher gap to close. The
  memo's boundary 3 (the inherited stop distribution) is the classic
  imitation ceiling that RL from outcome reward exists to remove.
- **"No scripted controller" holds at runtime only.** The *learning
  pattern* is still scripted-teacher → BC, the same pattern as the
  parent. The frontier's 2026 step after imitation is missing in both
  projects:
  - Skild self-play, justified because human-data pretraining is
    "capped at human capability";
  - Gemini Argon's verifier-gated curriculum;
  - Tesla's self-play RL.
- **toy-wm is the world where that step is affordable.** CPU physics
  runs at 64 px with a tiny trunk (the gate sweep runs in 14 s locally;
  each training run uses ~40% of an A100 and one core). That is what
  on-policy RL needs. In w2 the per-step cost is a 256 px render plus a
  ViT encode and has never been measured. In toy-wm it is negligible.

---

## 3. toy-wm's beliefs vs the new literature

| toy-wm finding / stance | in-window literature | read |
|---|---|---|
| WM only as a training-time objective, never on the control path (SPEC §3) | *Planning Limits of Latent WMs* (2609.39235): even the real simulator drops 92→41% at 5→20-step goals. ARC-Bench (2609.05461): frozen-JEPA candidate ranking broken, masked by replanning. The strongest WM uses are co-trained representation shaping (JEPA-WAM 2608.09381, Flex-π 2608.10860, JEPA-x 2608.24044). | **Vindicated.** The stance toy-wm assumed now has external support. |
| B4 future-prediction aux (recorded, never run) | JEPA-x / JEPA-WAM: WM co-training as representation shaping, dropped at inference | **Now literature-backed and cheap here.** It is the natural companion to the binding aux (both are "supervised intermediate structure"). |
| B10: pretrained backbones supply *binding*; a 0.01 M aux recovers it | Figure Helix 2.5 controlled ablation: 9% from scratch vs 56% with human-video pretraining (frontier sweep, confirmed primary page) | **Consistent.** Pretraining buys representation that action gradients don't. toy-wm's aux is the miniature. |
| B6 fired: GEN-1.5-style one-shot tape does not miniaturise | Skild S1 ICL: 66 vs 9% on unseen tasks at **100 k pretrain hours** | **Consistent.** ICL is a scale phenomenon; nothing in-window shows it at small scale. |
| R3: breadth not free at fixed capacity | Figure's scaling-law forecasting (held-out loss predicted to 0.54%) | **Consistent.** Breadth is a capacity/compute claim; toy-wm's capacity accounting is the right instinct. |
| Success-only filtered teacher demos | Q-Planning (2608.21204): SFT on own successes "stalls at 55% and 30%"; Q-weighted averaging over frozen-BC samples reaches 90/80%. Gemini Argon keeps `reward == 1.0` only and down-weights fumbles 0.15–0.25×. | Filtering is fine for a **scripted** teacher. As a *self-improvement* loop it is the stalling baseline. toy-wm has not hit this yet only because it never self-improves. |
| DP head with chunk 16/8 | Real-Time EXPO-FT (2609.18207, Finn group): RL on a lightweight *edit policy* over the base's action chunks, 42→97% with ≤10 min online data. ACCRUE (2610.18596): distillation anchor, near-zero forgetting. | **The RL forms built for exactly this policy shape.** The edit-head-over-chunk-generator is a drop-in post-training rung for toy-wm's recipe. |
| Boundary 3: endgame inherits the demonstrator's stop distribution | Skild: imitation capped at the demonstrator; Backtrack (2610.32941): learned failure head on own labelled rollouts drives retries | **The textbook RL target.** An outcome reward scores the endgame directly, where BC can only copy the demonstrator's stopping. |

**Net:** toy-wm's *assumptions* hold up well against three months of
new work. Every structural stance it took is now externally supported:
no WM planning, WM-as-objective, supervision-not-availability, ICL is
scale-bound, breadth needs capacity. Its *ladder stopped one rung short
of the frontier pattern*: it never asked what happens after imitation.

---

## 4. The step-up memo vs what we now know

R5 §4 pre-registered a w2 step-up:
- **S1:** $0 perception + binding probes on the w2 trunks;
- **S2:** a flat retry with the aux on one family;
- **S3:** compressed ladder.

**None of it ran.** It is still valid as a *substrate-transfer*
experiment, and S1 is still free. But it transfers an *imitation*
recipe into the expensive world. That is the half of the frontier
pattern both projects already have.

---

## 5. Options

**Option T1 — baseline on toy-wm and add the post-imitation rung
(RECOMMENDED).** R6, "learning from outcome reward":
- base = the R5 recipe (DP + binding aux, multitask);
- RL on an edit/residual head over the frozen chunk generator
  (EXPO-FT form), with an ACCRUE-style anchor as the full-policy
  alternative;
- reward = sim truth, sparse.

Pre-registered reads:
- **(a) close the student–teacher gap** on the measured residuals:
  R2/F2 endgame, R3 decision points;
- **(b) the real "no scripted controller" test: a task family with NO
  teacher.** It is defined only by a success predicate. Learn it from
  reward on top of the multitask base (Skild's outcome-only shape). If
  it needs a scripted demo to get started, that is the priced finding.

Fit:
- **cost:** cheap ($10–30/read, CPU-heavy sim);
- **prior work:** the measurement discipline is already ported;
- **web:** the web twin makes the result inspectable in the browser.

Optional companion: B4 future-prediction aux on the trunk, one knob,
own read.

**Option T2 — run the step-up memo into w2 as written (S1→S3).**
- **Gives:** a substrate-transfer read of the imitation recipe.
- **Costs:** w2 prices ($100–250/read).
- **Doesn't answer:** the post-imitation question.
- **Does:** S1 stays free and is worth running regardless.

**Option T3 — toy-jepa Option A (sim RL on the aux10 multitask base in
w2).**
- **Gives:** the same question asked in the richer world, with a real
  "past the teacher" read. The w2 population union exceeds the
  teacher, so headroom exists.
- **Costs:** step-0 throughput is unmeasured and per-read cost is ~10×
  toy-wm's.
- **Note:** the old cheap-lab-first logic that founded toy-wm argues
  for doing T1 first.

**Recommended sequence:**
1. **T1 in toy-wm**, the cheap lab, until the RL recipe and its
   boundaries are priced.
2. **S1 probes on w2**, free, in parallel.
3. **Then T3 in w2** with a recipe in hand.

Under this plan toy-jepa's cleanup baseline becomes the **step-up
target**, frozen and cleaned, rather than the active lab. The
toy-jepa cleanup can proceed independently, and should keep:
- the substrate;
- the aux10 base;
- the routed population + UI;
- eval + suites;
- cloud tooling;
- the w2 trunks the S1 probes need.

## 6. Decisions for the user

1. **Which project is the active baseline:**
   - toy-wm (T1, recommended);
   - toy-jepa (T3 / Option A);
   - the step-up memo (T2).
2. **toy-jepa's role, and how deep its cleanup goes:** the active lab or
   a frozen step-up target. The UI-scope and attic-policy questions in
   `2026-11-07_three_month_review.md` §5 still apply.
