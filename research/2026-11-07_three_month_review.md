# Three-month review — first principles (2026-11-07)

**Trigger.** First session since 2026-08-20 (G4 round 1 close). The user
asked for a full review from first principles: re-read the last three
months of frontier work, reconsider the approach, and choose ONE baseline
before cleaning dead code and configs out of the tree.

**Aim (unchanged, SPEC §1):** replicate the *learning pattern* of the
frontier physical-AI labs, with no scripted controller and no
hand-specified interface between pixels and policy. The result should be
embodied in a conversational system (the `jepawm.ui` surface) and kept
under the full measurement discipline.

**Inputs (this session):**
- `research/2026-11-07_sweep_frontier_labs.md` (company releases)
- `research/2026-11-07_sweep_world_models.md` (WM papers)
- `research/2026-11-07_sweep_policy_recipes.md` (post-imitation recipes)
- `research/2026-11-07_traj_lewm.md`
- `research/2026-11-07_code_inventory.md` (cleanup map)

Seven load-bearing citations were spot-verified on their arXiv abstract
pages (§2 notes where the sweeps over-stated them). The sweeps are
abstract-level reads with thin in-window coverage. Treat their numbers
as abstract claims.

---

## 1. Where the project actually is, from first principles

**What we built.** We have:
- a frozen JEPA latent world model (WM), consisting of the encoder,
  per-regime predictors and heads;
- a scripted FSM teacher plus a WM search planner that generates and
  keep-filters demonstrations;
- dense-token BC policies distilled from those demos;
- a population of specialist checkpoints;
- an s0 router over that population, which is deployed;
- a certified instrument stack;
- a UI with command, imagine and ask surfaces.

**The record in one sentence.** Every policy we have descends from the
**scripted teacher**. All seven attempts to go beyond imitation of it
failed:
- self-imitation (dead 3-for-3);
- trace distillation (poison, six mechanisms excluded);
- RECAP advantage-conditioning (×2, which swaps basins);
- on-policy relabelling (G4-it0, stable-but-worse).

All seven were **offline imitation-learning variants**: BC on some
re-weighted or re-labelled corpus. Two positives stand:
- The capability that exceeds the teacher lives only in the *population*
  (union knock 59/98 vs teacher 44/91), as emergent seed-fragile wins.
- A *zero-rollout selector* can route to it.

**The gap this review is about.** The repo contains no PPO, GRPO or
REINFORCE code, and the RESULTS/LEARNINGS/history record mentions none.
**We have never trained a policy on its own experience against an
outcome reward.** That is the one learning signal a free, exact,
resettable simulator gives at zero marginal cost, and the frontier now
names it as the step after imitation (§2). We also never measured what
an environment step costs (render + encode). That number decides
feasibility, so it is the first thing to measure (§4, step 0).

**Where the WM stands.** Our own G3 record, now externally echoed (§2),
says the latent WM is a poor rollout ranker, and a pixel generative WM
of matched compute cannot roll at all. Its productive roles here are:
- **representation**: the frozen 16×16×192 token grid every policy
  reads;
- **training-time keep-filtering** of demos (measured load-bearing);
- **imagination UI**.

The frontier uses WMs as simulators because real-world interaction is
expensive. **In the toy world the true simulator is cheaper and exact,
so using the WM as an RL environment would be a re-enactment, not a
lesson.**

---

## 2. What the last three months say (bottom lines, verified where marked)

**Labs (frontier sweep):**
1. **Skild "Physical Self-Play"** (2026-09-23, primary page). RL
   post-training of S1 justified because human-data pretraining is
   "capped at human capability". The reward is outcome score only, with
   no scripted teacher and no shaping reward. Training was in simulation
   (~140 simulated years), then transferred. The algorithm is not
   disclosed.
2. **Gemini 4 Argon for Robotics** (2026-10-13, primary page). A
   foundation model builds MuJoCo twins and writes a 77-task curriculum.
   Episodes are **kept only if `reward == 1.0` under physics**, and
   fumbles are down-weighted 0.15–0.25× via hindsight labels and a dense
   progress value. A real VLA went 56→75%. This is the clearest public
   answer to "what replaces the scripted teacher". It is still a filtered
   corpus, which matters because of our negative (1).
3. **Tesla Q3 call** (2026-10-21): human-video base → large-scale self-play
   RL in sim and real. Intent only, no numbers.
4. **Figure Helix 2.5 / Index**: human-video pretraining with a scaling
   law (no RL mentioned). **Skild S1 ICL**: in-context adaptation beats
   language prompting on unseen tasks (66 vs 9%).
5. PI shipped only a hosted fine-tune API. 1X, NVIDIA, TRI and Meta were
   quiet in-window (search-level null).

**Cross-lab pattern, Nov 2026:**
1. broad pretraining;
2. light specialisation;
3. **post-training on the robot's own experience against an outcome
   check** (self-play RL, verifier-gated generation, or progress/value
   weighting);
4. a flywheel back into the generalist.

No lab discloses how it consolidates; none reports a trace-poison
analogue.

**Policy recipes (verified abstracts):**
- **Self-improving policies via off-policy Q-planning**, arXiv 2608.21204.
  Q-weighted averaging over a frozen BC policy's samples took stack-cups
  from 40→90% and insert-wallet from 25→80%. Its **SFT-on-own-successes
  baseline "stalls at 55% and 30%"**, which is our negative (1)
  reproduced at real-robot scale, with an alternative that keeps BC
  frozen.
- **Real-Time EXPO-FT**, arXiv 2609.18207 (Finn as fourth author). RL on
  a lightweight *edit policy* that edits the base policy's actions took
  four tasks from 42→97%, with ≤10 minutes of online data. The abstract
  does not say the base is frozen; if it is, this form cannot swap the
  base's basins (negative (3)).
- **ACCRUE**, arXiv 2610.18596. During RL, the actor is distilled
  toward cached targets on retained episodes, giving "near-zero
  forgetting". This is a ready anti-basin-swap regulariser.
- **MERL**, arXiv 2610.16517. VLA post-training in an evolving
  imagination with chunk-level trust weights. Hallucinated-success
  reward hacking is the named hazard, the same class as our G3-a
  scorer-transfer negative.
- **No in-window paper explains negative (1) or (3).** The nearest
  analogy is an LLM-RL paper (2606.21090, out of window): within-task
  over-optimisation, not forgetting, with the peak checkpoint recoverable
  by early stopping. Cheap check on our archives: do the 8%-admixture
  runs peak and then collapse?

**World models (verified abstracts):**
- **ARC-Bench**, arXiv 2609.05461 (v1 2026-08-12). On frozen JEPA WMs
  "the top-scored candidate is almost always suboptimal", and closed-loop
  replanning masks it: success collapses when replanning is less
  frequent. This externally echoes our M5 exploitation finding and the
  G3 rollout-judge negative. (The "97–100%" figure in our sweep is not on
  the abstract page.)
- **The Planning Limits of Latent World Models**, arXiv 2609.39235.
  Even with the *real simulator*, success "falls from 92% to 41%" as the
  goal moves from 5→20 steps ahead, and reranking eight VLA proposals
  lifts success 65→77%. Planning-as-teacher has a horizon ceiling that
  model quality does not fix. Selection over policy proposals is the
  durable use.
- **D-JEPA**, arXiv 2609.24749 (87.89% PushT). Decision-aligned latent
  WM adapted on outcomes. It is related to our s0 judge but not
  identical: the predictor is adapted, not frozen.
- Object-centric slot WMs (Slot-JEPA 2610.28074, Better Slots
  2608.12078) are the candidate fix for pile's multi-object identity loss
  in latent rolls. They are abstract-level and workshop-scale.
- Traj-LeWM: see `research/2026-11-07_traj_lewm.md` (recorded, unscheduled).

**What the literature changes for us:**
- It **confirms** our WM negatives instead of overturning them.
- It **names** the post-imitation step we have never taken
  (outcome-reward experience).
- It **offers concrete forms** of that step that are designed around our
  two worst failure modes: keep the base frozen, put the learned
  correction in a separate head or critic, and anchor against
  forgetting.

---

## 3. Options

Each option says what the single baseline would be, so the cleanup that
follows matches it.

### Option A — Sim RL from outcome reward on one multitask base (RECOMMENDED)

The frontier's post-imitation step, done with the toy world's real
advantage: an exact, free, resettable simulator.

**Base.** The **aux10 demos-only multitask policy** (G1-(f) recipe of
record; knock med 16 [11,16,16], pile med 25 [25,2,35]). It is the one
consolidated policy that is not poisoned.

**Signal.** Sim-truth success on procedurally generated knock/pile/stack
scenes. The scenes are never the locked censuses (contamination rule).
Plus an optional learned progress value, trained from the existing
labelled harvests.

**Form.** Pre-register the shape that avoids our two documented
pathologies:
- RL on a **small edit / residual head over the frozen base** (the
  EXPO-FT form), so the base's basins cannot be swapped;
- or full-policy PPO/GRPO with an **ACCRUE-style distillation anchor**
  on retained episodes.

The population's union scenes double as the curriculum, since we know
which scenes are solvable.

**Reads.** Per-scene census vs base and vs routed population,
≥3 seeds, paired McNemar. The headline question is whether RL from
outcome reward unions what weight-space BC could not.

**Step 0 (local + one cheap box hour).** Measure env-steps/sec including
render and encode, and episodes per GPU-hour. Then compute the budget
for ~10⁵–10⁶ episodes before committing.

**Baseline after cleanup:**
- frozen substrate;
- w2 sim + render;
- the aux10 base + policy trainer;
- eval harness + the knock/pile/stack suites;
- routed population + UI kept as the deployed incumbent;
- cloud/GCS tooling.

The FSM teacher, search planner and collector stay **only** as the
historical demo generator for the base, frozen and not extended.

### Option B — Critic over the frozen base / population (cheap, near-certain information)

Q-Planning / D-JEPA shape. Train a chunk-level Q or outcome ranker on
the archived labelled population rollouts (GCS harvests: thousands of
win/loss episodes) and use it to select or average among base samples at
runtime. This extends our one standing positive (the zero-rollout s0
judge) from per-scene to per-chunk.
- **Cost:** no new collection; ~1 box session.
- **Weakness:** at runtime this is selection, not learning. It does not
  by itself retire the teacher's monopoly. It is the **natural step 0 /
  critic for A**: an advantage estimator A needs anyway.

**Baseline after cleanup:** as for A.

### Option C — Verifier-gated generated curriculum (Gemini-Argon shape)

Replace the scripted teacher as the data source:
1. procedural task and scene generator;
2. the current policy plus exploration noise attempts each scene;
3. keep episodes passing the sim success check;
4. progress-weighted BC, down-weighting fumbles.

This is the most literal "no scripted controller" data loop. **But it
is filtered self-imitation in its core**, which we found poisons, and
which Q-Planning's own baseline shows stalling. It should be run only
behind a probe showing the fumble down-weighting addresses our poison
(e.g. the peak-then-collapse check above). **Ranked third.**

### Option D — Substrate re-basing (object-centric encoder / slots)

Retrain the encoder and predictors on the narrowed task set with slot
identity. This attacks pile's mean-fusion and would let the cleanup drop
the container diet. It is a large investment, and **not** the binding
constraint on the aim: the policy-learning signal is. Recorded only.

### Not recommended

- More distillation / consolidation-by-BC rounds: seven classes are
  excluded, and the frontier discloses nothing better.
- WM-as-RL-simulator in a toy world with a free exact sim.
- Further rollout-judge variants (G3 closed; externally echoed).

### Recommendation

**A, with B as its step 0**, plus the step-0 throughput measurement:
1. The critic is cheap and informative on its own.
2. It is the advantage source A needs.
3. If env throughput prices A out, B is still a standing deliverable.

C is held behind its probe; D is recorded.

---

## 4. What the cleanup looks like (map: `research/2026-11-07_code_inventory.md`)

From the inventory (evidence-ranked, not proof):
- **src:** 132/142 modules are in the UI's import closure alone. 10 are
  dead (1.9k lines). 23 more (5.2k lines) are reachable only through
  package `__init__` re-exports (v1 scripted policies, pickplace,
  `plan.hierarchy`, …) and need a verifying pass.
- **scripts:** 51/165 are referenced. ~116 are candidates (~65.7k
  lines), grouped by era. The routed-population recipe scripts
  (`g1_e3a_routes.sh`, `g1_e3c_router.sh`, `train_scene_router.py`,
  `build_route_labels.py`) are unreferenced but are the only recipe for
  the deployed stack, so **keep them**.
- **configs:** dead are `push_eval_v1`, `structured_eval_v2`,
  `goaround_suite_v1`, `multistage_v1`, `topple_v1`,
  `sim/distractors.yaml`, and ~12 of 19 `configs/data/*.yaml`.
- **attic dirs:** `scripts/attic` (139), `configs/attic`, `tests/attic`
  (9). Nothing imports them, and git history holds them.
- **tests:** 2831 collected. At HEAD: **3 FAILED** (G3-b
  byte-reproduction tests: `test_g3_b_score_arms`, 2× `test_g3_b_summary`),
  2825 passed, 48.6 s. The failures pre-date this session, and their
  scripts sit in a delete group.

**The structural fact the cleanup turns on.** Most of `src/` is live
*because the UI imports it*. The UI still drives the
certification-era planner path (search planner, wm-rehearsal, wm_verify,
FSM executor) for language commands and the imagine view. A true
single-baseline cut therefore requires a decision about the UI's
non-policy modes, not just script deletion (§5 Q2).

**Archive per repo norms** (the 2026-08-09 pattern):
- `LEARNINGS_LATEST.md` / `RESULTS.md` → `history/*_2026-08-09_to_11-07.md`
- archive SPEC → `history/JEPA_WM_SPEC_2026-08-09_to_11-07.md`
- fresh SPEC re-centered on the chosen option
- CLAUDE.md current-state paragraph compressed to a pointer
- `scripts/attic` README updated for whatever moves (or deletion, if the
  user prefers deletion over attic)

## 5. Decisions for the user

1. **Direction:** A (+B step 0) / B only / C / D.
2. **UI scope in the baseline:** keep the planner-driven modes (search /
   rehearsal / imagine) as instruments, which keeps most of `src`; or cut
   the UI to the routed policy + ask, and delete the certification-era
   planner path.
3. **Attic policy:** delete the existing attic dirs and the new dead
   groups outright (git history only), or move the new dead groups into
   the attic as before.
