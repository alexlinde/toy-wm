# Frontier-labs sweep — 2026-11-07 (window 2026-08-07 → 2026-11-07)

**Scope:** company blogs / tech reports / model releases from the physical-AI
labs. Complements (does not repeat) `2026-08-11_physical_ai_sweep.md`,
`2026-08-20_generalist_gen15_sweep.md`, `2026-07-27_physical_ai_landscape_refresh.md`,
`2026-07-31_pi_1x_verification.md`.

**Method / reliability.** WebSearch + WebFetch on 2026-11-07. **CONFIRMED** =
the primary page (or the lab's own blog index) was opened this session.
**UNCONFIRMED** = search snippet / secondary coverage only. Where a lab's own
blog index was opened and shows NO in-window post, that is stated as a
confirmed null. Company claims are company claims; nothing here is
independently replicated. Fetch tool summarizes pages with a small model, so
numbers are as-reported by that pass — re-open before citing in a writeup.

**Headline.** The window is dominated by (1) **Skild "Physical Self-Play"**
(first lab disclosure of pure self-play RL post-training on top of a
human-data-pretrained foundation model), (2) **Figure Helix 2.5 + Index**
(human-behavior-video pretraining from random init, with a controlled 9%→56%
ablation and a data scaling law), (3) **Google Gemini 4 Argon + Genie 4**
(foundation-model-as-sim-builder/teacher; generated-twin data raising a real
VLA 56%→75%), (4) **Tesla's Q3 call** (human-watching base training → large
self-play RL loop, "Optimus Academy"), (5) **in-context learning as the
specialization mechanism** (Skild S1; Generalist GEN-1.5 already covered), and
(6) PI shipping a **hosted fine-tune API** (no new π model in-window). Many
labs are confirmed quiet (1X, PI research, Generalist after GEN-1.5, NVIDIA N2).

---

## 1. Per-lab findings

### 1.1 Skild AI — three in-window posts

**(a) "Physical Self-Play" — 2026-09-23. CONFIRMED**
https://www.skild.ai/blogs/physical-self-play (listed on https://www.skild.ai/blogs)
- What: self-play RL post-training of the S1 base. S1 is "pre-trained on human
  data" and the post states such models are "capped at human capability."
  Stage label in the diagram: "Self-improvement via reinforcement learning."
- Recipe disclosed: single objective = **score** (soccer-style game); opponents
  are **recent versions of the policy itself** (curriculum emerges from
  self-play); environment **NVIDIA Isaac Sim**; policy starts barely able to
  walk; ~**140 years of simulated play**; then transferred to a humanoid for a
  real match. Dribbling / shielding / tackling **emerged with no hand-crafted
  shaping reward** ("because they helped the model score"). Next release to
  explore social behaviors in larger teams; suggests longer runs in
  construction/factory/home settings.
- NOT disclosed: RL algorithm, reward details, opponent sampling, compute,
  win rates, sim-to-real method, whether any world model or teacher is used.
- Relevance: the cleanest statement yet of "imitation pretrain → self-play RL
  with a sparse task-outcome reward, no scripted teacher." Our toy world has
  exactly the property that makes this possible (a cheap exact simulator with a
  truth success signal). It is also a case where the opponent/curriculum comes
  from earlier checkpoints of the same policy — structurally the same object as
  our specialist *population*, used as a training distribution rather than a
  routing pool. Sparse-score-only is the contrast with our shaped-teacher /
  census-gated setup.

**(b) "Introducing S1: In-Context Learning for Robotics" — 2026-08-18. CONFIRMED**
https://skild.ai/blogs/s1
- What: S1 "built from the ground up as an in-context learner": a human demo
  video in the context window specifies the task; **no weight updates, no
  fine-tune/post-train** for the showcased examples; tasks up to ~10 min.
- Recipe: pretraining on **episodic robot data where the task is specified only
  by an in-context demonstration**; "data engine" mixing teleop, UMI,
  egocentric video, and simulation; ~**$3 QC spend per $1 of collection**.
  Architecture, human-video hours, stage structure: not disclosed (promises
  future posts on training).
- Numbers: unseen tasks @100k pretrain hours: language-VLA **9%** vs ICL
  **66%** (~7×; gap widens with data). Seen tasks @1k hours: VLA 53% / ICL 43%,
  ICL → ~96% at scale. One in-context demo ≈ **380 post-training teleop
  demos** (interpolated; post-training reaches 86% at 2,000 demos). Under the
  L5 shift the VLA degrades up to 3× more than ICL. Turing Post notes the 66%
  is cumulative per-step success with human interventions for recovery, not
  autonomous completion (UNCONFIRMED secondary:
  https://www.turingpost.com/p/the-latest-breakthroughs-in-robotics-september-2026 —
  page opened, but the caveat is the summarizer's reading).
- No RL, world model, teacher, or hierarchy mentioned.
- Relevance: ICL is positioned as the *specialization* mechanism replacing
  per-task specialist checkpoints — the opposite end of the spectrum from our
  router-over-specialists. A toy analogue (demo-conditioned policy, task given
  by an example episode instead of a router decision) is cheap to test on our
  scene families.

**(c) "The Hidden Pillar of Robotics" (post slug `how-to-make-100m`) — 2026-09-10. CONFIRMED**
https://www.skild.ai/blogs/how-to-make-100m
- Claims: >$100M ARR ~10 months after first commercial deployment; $50M
  recognized; 60+ customers; manipulation ~90% of revenue.
- Recipe-relevant: explicit **deployment data flywheel** — general model →
  deploy (ICL adapts without a training run) → **specialize via further
  training on deployment data where speed/reliability demands** → **feed
  deployment data back into the general model** ("experience that adds little
  to a specialist can still help a generalist"). Egg-cooking: 1 week to first
  egg, 2 months to work reliably. No RL mentioned.
- Relevance: a *stated* specialist→generalist consolidation loop, but with no
  mechanism disclosed — it corroborates that the labs do consolidate, and gives
  no hint of the mechanism that avoids our "trace poison."

**Also:** Skild blog index otherwise shows Apr 15 (Zebra robotics acquisition),
Mar 19 (ABB/UR/NVIDIA), Jan 12 ("Learning by watching human videos") — all
out of window.

### 1.2 Figure — Helix 2.5, Index, compute (+ F.02 retirement)

Figure news index opened: https://www.figure.ai/news (**CONFIRMED**). In-window
items: Aug 25 (Index), Sep 3 (Nscale compute), Sep 17 (Helix 2.5), Sep 30 (F.02
decommission). No Oct/Nov posts.

**Helix 2.5: zero-shot 30-home generalization — 2026-09-17. CONFIRMED**
https://www.figure.ai/news/helix-2-5-zero-shot-30-home-generalization
- **Pretrained from random initialization entirely on Index** (human-behavior
  video); Helix 02 had started from a pretrained VLM. Three behaviors
  (living-room tidy, towel fold, bed make) produced by **fine-tuning** on task
  data collected *elsewhere*; used **half** the adaptation data of a comparable
  Helix 02 behavior. Index generates ~35 min of new human experience per
  second; **$3.5B** compute commitment to Helix training.
- Controlled ablation: identical task data / architecture / optimizer;
  random-init **9%** vs Index-pretrained **56%** zero-shot full-task success
  (>6×) across 30 unseen Bay Area homes; one fixed checkpoint per task; no
  partial credit; safety interventions count as failure. (Press: 237/420 full
  tasks — UNCONFIRMED, secondary.)
- **Scaling law:** four models on nested Index subsets spanning 8× data, model
  size fixed; held-out action-prediction loss falls predictably per doubling;
  small runs forecast the largest run's loss with 0.54% error (relative to
  range). No single eval task >1.90% of Index.
- Not disclosed: architecture, parameter count, any RL stage, hierarchy
  details, absolute dataset sizes. Page says humanoid robotics "is not solved";
  "zero-shot" = unseen environments/objects, not unseen behaviors.
- Relevance: pure imitation-pretrain-then-fine-tune with no RL named. The
  *controlled* "does broad pretraining beat from-scratch on identical task data"
  ablation is a template for our G1-(f)/multitask reads (we already found
  positive transfer there). The predictable-loss scaling law is a design
  pattern: forecast from small runs before spending.

**Index — 2026-08-25. CONFIRMED** https://figure.ai/news/introducing-index
- Crowdsourced egocentric/phone video from paid "Creators" via an app: 264k
  downloads, 44k weekly active, >16M videos, ~30 min video/second ("4.9 years
  of human work per day"), $15M paid to date, >$1B committed to data+compute
  over 12 months. Per 1,000 hours: 373 unique tasks, 1,146 objects, 116
  environments. Pipeline: filter → fraud review → embedding dedup →
  task-quota/cluster **rebalancing** → **hierarchical text captions** per
  episode.
- Not disclosed: capture hardware, human→robot retargeting, how it enters
  Helix pretraining (Helix 2.5 post later answers: action-prediction
  pretraining from scratch).
- Relevance: the data-curation recipe (dedup in embedding space + quota
  rebalance + hierarchical captions) is directly mirrorable on our token-grid
  corpora; hierarchical captions echo the π0.5-shaped subtask hierarchy.

**Nscale partnership — 2026-09-03** (up to 100,000 GPUs on Vera Rubin).
UNCONFIRMED beyond title (index opened; secondary: therundown.ai). Context only.

### 1.3 Google DeepMind / Google — Gemini 4 Argon for Robotics; Genie 4

**Gemini 4 Argon for Robotics — 2026-10-13. CONFIRMED (primary dev blog, by Kanishka Rao)**
https://developers.googleblog.com/gemini-4-argon-for-robotics/ ;
launch: https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-argon/
- A **general frontier model** (not a dedicated low-level controller; Gemini
  Robotics 2 remains the control line) used as a robotics *toolsmith*.
  ERQA embodied-reasoning **87%** (Google claim).
- Four areas: (1) robot control by tool-calls/primitives with a verification
  swarm (Spot soda-can-to-foot-pedal-bin; builds a MuJoCo twin first);
  (2) **Real2Sim** — builds MuJoCo scenes from teleop episodes (checking visual
  match and fingertip force/torque vs logged tactile data, with "no sim
  cheating" rules) or from egocentric human video (hand-keypoint retargeting to
  a 76-DoF humanoid); (3) physical understanding — **hindsight labeling** with
  4-level annotation (episode goal / 6 subtasks / 17 primitives / QC that
  down-weights fumbles to 0.15–0.25× for BC) and a **dense value function**
  (28 progress segments on a 60 s ring-sort episode); (4) **self-improvement**:
  from ONE overhead photo build a calibrated twin of nine props, define a
  **77-task curriculum**, closed-loop IK generator with ±10 cm randomization,
  **verify `reward == 1.0` in physics**, export **4,500+ domain-randomized
  episodes** → VLA fine-tune: **real success 56%→75%, completion 35 s→24 s**
  (no public task list/code to rerun). Also SO-101 pick-and-place
  self-reflection loop 58.9 s → 22.9 s → 17.4 s over 3 prompted iterations.
  "Video-to-Sim-to-Real" cornhole demo: 7 straight shots on Apptronik Apollo
  (internal test).
- No RL algorithm for Argon itself; reward only as a verifier.
- Relevance (high): this is **"what replaces the scripted teacher" answered
  with a foundation model that writes the teacher+sim+verifier from
  perception**, with a physics-verified success check gating which generated
  episodes enter the SFT set — structurally our FSM-teacher + census-truth
  pipeline, with the hand-written part (teacher code) generated. Hindsight
  down-weighting of fumbles (0.15–0.25×) is a concrete, cheap variant of our
  trace-poison problem (choppy trace segments poisoning BC): weight by
  progress-flatness rather than drop. Caveat: single vendor claim, 56→75 is a
  single task family.

**Genie 4 — announced 2026-10-27 (date from secondary coverage; page undated in
fetch). CONFIRMED page content**
https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/
(announcement also https://blog.google/innovation-and-ai/models-and-research/google-deepmind/introducing-genie-4/ — UNCONFIRMED, search hit only)
- Real-time interactive world model, research preview to trusted testers;
  native audio; steerable by language; Gemini Omni anchors appearance/behavior,
  Gemini 3.8 Flash acts as a guiding agent. Limits stated: detail/object
  permanence drift over long sessions or multiple edits; spatial accuracy still
  research. Robotics tie-in (UNCONFIRMED, secondary): Argon+Genie 4 simulating
  Apollo playing checkers.
- Relevance: world model as *environment* (generative, steerable) — the
  opposite role from our frozen-latent-predictor; the stated drift limit
  parallels our rollout-judge findings (rollouts degrade; s0 reads win).

**Gemini Robotics 2** (2026-07-30) is out of window and already covered in the
2026-08-11 sweep; no Gemini Robotics follow-up found in-window (search found
nothing; DeepMind blog index opened shows only the Argon and Genie 4 posts in
the robotics area for Aug–Nov).

### 1.4 Tesla — Optimus, Q3 call 2026-10-21

**CONFIRMED (transcript site, not Tesla IR):**
https://singjupost.com/transcript-tesla-tsla-q3-2026-earnings-call/
- Musk: need ~**10–20k robots** to run **self-play**; building an "**Optimus
  Academy** where Optimus can practice a very wide range of tasks," feeding a
  flywheel; "we don't have this vast fleet of cars" to harvest data;
  "we actually need Optimus to play at scale"; "crowdsourcing is not the
  issue"; the bottleneck is still the AI architecture; video of non-preprogrammed
  tasks in ~a month.
- Ashok Elluswamy: Optimus "has to learn by watching other people do tasks
  initially" (watching ≠ competence); plan is a **large RL loop: human-based
  base training, then a lot of self-play, both in simulation and in the real
  world**; "pretty close to having very good results in this big loop."
- Production: first "production-quality" bots at Fremont; external deliveries
  ~end 2027 (UNCONFIRMED, secondary: tech-insider.org).
- Relevance: same stage structure as Skild — watch/imitate → self-play RL in
  sim + real. Statements are intent, no numbers or method; treat as a
  directional signal only.

### 1.5 Physical Intelligence — API, no new model

- Blog index opened (**CONFIRMED**): https://www.pi.website/blog — exactly ONE
  in-window post: **2026-10-13 "Frontier Models for Every Robot"** (beta API:
  upload data, fine-tune on PI-managed compute, cloud-hosted inference
  gateway; waitlist). Previous posts (π0.7 2026-04-16; "Precise Manipulation
  with Efficient Online RL" 2026-03-19; Multi-Scale Embodied Memory 03-03;
  π*0.6 2025-11-17) are out of window.
- API details from https://unite.ai/physical-intelligence-opens-pi-api-beta-for-robot-foundation-models
  (CONFIRMED page, secondary outlet): early-access users listed (Almond,
  Argon, Chef Robotics, Deft, Formic, Weave, etc.), many ran cloud-hosted
  inference with some connectivity problems. Which models are served is
  reported inconsistently (π0/π0.5 vs "latest") — UNCONFIRMED. The PI blog
  post itself returned 404 on my guessed slug, so I did NOT read the primary
  post body.
- PI research page lists no dated new papers (**CONFIRMED null**).
- Relevance: the "evaluation results guide the next iteration" fine-tune loop
  is the commercialization of the specialist-per-customer pattern; confirms PI
  is shipping *fine-tuning*, not a new consolidation or RL method, in this
  window. No new RECAP-successor disclosed.

### 1.6 Generalist AI

Blog index opened (**CONFIRMED**): https://www.generalistai.com/blog — in-window:
only GEN-1.5 (2026-08-19), already covered in
`2026-08-20_generalist_gen15_sweep.md`. Turing Post summary (UNCONFIRMED
secondary): GEN-1.5 59% avg over 10 tasks with 3–12 s in-context demo, 83%
after 10 fine-tune steps on ~5 min data/task; prompts include sensor data and
action trajectories, not just video. Nothing newer found.

### 1.7 1X — confirmed quiet

1X research index opened (**CONFIRMED**): https://www.1x.tech/discover/category/research
— latest item 2026-01-12 ("1X World Model | From Video to Action"). No Aug–Nov
post found. (One commercial review blog claims a June 2026 World Model Lab hire
— UNCONFIRMED, low reliability.) Nothing to add to the 07-31 verification file.

### 1.8 NVIDIA — nothing shipped in-window

Searches found only the March 2026 GTC material: GR00T N2 (DreamZero-based
"world action model") previewed, "by end of year"; N1.7 early access with
commercial license; Cosmos 3. A secondary source says the public GR00T repo
still listed N1.7 as of early October (UNCONFIRMED). No N2 release found.
Already in the 08-11 sweep; unchanged.

### 1.9 Agility — Digit 5, 2026-09-15 (UNCONFIRMED date; company press)

Search: unveiled Digit 5; "trained on 65,000 hours of real-world operational
data"; CEO describes a mix of operational data, sim data, and some
learning-from-demonstration via mocap; early access H1 2027; SPAC deal
(secondary: https://runtimewire.com/article/agility-digit-5-humanoid-spac-safety,
https://unite.ai/agility-robotics-debuts-digit-5-humanoid-with-new-safety-architecture).
Turing Post (page opened) gives hardware/safety specs and no training recipe.
Relevance: low; mixed-source data recipe, no RL disclosed.

### 1.10 OpenAI robotics — intent only (UNCONFIRMED)

Secondary coverage: Altman confirmed on 2026-09-03 (Sources podcast) OpenAI will
build its own humanoid; 2027 demo target is reported by one outlet only;
hiring ramp. No model, paper, or recipe. Low relevance; do not cite without a
primary.

### 1.11 Not found in-window (confirmed by search, not by lab index)

- **TRI / LBM:** no new in-window release found (only 2026 Science Robotics /
  Walden items from earlier, per secondary). **Dyna:** nothing newer than
  DYNA-1 (Apr 2025: RL with a learned reward model, 99.4% napkin-fold) found.
  **Sunday:** nothing newer than ACT-1/Memo (Nov 2025). **Genesis AI:**
  GENE-26.5 (2026-05-06), Eno (2026-06-16) — pre-window. **Meta FAIR:** latest
  found is V-JEPA 2.1 (Mar 2026); no V-JEPA 3 found. **Amazon:** Physical AI
  Toolchain on AWS (2026-10-08; tooling, not a model; UNCONFIRMED, robotics247).
  **Field AI, Boston Dynamics:** nothing found.

### 1.12 Adjacent academic items surfaced (not lab-blog scope; for follow-up)

- **Real-Time EXPO-FT** (Dong, Hung, Sadigh, Finn; arXiv 2609.18207,
  2026-09-16; **CONFIRMED** abstract): RL fine-tuning of large VLAs for
  real-time control — slow pretrained VLA proposes action chunks, a lightweight
  *edit policy* corrects them from the latest observation; ≤10 min online
  data, avg 42%→97% on four dynamic real tasks. Relevant: "frozen big policy +
  small RL-trained residual editor" is a consolidation-free route to
  closed-loop improvement.
- **HELP / VLAC** (arXiv 2607.09776, Jul 2026; **CONFIRMED** abstract): fleet
  post-training with 2 human operators per 12 robots plus an automatic critic
  that segments rollouts into progress/idle/failure/recovery and reuses useful
  segments; 80–95% success, 1.7–4.2× throughput. Segment-level reuse echoes
  the Argon hindsight weighting.
- **Facet-0** (NTU PINE Lab, arXiv 2609.01596, Sep 2026; UNCONFIRMED beyond
  search snippet): force-synchronized pretraining, value model rewarding gentle
  contact, 82% vs ~15% baselines on sub-mm assembly. Not a frontier lab.

---

## 2. Cross-lab pattern (as of Nov 2026)

**Stage structure the labs are converging on:**

1. **Broad pretraining on cheap, diverse, human-derived data** — human behavior
   video at scale (Figure Index; Skild egocentric/UMI/teleop/sim data engine;
   Tesla "watching people"; Sunday glove, Generalist hours earlier). Figure's
   9%→56% ablation is the cleanest evidence that this stage carries the
   zero-shot generalization; its loss follows a forecastable scaling law.
2. **Task specification / specialization with minimal robot data** — either
   short fine-tune on (half as much) adaptation data (Figure, PI API) or
   **in-context demonstration** with no weight update (Skild S1, Generalist
   GEN-1.5). ICL is the emerging substitute for "a specialist checkpoint per
   task."
3. **Post-training from the robot's own experience.** The learning signal after
   imitation is: (a) **sparse task-outcome reward with self-play / population
   opponents in simulation** (Skild: score-only, recent-self opponents, 140
   sim-years, Isaac Sim; Tesla: human base → self-play in sim and real);
   (b) **verifier-gated generated data** (Google: a foundation model writes the
   sim twin, a curriculum, and a `reward == 1.0` physics check; only verified
   episodes go into SFT — 56%→75%); (c) **learned progress/value models over
   rollouts** used to segment, weight, or reuse experience (Argon value
   function and fumble down-weighting; HELP's VLAC; PI's RECAP lineage, no
   new disclosure in-window); (d) small online-RL residuals on a frozen big
   policy (EXPO-FT).
4. **Deployment flywheel back into the generalist** (Skild "hidden pillar":
   specialize on deployment data, feed it back; Figure/Tesla fleets). Labs
   assert consolidation happens; **none disclose a mechanism** for it, and none
   mention the failure mode we hit.

**Scripted/teleop teachers are being replaced by:** human video (pretraining),
foundation-model-written simulators + verifiers (Google), and RL against a
sparse reward in simulation (Skild/Tesla). Teleop persists for data engines but
is explicitly de-emphasized.

**World models' role is bifurcating and neither branch is our frozen-latent
usage:** (i) *generative environments / data engines* (Genie 4, Argon steering
Omni, 1X video-WM, NVIDIA WAMs) and (ii) *simulation built by a foundation
model from perception* (Argon Real2Sim). Nobody in-window reports using a
latent WM as a rollout judge; Google's own Genie 4 limits (drift over long
horizons) echo our zero-rollout finding.

**Hierarchy:** Google's 4-level hindsight annotation (goal / subtasks /
primitives / QC) and Figure's hierarchical captions are labeling-side
hierarchy used at *training time*; no in-window lab reports a runtime
predicted-subtask stream — consistent with our G2 round-2 (stream stability
binds; training-time supervision is what transfers).

**Missing from everything above:** any quantitative account of how specialist
populations are merged into one policy. This remains the project's open
frontier — and a place where "the labs just do ICL or pretrain-first" may be
the actual answer (avoid specialists in the first place).

---

## 3. Top 5 findings most likely to change the toy project's approach (ranked)

1. **Skild Physical Self-Play (sparse-score, recent-self opponents, no teacher,
   RL post-train on an imitation base).** Our toy world is a perfect testbed
   (exact sim, truth success). It directly addresses "what replaces the
   scripted teacher" and "how does a policy improve from its own experience"
   without distillation. Candidate experiment: self-play/population-opponent or
   score-only RL from the best BC base on one family, vs. our RECAP-shaped
   results; the *population as opponent curriculum* reframes our checkpoint
   population as a training asset, not just a routing pool.
2. **Google Argon's verifier-gated generated-data loop + hindsight
   down-weighting (0.15–0.25× on fumbles) + dense progress value.** Replace the
   FSM-teacher dependency with a generated teacher whose episodes are admitted
   only if a physics check passes, and weight (not drop) segments by progress
   slope. Maps onto our trace-poison diagnosis (choppy traces) with a concrete,
   cheap lever and a reusable instrument (progress value on token trajectories).
3. **Figure Helix 2.5's controlled pretraining ablation + scaling-law
   forecasting.** Gives an experimental template: identical task data, random
   init vs broad-pretrained, and forecast large-run loss from nested
   data-subset runs. Applicable to our unfinished (f) sample-efficiency curve
   and to deciding whether more *diverse* pretraining (rather than more
   specialist distillation) is the consolidation path.
4. **In-context learning as the specialization mechanism (Skild S1; Generalist
   GEN-1.5).** If an example episode in context replaces a specialist
   checkpoint, the router-over-specialists problem partly dissolves. A
   demo-conditioned dense-token policy on our families is a small, bounded
   test; S1's claim that the ICL-vs-VLA gap widens with pretraining data is
   the thing to check at toy scale.
5. **Tesla/Skild "human base → self-play" stage structure is now the
   consensus; Skild's deployment flywheel states consolidation is done but
   gives no mechanism.** Implication for the project: stop treating
   specialist→single-policy distillation as the main road; pre-register
   self-play/online RL on the consolidated base (and Real-Time EXPO-FT-style
   small residual editors on a frozen policy as a consolidation-free route)
   before reopening distillation. Weaker evidence than 1–4 (intent statements
   and unspecified mechanisms), hence ranked last.

**Honest gaps:** PI's Oct-13 post body not read (404 on guessed slug); Genie 4
exact date and Apollo-checkers demo from secondary sources; Agility/OpenAI items
are secondary only; no primary tech report exists for any of the self-play /
Optimus claims.
