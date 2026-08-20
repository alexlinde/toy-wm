# Physical AI sweep — 2026-08-11 (post-adoption re-read)

**Date:** 2026-08-11
**Scope:** Online sweep commissioned at the post-(p5) queue review, to
check the SPEC §4 queue (lever (f) → G2 → G3) against the literature
before spending. Covers the window since the prior sweeps
(`2026-07-27_physical_ai_landscape_refresh.md`,
`2026-07-31_pi_1x_verification.md`) plus targeted gap-filling on
topics those sweeps flagged: WM-as-judge policy evaluation,
specialist→generalist distillation, deployment routing, multitask
economics, subtask hierarchies, perturbation recovery.

**Method / reliability note.** Six subagent passes (three broad
sweeps, two arXiv-abs-page verification passes, one breadth-first
company follow-up) on 2026-08-11. Items whose arXiv abs page was
opened directly are marked **CONFIRMED**; items resting on search
snippets only are marked **UNCONFIRMED** and need a direct open
before citation in any writeup. Confidence discipline follows the
2026-07-27 sweep file.

---

## Orchestrator summary (bottom line)

Four findings move the queue reads; none reorders the queue.

1. **WM-as-judge is now a crowded, quantified subfield** — four 2026
   systems report high policy-ranking correlations against real
   success (RoboWorld ρ=0.970, WorldGym r=0.78, WEAVER ρ=0.870,
   dWorldEval), and *all of them score generative-WM ROLLOUTS with an
   external progress scorer*, the exact readout form our twice-measured
   rollout-state value read found KG2-blind (AUC 0.56 vs the s0 judge's
   0.877). G3 must include a rollout+external-scorer judge arm to
   resolve whether our dissociation is about readout form or
   information content. The clean compute-normalized
   generative-vs-latent A/B on one task with census truth remains
   **unpublished** — G3's core read is still open ground, but the
   neighborhood is filling in monthly.
2. **On-policy distillation is now a named recipe family with design
   guidance** — our pre-registered option (D) shape is validated
   (multi-teacher OPD on the student's own rollouts: MOPD; robotics
   instantiation: VLA-OPD), and refined: hard DAgger-style labels
   cause premature entropy collapse; the recommended signal is
   soft reverse-KL from the teacher. ExOPD reports students
   *exceeding* their teachers. RLDG is the positive mirror of our
   trace-poison negative (RL-specialist rollouts distill well),
   attributing success to "optimized action distributions and improved
   state coverage" — diagnostic material for our residual
   closed-loop-targets hypothesis. (D) stays unscheduled; its design,
   when it re-arms, is now sharper.
3. **Our adopted deployment shape is literature-anchored** — two 2026
   papers route over whole-policy checkpoint pools at deployment
   (RouterVLA, RoboRouter, the latter +13% real over best single
   constituent). Neither does per-band structural-ownership analysis;
   our KG2-ownership read stays distinctive.
4. **Lever (f) and G2(ii) are both confirmed open ground** — no
   published matched-data multitask-vs-specialists economics read
   exists (TRI's "fraction of the data" claim is still unquantified at
   matched budgets), and no measured predicted-subtask-vs-direct-goal
   conditioning ablation exists (π0.7's ℓ̂ₜ switch and one systematic
   Hi-VLA study are the closest anchors). The queued reads are novel
   contributions, cheap, and correctly ordered.

In-window frontier news is thin: **Gemini Robotics 2** (2026-07-30)
and the **RSS 2026 Robot World Models workshop papers list** are the
only hard in-window hits; PI, 1X, Skild, Figure, TRI, Field AI, and
Walden are all quiet (Walden's promised technical report still
unpublished).

---

## 1. Frontier updates (window 2026-07-25 → 08-11)

### Gemini Robotics 2 — the one hard in-window model release

**CONFIRMED** (DeepMind blog, 2026-07-30):
[Gemini Robotics 2](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/)
+ companion
[ER 2](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-robotics-er-2/).
Three models: a VLA, an embodied-reasoning VLM (ER 2), an on-device
VLA. Extends to whole-body control (walking, crouching, five-finger
dexterity on Apptronik Apollo 2 / SharpaWave hands) and multi-robot
coordination. Claims adaptation to new dual-arm platforms with <200
demos. **Relevant to us:** ER 2 adds video-understanding **progress
tracking that verifies task completion before switching subtasks** —
a deployed verify-before-advance loop, i.e. the certification-stack
idea running INSIDE a frontier runtime. Worth one line in the G4
writeup's "certification as instruments" chapter: the frontier is
re-importing verification at the subtask boundary even as it refuses
nothing at the task level.

### RSS 2026 Robot World Models workshop — proceedings live

**CONFIRMED**: Workshop 18, RSS 2026, 2026-07-17, UT Sydney.
Papers list: http://robot-worldmodels.github.io/papers.html — 4 orals
+ 18 posters. Our two known peers (iKCE kinematic-vs-dynamic;
admissibility ladder) appeared as posters. Orals include *Interactive
World Simulator for Robot Policy Training and Evaluation* (TRI
LBM-team co-author) and *Wh0* (generative WMs as egocentric
hand-manipulation data sources). Poster of direct interest:
**FF-JEPA: Long-Horizon Planning in World Models with Latent
Planners** (JEPA-family planning — read before G3 design;
UNCONFIRMED content, title only).

### Previews / adjacent (just outside window or announcement-only)

- **NVIDIA GR00T N2 / "DreamZero"** — GTC-keynote preview,
  UNCONFIRMED date (appears pre-07-25), no paper: a "world action
  model" jointly predicting future world states + actions (vs
  action-only VLAs), claimed >2× VLA success on new tasks, #1 on
  RoboArena. Shipping version remains N1.7. Convergent evidence for
  WM+policy fusion as the next frontier recipe.
  https://robotwale.com/news/nvidia-groot-n2-announced
- **Cosmos 3 Edge** (4B, Jetson) shipped at SIGGRAPH 2026-07-20:
  https://huggingface.co/blog/nvidia/cosmos3edge
- **OpenAI Robotics division** announced (humanoids, infrastructure
  use cases; date UNCONFIRMED, announcement-only, no technical
  disclosure).
- **Tesla Optimus**: production-ramp news only (V3, Fremont line,
  H2 2026); no method disclosure.

### Quiet (searched, nothing new in-window)

Physical Intelligence (nothing after π0.7, Apr 2026), 1X (Evaluation
track of the WM Challenge still "to be announced"; no verified NEO
customer delivery), Skild (nothing technical after 2026-01-12),
Figure (Helix-02 items all Jan–Jun 2026; Aug news is the $1.5B raise),
TRI (no LBM 2.0, no STEP/N-SCORE follow-up), Field AI (nothing after
the Jun 2026 Ouster item), Walden (technical report still pending).
Generalist AI / Sunday Robotics: no hits — coverage gap, not
confirmed silence.

**Identity resolved:** PI's blog post "Precise Manipulation with
Efficient Online RL" (pi.website/research/rlt, 2026-03-19) is the
**RL Token** work (arXiv 2604.23073) — same RLT mechanism, same
authors (Levine on both), blog-then-paper pattern.
CONFIRMED-with-caveat (no explicit cross-link on the blog page).

---

## 2. WM-as-judge / policy evaluation via world models (G3)

All four systems below score **generative-WM rollouts with an
external progress scorer**. None uses a rollout-state value function
(our chance-level readout), and none compares against a latent-WM
judge in the same paper.

- **RoboWorld** — arXiv 2607.01060 (v1 2026-07-01, v4 07-15).
  **CONFIRMED.** Fast autoregressive video WM + task-progress-aware
  vision-language scoring + "Step Forcing" for long-horizon rollout
  stability. Pearson r=0.989 / Spearman ρ=0.970 vs real-world
  outcomes across policies. (The snippet-claimed "RoboArena
  leaderboard, GPT-4o scorer" details were NOT visible on the abs
  page — body-text only, treat as unverified.)
  https://arxiv.org/abs/2607.01060
- **WorldGym** (formerly "Evaluating Robot Policies in a World
  Model") — arXiv **2506.00613** (v1 2025-05-31, v3 2025-09-30).
  **CONFIRMED**, renamed. Quevedo, ..., Percy Liang, Sherry Yang.
  Action-conditioned autoregressive video WM; policies evaluated via
  **Monte Carlo rollouts** with VLM rewards, from a single initial
  frame as the start condition. r=0.78 vs real; relative ranking
  preserved across policy versions/sizes. NOTE: an earlier snippet
  mis-read this as "initial-frame-only judging" — the *input* is one
  frame; the *scoring* is rollout-based.
  https://arxiv.org/abs/2506.00613
- **WEAVER** — arXiv 2606.13672 (v1 2026-06-11). **CONFIRMED.**
  Jain, Wu, Farebrother, **Swamy**, **Bajcsy**. Multi-view
  flow-matching WM; ρ=0.870 policy-eval correlation; +38% real-world
  success over a foundation baseline; test-time planning +14% at
  5–10× lower cost. https://arxiv.org/abs/2606.13672
- **dWorldEval** — arXiv 2604.22152 (v1 2026-04-24). **CONFIRMED.**
  Discrete-diffusion WM: vision/language/action in one token stream;
  learned **progress token** for automatic success determination;
  claims to outperform WorldEval, Ctrl-World, and WorldGym.
  https://arxiv.org/abs/2604.22152
- **GigaWorld-1** — arXiv 2607.02642 (Jul 2026). UNCONFIRMED
  (snippet): roadmap paper for WMs built for policy evaluation.
- **Interactive World Simulator for Robot Policy Training and
  Evaluation** — arXiv 2603.08546 (Mar 2026). UNCONFIRMED (snippet):
  policies trained on WM-generated rollouts ≈ policies trained on
  equal real data; also an RSS-workshop oral (TRI co-author).
- **Surveys:** World Model for Robot Learning (2605.00080, May 2026);
  World Models for Robotic Manipulation (2606.00113, Jun 2026) —
  both UNCONFIRMED, citation-net use only.

### Methodology / substrate papers

- **"Reconstruction or Semantics? What Makes a Latent Space Useful
  for Robotic World Models"** — arXiv 2605.06388 (v1 2026-05-07).
  **CONFIRMED.** Six pretrained encoders (VAE, Cosmos, V-JEPA 2.1,
  Web-DINO, SigLIP 2, ...) as substrates for action-conditioned
  latent-diffusion WMs on BridgeV2: visual fidelity does NOT predict
  usefulness; semantic encoders (V-JEPA 2.1 strongest) beat
  reconstruction encoders on policy-relevant axes. Pre-answers G3's
  substrate-ENCODER sub-question in the latent/semantic camp's
  favor; does not touch the judge/ranking axis.
  https://arxiv.org/abs/2605.06388
- **"How Should World Models Be Evaluated for Embodied
  Decision-Making? A Decision-Making-Centric Position"** — arXiv
  2606.15032 (v1 2026-06-13, v2 06-28). **CONFIRMED.** Proposes an
  L0–L7 evaluative ladder (visual plausibility → interventional
  fidelity → closed-loop rollout validity → **policy-ranking
  agreement** → optimization lift → exploitability → calibration).
  A ready-made frame for G3's report; our census-grounded
  ranking-correlation read + the s0/rollout dissociation slot
  directly into their upper rungs. https://arxiv.org/abs/2606.15032
- **Dreamer 4** — arXiv 2509.24527 (v1 2025-09-29), "Training Agents
  Inside of Scalable World Models," Hafner, Yan, Lillicrap.
  **CONFIRMED**; absent from our prior corpus (which cites
  DreamerV3 only). Shortcut-forcing objective + efficient
  transformer; real-time interactive inference on one GPU; solves
  Minecraft diamond **purely offline** (~20k sequential actions from
  pixels). Parameter count and latent-substrate type not stated in
  the abstract (lineage is continuous-RSSM; do not assume
  discrete-generative without reading the paper). A candidate
  generative-arm reference point for G3.
  https://arxiv.org/abs/2509.24527

### Came up empty / not swept

No V-JEPA 3. No Dreamer-4 successor. No confirmed follow-ups citing
EV-WM (2606.13053), the admissibility paper (2607.07196), or Biased
Dreams (2604.25416) — snippet-depth only; a citation-graph pass is
still owed. Adjacent unread: τ₀-WM (2606.01027), HiMem-WAM
(2606.10363), DSWAM (2607.04927), Koopman Dreamer (2607.19719).

### G3 design notes recorded from this sweep

1. **Add a third judge arm**: WM-rollout + external progress scorer
   (the published shape — our settle-readout/predicate instruments
   are the natural scorer), alongside the s0 arm-conditioned judge
   and the rollout-state value readout. The three-way read is what
   resolves the dissociation (readout form vs information content) —
   and it is the read none of the four published systems ran.
2. **Frame the report on the 2606.15032 ladder**; our census truth
   + paired reads instantiate its upper rungs at toy scale.
3. The core generative-vs-latent A/B with census ground truth and
   compute normalization is still unclaimed; the neighborhood is
   filling monthly (RoboWM-Bench at RSS; dWorldEval vs WorldGym
   comparisons already exist). Modest urgency pressure on G3 —
   worth considering pulling the cheap ranking-correlation read
   forward at the next gate.

---

## 3. Consolidation: on-policy distillation + mode pathologies (option (D), trace poison)

- **VLA-OPD** — arXiv 2603.26666 (v1 2026-03-27). **CONFIRMED.**
  "Bridging Offline SFT and Online RL for VLAs via On-Policy
  Distillation": teacher gives dense token-level supervision on the
  student's OWN rollouts, optimized with **reverse-KL**; explicitly
  contrasts Forward-KL ("mode-covering entropy explosion") and
  **Hard-CE / DAgger-style hard labels ("premature entropy
  collapse")**; selective filtering for stability. LIBERO +
  RoboTwin2.0. https://arxiv.org/abs/2603.26666
- **MOPD** — arXiv 2606.30406 (v1 2026-06-29). **CONFIRMED.**
  Multi-teacher on-policy distillation (LLM post-training):
  per-domain RL specialists distilled into one student on the
  student's own rollouts; beats Off-Policy-Finetune / Mix-RL /
  Cascade-RL / Param-Merge baselines; "inherits nearly all of each
  teacher's capability." Teacher-assignment mechanism not stated at
  abstract level. Structurally our option (D) with population
  teachers. https://arxiv.org/abs/2606.30406
- **G-OPD / ExOPD** — arXiv 2602.12125 (v1 2026-02-12). **CONFIRMED.**
  "Learning beyond Teacher: Generalized On-Policy Distillation with
  Reward Extrapolation": reward-scaling >1 lets the multi-expert
  student "surpass the teacher's performance boundary."
  https://arxiv.org/abs/2602.12125
- **OPD survey** — arXiv 2604.00626 (Apr 2026). UNCONFIRMED
  (snippet): taxonomy of OPD variants; LLM-centric.
- **RLDG** — arXiv 2412.09858 (v1 2024-12-13). **CONFIRMED.** Xu,
  Li, Luo, Levine: RL-specialist rollouts fine-tune a generalist VLA;
  up to +40% over human-demo training on precision tasks; gain
  attributed to "optimized action distributions and improved state
  coverage." **The positive mirror of our trace-poison negative** —
  a superficially similar recipe (distill from policy successes)
  with the opposite outcome; the deltas (RL-optimized vs
  BC-population action distributions; single-task RL specialists vs
  heterogeneous BC arms) are diagnostic candidates for the residual
  closed-loop-targets hypothesis. Does NOT benchmark
  BC-policy-generated rollouts as a control.
  https://arxiv.org/abs/2412.09858
- **Behavior Uncloning (MoRE)** — arXiv 2606.29201 (v1 2026-06-28).
  **CONFIRMED.** BC absorbs unwanted behavioral modes; a temporary
  mode classifier generates a steering signal that is distilled INTO
  the policy weights (no runtime steering) + a retain loss; ~44-pt
  gains over mixed-mode baselines incl. real robots. Relevant to any
  future consolidation: mode identity as an explicit training-time
  signal, the stronger form of our option (C) skill token.
  https://arxiv.org/abs/2606.29201
- **Behavioral Mode Discovery** — arXiv 2605.11387 (v1 2026-05-12).
  **CONFIRMED.** RL fine-tuning collapses multimodal generative
  policies to one reward mode; unsupervised mode discovery + MI
  intrinsic reward preserves diversity. Convergent with our
  basin-swapping finding, from the RL side.
  https://arxiv.org/abs/2605.11387
- **PF-DAG** — arXiv 2602.21684 (v1 2026-02-25, ICLR 2026).
  **CONFIRMED** (title differs from the snippet claim): "Primary-Fine
  Decoupling for Action Generation in Robotic Imitation" — coarse
  mode discretization first, continuous generation conditioned on
  the selected mode (MeanFlow); provably lower MSE bound than
  single-stage. https://arxiv.org/abs/2602.21684
- **Param merging:** Robust VLA finetuning via Parameter Merging
  (2512.08333, Dec 2025) and **CapVector** (2605.10903, May 2026) —
  both UNCONFIRMED (snippet): weight-space capability
  composition/merging alternatives. Note our own twice-measured
  result (fine-tuning swaps basins) predicts these under-deliver on
  capability UNION; if a consolidation round ever re-arms, a
  merge control arm is cheap and would test that prediction against
  the literature.
- **Visual-Advantage OPD** — arXiv 2605.21924 (May 2026). UNCONFIRMED
  (snippet): OPD can improve output quality while the student stops
  strengthening its reliance on the visual channel — a modality-
  decoupling failure mode to watch for in any (D) round.

**Standing consequence (recorded, no SPEC change):** when
consolidation re-arms, option (D)'s design is now
literature-refined — **soft reverse-KL supervision from per-scene
population teachers on the student's own rollouts**, NOT hard-label
DAgger relabeling (entropy collapse is the named failure of hard
labels), with an entropy/mode-coverage monitor and a param-merge
control arm.

---

## 4. Deployment routing over policy pools (our adopted shape, externally anchored)

- **RouterVLA** — arXiv 2606.27355 (v1 2026-06-25, rev 07-22).
  **CONFIRMED-level detail from abs page (opened by sweep agent).**
  Selects which of several whole VLA checkpoints to run for a new
  condition (and which new checkpoint is worth onboarding) from
  "smoke test" probes under a cost-matched budget; 60.53% held-out
  success, +1.64pp over semantic shortlisting.
  https://arxiv.org/abs/2606.27355
- **RoboRouter** — arXiv 2603.07892 (v1 2026-03-09). Training-free
  routing over a pool of heterogeneous whole policies via semantic
  task representation + retrieval of similar-task execution records;
  +3% sim / +13% real over any single constituent.
  https://arxiv.org/abs/2603.07892
- **CORAL** — arXiv 2603.09298 (v1 2026-03-10). One frozen VLA
  backbone + per-task LoRA experts + inference-time routing, built
  to reconcile **gradient conflict** in joint VLA fine-tuning;
  claims to substantially beat joint training. A middle form between
  our router-over-checkpoints and one generalist.
  https://arxiv.org/abs/2603.09298
- **SARL** — arXiv 2606.31958 (v1 2026-06-30). Adjacent: online RL
  optimizes a language-prompt steering input to one generalist —
  episode-level steering, not pool selection.

**For the writeup:** the routed-population deployment form now has
two independent 2026 exemplars; neither reports per-band structural
OWNERSHIP (our KG2 11/20-where-teacher-is-0/20 read) or seed-stable
census accounting — that analysis remains ours.

---

## 5. Multitask economics — lever (f) is open ground

- No published matched-data multitask-vs-specialists comparison was
  found (searches explicitly targeted it). TRI LBM 1.0
  (2507.05331; Science Robotics 2026 per PubMed — the arXiv preprint
  is 2025-07-07) claims new tasks teachable with "a fraction of the
  data"; the specific "3–5×" multiplier was NOT located in the
  abstract and remains unverified at matched budgets.
- **CORAL** (above) names the interference mechanism (gradient
  conflict) that a plain multitask arm must survive; **DyGRO-VLA**
  (2605.17486, UNCONFIRMED, title only) groups tasks to manage it.
- The often-repeated "generalists under-perform matched specialists
  due to negative transfer" framing surfaced only as folklore in
  snippets — no 2026 measurement was found either way.

**Implication:** the queued lever-(f) read (demos-only multitask arm
vs per-family specialists at matched data) would be, at our scale, a
measurement the field repeats as folklore but has not published
cleanly. It is also the cheapest queued item. Sweep recommendation:
run it next, upgraded to three arms (specialists / plain multitask /
task-token multitask) — the token arm simultaneously tests the
mode-variable mitigation (Behavior Uncloning's mechanism, our option
(C) machinery, unit-hardened at `92acebf`) and builds the G2(ii)
low-level substrate (the token later becomes the predicted language
subtask).

---

## 6. RL-from-experience (deferred rung — context refresh)

- **RISE** — arXiv 2602.11075 (~2026-02). Explicit RECAP follow-up:
  reuses RECAP's advantage-conditioned warm-up, then runs policy
  improvement on **imagined rollouts inside a compositional world
  model** (controllable dynamics + progress value model); real-world
  gains +35–45% on three tasks. Sits exactly at our G3×RL
  intersection (WM as the experience substrate for the RL rung).
  UNCONFIRMED whether it demonstrates exceeding the demo teacher.
  https://arxiv.org/abs/2602.11075
- **ENPIRE** (2606.19980) — UNCONFIRMED, title only: agentic
  real-world policy self-improvement.
- Came up empty on: any real-robot RL result cleanly exceeding the
  demonstration-teacher's CEILING (as opposed to exceeding BC-of-
  the-same-data) — RECAP's throughput/failure deltas remain the
  closest. Our KNU no-experience hole read ((e2c)/σ>0, recorded,
  unscheduled) would still be a novel measurement.

---

## 7. Language-subtask hierarchies (G2(ii) — open ground, with anchors)

- **"What Matters in Orchestrating Robot Policies: A Systematic
  Study of Hierarchical VLA Agents"** — arXiv 2606.10267
  (v1 2026-06-09). Options-style unification of Hi-VLA systems (VLM
  planner → language subgoal → low-level VLA); benchmarks
  planner/controller pairings, level-switching, memory on sim +
  physical ALOHA. Whether it isolates predicted-subtask vs
  direct-goal conditioning was NOT confirmed — read in full at G2
  design time. https://arxiv.org/abs/2606.10267
- **π0.7's ℓ̂ₜ field** (pi.website/download/pi07.pdf, UNCONFIRMED
  detail): intermediate semantic-subtask text that can come from a
  learned high level, a human, or be omitted — the closest published
  thing to G2(ii)'s ablation switch; the ablation itself not located.
- **Figure Helix "System 0/1/2"** (~2026-02, press-grade only, no
  paper): a System 0 foundation layer under System 2 (slow
  reasoning) and System 1 (200 Hz control).
- **Gemini Robotics ER 2** (§1): subtask-boundary progress
  verification — hierarchy + verification fused at the frontier.
- Came up empty on: any measured predicted-subtask vs direct-goal
  conditioning ablation with numbers. **G2(ii)'s read remains a
  novel contribution.**

---

## 8. Perturbation / recovery (G1-8 convergence; unscheduled lever's literature anchor)

- **SO-101 VLA benchmark** — arXiv 2606.08881 (v1 2026-06-07).
  Real-world failure/recovery taxonomy on a cheap arm; recovery
  rates per snippet (lightly-confirmed): **π0.5 30.77%, ACT 6.45%,
  SmolVLA 3.23%** — independent confirmation of G1-8's finding that
  BC-distilled policies barely recover, and that recovery-capable
  policies are the π0.5-class exception.
  https://arxiv.org/abs/2606.08881
- **RePO-VLA + FRBench** — arXiv 2605.09410 (v1 2026-05-10). Trains
  explicitly on RECOVERY trajectories with recovery-aware init + a
  semantic progress value fn; FRBench = standardized error-injection
  benchmark. This is the published form of our unscheduled
  policy-side perturbation lever (and consistent with our
  prefix-first ordering: their recovery training presumes a working
  unperturbed prefix). https://arxiv.org/abs/2605.09410
- **Residual control for dynamics shifts** — arXiv 2603.07775
  (locomotion-scoped): mid-rollout unobserved dynamics shifts +
  residual stability gate; protocol-level relevance only.
- Came up empty on: any activation-level "in-context adaptation
  signature" diagnostic (outcome-only metrics everywhere) — G1-8's
  transient instrument remains distinctive.

---

## 9. Coverage gaps this sweep still owes

- Citation-graph passes: EV-WM (2606.13053), admissibility
  (2607.07196), Biased Dreams (2604.25416) — snippet-depth only.
- Genie-lineage dedicated pass (embodied training/eval uses).
- FF-JEPA (RSS poster) — title only; read before G3 design.
- Full-text reads owed at design time: 2606.10267 (G2), 2605.06388 +
  2606.15032 + WorldGym/RoboWorld/WEAVER/dWorldEval (G3), VLA-OPD +
  MOPD + RLDG (any (D) round).
- Generalist AI / Sunday Robotics: unswept in practice.

---

## Queue implications (sweep verdict on SPEC §4)

Order stands: **lever (f) next, then G2, then G3** — with three
refinements recorded above: (f) upgraded to the three-arm form
(§5); G3 gains the third judge arm + the decision-centric framing +
modest urgency (§2); option (D)'s eventual shape refined to
reverse-KL OPD (§3). No SPEC amendment required — all three are
design-time pins for rounds already on the map.
