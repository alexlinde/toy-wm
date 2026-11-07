# Literature sweep: world models for robot learning (window 2026-08-07 → 2026-11-07)

Method: WebSearch (standard + extended) to find candidates; WebFetch of each arXiv abs page
to verify. **CONFIRMED** = abs page opened and title/authors/date read this session.
**UNCONFIRMED** = seen only in search snippets / aggregator pages. All numbers are from the
abs page unless marked. WebFetch summarises pages with a small model, so abstracts are
paraphrased; numbers are as reported by that read. Full texts were NOT read except ARC-Bench
(HTML, key tables extracted). Nothing here is a full-text audit; treat "relevance" notes as
hypotheses to check before acting.

Findings key (from the brief): (a) multi-step latent rollouts exploited by CEM; (b) zero-rollout
scene-conditioned judge beat rollout judges; (c) pixel-generative WM: near-perfect 1-step,
structureless/action-blind multi-step; (d) latent rollouts lose multi-object identity in a pile;
(e) readouts trained on one data distribution don't transfer to policy rollouts.

Date anomalies noted (arXiv ids vs listed dates disagree; reported as listed): ARC-Bench
(2609.05461, abs says 12 Aug; PDF XMP date 2026-09-09) and JEPA-WAM-2 (2609.20277, abs says
4 Aug). Both are treated as in-window either way (>= Aug 7 for ARC-Bench is by id; JEPA-WAM-2
by id only).

---

## A. Latent / JEPA world models for control

### A1. ARC-Bench: Closed-Loop Replanning Masks Broken Action Ranking in Frozen JEPA World Models
- arXiv:2609.05461 — Zhengshu Zhang, Zhiyuan Li — listed 12 Aug 2026 (id suggests Sept). **CONFIRMED** (abs + HTML).
- Method: fixed-candidate evaluation protocol. Take official released JEPA-WM checkpoints
  (PointMaze, Push-T, MetaWorld reach-wall) plus controlled encoder swaps (DINOv2, V-JEPA 1/2 ViT-L,
  V-JEPA 2 ViT-G), generate candidate action sets per anchor, and ask whether latent-distance-to-goal
  ranks them by real cost. Then vary only the replanning interval k.
- Numbers (HTML read): Push-T top-1 wrong-anchor rate 96.8% (Hit@1 3.2%), MetaWorld reach-wall 100%
  wrong (Hit@1 0%). Encoder-swap Push-T Spearman between -0.03 and +0.06 for all four backbones.
  Closed-loop success collapses when replanning is reduced k=1→k=6: PointMaze 89.6%→61.8%, Push-T
  36.1%→12.5% (McNemar p~1e-9). 41.7% of high-"Mirage" PointMaze episodes are rescued by frequent
  replanning vs 8.3% of low-Mirage. Retraining 1→50 epochs never recovered ranking. A
  "localizability" probe raises Hit@1 15%→49% (PointMaze) but pure probe-guided CEM is 0/12 closed-loop.
  Authors explicitly offer NO unified mitigation.
- Relevance: strongest independent external support for (a)/(b)'s premise: latent-distance scoring
  of candidates is near-chance at ranking while closed-loop replanning hides it. Direct analogue of
  the toy project's predictor-optimism finding, and supports reporting fixed-candidate ranking
  separately from closed-loop success (cadence ablation = a cheap instrument we could run on our
  chunked policies / s0 selection pass). Caveat: their domains are mazes/Push-T, not piles; the
  "ranking is broken" claim is for frozen released JEPA-WM, not LeWM-shaped SIGReg models.

### A2. The Planning Limits of Latent World Models
- arXiv:2609.39235 — Ali Alrasheed, Basim Azam, Naveed Akhtar — 30 Sep 2026. **CONFIRMED**.
- Method: action-conditioned predictors on five frozen SSL backbones (incl. V-JEPA 2 / 2.1), tested on
  Meta-World and BridgeData V2 real-robot interactions. Asks when planning with the WM is useful.
- Numbers: a 5-step-rollout WM ranks actions reliably only for targets 5-10 control steps ahead while
  task goals are 16-53 steps away; an 81x larger predictor and longer-rollout training did not extend
  the range; with the REAL SIMULATOR as model, success falls 92%→41% as target moves 5→20 steps.
  Distant goals: pure imagination 23%, MPC with feedback 30%, imagine-to-goal 47%, nearby expert
  subgoals 76%. Using the WM to pick among 8 VLA-proposed actions: 65%→77% (16 tasks).
- Relevance: (a) — the ceiling is on the *planning/ranking* side, not prediction error (perfect
  simulator also degrades), which reframes "predictor optimism" as partly a search-horizon problem.
  Supports using the WM as a bounded-range *selector/reranker over policy proposals* (the "WM picks
  among VLA samples" result) rather than an open-ended planner — consistent with the project's routed
  population and s0 selection form. Subgoals as the fix = consistent with the project's hierarchy results.

### A3. D-JEPA: A Decision-Aligned Latent World Model
- arXiv:2609.24749 — Shuaijun Liu, Chengyu Wu, Qifu Wen, Feiyang You, et al. — 21 Sep 2026. **CONFIRMED**.
- Method: names a "decision-local prediction gap" — among the few futures competing for execution,
  the one predicted nearest the goal may realize worse than another. Learns, from EXECUTED outcomes, a
  bounded permutation-equivariant operator over candidate sets (goal-relative predictive features +
  ordinal evidence) that refines a pretrained model's geometry where choices matter; limited predictor
  adaptation; keeps planning as plain latent-distance.
- Numbers: 87.89% PushT; +15.04 points avg on RoboTwin; +17 points on physical-robot tasks.
- Relevance: (a) literally the same phenomenon (top-scored candidate not best) with an outcome-supervised
  fix; also (e)-adjacent: supervision comes from executed outcomes of the *deployed candidate
  distribution*, i.e. on-policy-distribution calibration rather than plan-tape-trained readouts. Closest
  published analogue to a "candidate-set ranking head trained on closed-loop outcomes."

### A4. Traj-LeWM (already read) — context
- arXiv:2608.14125 (14 Aug 2026). See `research/2026-11-07_traj_lewm.md`. Part of a visible cluster
  of LeWM fixes that all target the same defect: endpoint-latent-distance cost is a poor ranker
  (A1, A3, A5, A6, Traj-LeWM).

### A5. Decision-Metric Alignment in Latent World Models (DA-LeWM)
- arXiv:2608.18746 — Jiawei Wang, Ke Rui, Yushen Zuo, Yichun Feng, Minglei Li — 19 Aug 2026. **CONFIRMED**.
- Method: defines "decision-metric alignment"; metrics Plan-Real Spearman (random plans) and CEM-stage
  Spearman (as CEM concentrates); sufficient conditions (encoder distortion, terminal rollout error,
  candidate margins); DA-LeWM adds inverse-dynamics + demonstration-conditioned goal-action heads to LeWM.
- Numbers: abs page gives none (claims faster convergence, higher online success than LeWM, similar probe scores).
- Relevance: (a) the CEM-stage Spearman is a ready-made instrument: rank agreement degrades as CEM
  concentrates (selection pressure on optimism). Probe score ≠ ranking quality echoes our
  (e)-style instrument-transfer lessons. Numbers unverified (full text not read).

### A6. Toward Physically Grounded JEPA World Models for Goal-Conditioned Robotic Planning
- arXiv:2609.03565 — Muyuan Liu, Yue Huang, Zheng Liang, Xiang Gao (GENISOM AI) — 3 Sep 2026 (v2 19 Sep); IROS-26 workshop paper, 5 pp. **CONFIRMED**.
- Method: end-to-end JEPA with inverse-dynamics loss (anti-collapse, action-informative transitions) plus
  state-alignment loss tying consecutive latents to physical config/motion. Compared to LeWM.
- Numbers: planning success TwoRoom 100%, PushT 98%, OGBench-Cube 87%, Reacher ~LeWM.
- Relevance: low (small workshop paper, easy benchmarks); mildly relevant to adding proprioceptive/state
  alignment to a SIGReg-shaped trunk. Cluster evidence with A5/A7 that action-informative aux losses help LeWM.

### A7. JEPA-x: Cross-Predictive Physics Grounding for Forecastable Latent Dynamics
- arXiv:2608.24044 — Kehan Wen, Ziming Li, Siyuan Luo, Fan Shi — 25 Aug 2026 (v3 28 Aug); under review. **CONFIRMED**.
- Method: treat visual obs and privileged physical state as two views of one action-conditioned
  trajectory; ONE shared predictor advances both; each prediction matched to future representations of
  both modalities. Physical state used only in training; deployed model visual-only.
- Numbers: rollout drift of a newly fitted predictor 0.361→0.104; mean control success 53.6%→78.2%
  (multi-task suite, six subfamilies). Directly regressing physical state raised decodability but NOT
  forecastability/control.
- Relevance: (a)/(d)/(e). Decodability ≠ forecastability matches our probe-vs-rollout gap. A sim-privileged
  state view at training time is free in our toy world (we have exact poses/identities) — candidate
  fix for pile identity loss (d) by shaping the *dynamics* rather than adding a readout. Needs full-text check.

### A8. EpicWorldModel: Exploration-driven Planning with Latent World Models
- arXiv:2610.05996 — Bowen Feng, Julian Ost, May Mei, Anirudha Majumdar, Felix Heide — 5 Oct 2026; NeurIPS 2026. **CONFIRMED**.
- Method: stochastic JEPA trained with a flow-matching objective jointly with the latent space; flow
  predictive variance (an upper-bound proxy of predictive entropy) added to CEM cost as exploration signal
  under partial observability/occlusion.
- Numbers: up to 22% success improvement over LeWorldModel; best-or-on-par across tasks.
- Relevance: (a) uncertainty term as anti-exploitation penalty is the standard remedy; here it is used
  for exploration (sign flipped) but the same variance estimate could price CEM optimism (our risk-priced
  CEM exists and is default-off). Stochastic predictor also bears on (d) (multimodal futures vs mean-fusion).

### A9. JEPA-WAM: Learning VLA Policies with Joint-Embedding World Modeling
- arXiv:2608.09381 — Yihan Lin, Jiawei He, Shifeng Bao, Chen Zhao, ... Cheng Chi, Jing Zhang — 10 Aug 2026. **CONFIRMED**.
- Method: in a pretrained V-JEPA latent space, a shared predictor links latent transition prediction
  with continuous action generation; predicts a spatially structured target covering current + future
  observations; transition supervision shapes the backbone; pluggable into pretrained VLAs.
- Numbers: LIBERO-Plus 79.2% (best without large-scale robot pretraining); π0.5 instantiation 86.3%.
- Relevance: WM as **representation-shaping auxiliary** inside a policy (no rollouts at inference).
  Aligns with our "aux-head perception repair" and finding (b): value from the WM is extracted without rollouts.

### A10. (Different paper, same name) JEPA-WAM: Connecting Generated Visual Instructions to WAMs via JEPA Latent Representations
- arXiv:2609.20277 — Tianbin Liu, Jian Zhu, ... Yi Xu — listed 4 Aug 2026 (id says Sept). **CONFIRMED** (date inconsistent).
- Method: text-to-image model samples goal images; frozen V-JEPA 2.1 encodes them to goal tokens; cross-attention into video + action experts of a WAM.
- Numbers: real-robot instruction following 87.3% ID / 74.5% OOD-scene / 80.9% OOD-instruction; >= +10 / +27.3 / +14.5 over π0 and Fast-WAM.
- Relevance: low-medium; frozen-JEPA latent used purely as goal representation (conversational-goal angle for G4).

### A11. Vector-Quantized World Model: Latent Feedback Motion Planning
- arXiv:2610.25600 — Xuezhou Xu, Chung-Pang Wang, Zhenzhen Li, Benjamin Riviere — 19 Oct 2026 (v2 20 Oct). **CONFIRMED**.
- Method: discrete long-horizon search over VQ latent states + continuous learned visual-feedback
  controller that corrects deviations; first-passage-time quasi-metric instead of Euclidean.
- Numbers: 100% on physical Tower of Hanoi (short-play data only); +13.3 to +85.3 points over the
  strongest world models in simulation.
- Relevance: (a) explicit design answer to compounding error + "latent plans the low-level controller
  can't reach" — search in WM, execution by a *feedback controller* (matches our BC-policy-executes,
  WM-selects split). Quasi-metric = reachability-aware cost.

---

## B. Object-centric / slot dynamics (finding (d))

### B1. Slot-JEPA: Object-Structured Prediction Interfaces for Latent World Models
- arXiv:2610.28074 — Peisong Wen, Qianqian Xu, Minye Lei, Siran Dai, Yang Liu, Qingming Huang — 20 Oct 2026. **CONFIRMED**.
- Method: splits dense JEPA patch features into stable semantic slots + time-varying spatial masks
  (pretrained once, frozen); Transition Memory Predictor with slot-specific and shared cross-slot
  branches; unbalanced optimal transport supervises mask prediction and scores plans by mass movement.
- Numbers: abs page lists benchmark counts only (7 understanding benchmarks; 6 planar envs; 4 arm tasks); no deltas.
- Relevance: (d) directly: slots persist identity through motion/occlusion, avoiding patch mean-fusion;
  OT cost vs endpoint L2 echoes Traj-LeWM/A-cluster critique. Quantitative claims unverified.

### B2. Better Slots, Better Worlds: Representation Quality & Robustness in Object-Centric World Models
- arXiv:2608.12078 — Nazirjonov, Prasanna, Manasyan, Martius — 12 Aug 2026; RLC-26 MBRL-in-the-era-of-generative-WMs workshop. **CONFIRMED**.
- Method: controlled study varying slot quality (SlotContrast tracking within C-JEPA-style OCWM) for
  visual MPC; tests under distribution shift vs scene-centric models.
- Numbers: none on abs. Finding: planning success correlates with unsupervised slot-quality metrics
  (FG-ARI, mBO) but saturates; with well-bound slots proprioception/masking aux inputs are unnecessary;
  well-bound OCWM beats end-to-end LeWM under shift; frozen-pretrained-feature DINO-WM also competitive.
- Relevance: (d) — says temporally consistent slot *identity* is what matters; a cheap gate (slot-quality
  metric) predicting planning success. Counterpoint: frozen pretrained features are a main robustness source.

### B3. SCOUT: Planning under Occlusion via Object-Centric World Model Rollouts
- arXiv:2611.01600 — Amir Hossain Raj, Xuesu Xiao — 1 Nov 2026. **CONFIRMED**.
- Method: object-centric scene state with learned hidden-slot queries; relational planning state
  (blocker hierarchies); LLM proposes structured action candidates, evaluated by MCTS with a learned
  action-conditioned WM.
- Numbers: none on abs page (claims beating VLAs/agents/3D WMs on Reveal/Placement; real shelf test).
- Relevance: (d)+(a): LLM/policy proposes, WM-MCTS verifies — "proposal + WM verification" pattern;
  object-level state for clutter. Weak evidence (no numbers read).

### Seen but not opened (out of window or unconfirmed)
Slot-MPC 2605.14937 (May), COMET 2606.14418 (Jun), LPWM 2603.04553 (Mar) — pre-window. Underwater
C3-JEPA 2609.30214 — UNCONFIRMED, off-domain.

---

## C. Generative video WMs for policy training / RL / evaluation

### C1. HaWMPO: Hallucination-Aware World Model-based Policy Optimization
- arXiv:2609.09941 — Zengjue Chen, Peidong Liu, Jiawei Li, Qi Wang — 9 Sep 2026. **CONFIRMED**.
- Method: closed-loop RL post-training of VLAs inside a video WM; an action-conditioned model scores
  reliability of generated image sequences; scores enter GRPO via "Reward-Soft", suppressing unreliable
  action chunks.
- Numbers: LIBERO best average, +15.0% over base, +2.8% over strongest baseline; real G1 robot 67.5%→80.0% (two tasks).
- Relevance: (a) rollout exploitation addressed by *down-weighting rollouts by a learned reliability
  score* — a candidate-level trust signal (cf. our penetration head AUC 0.946 as plan-time trust).
  (e): reliability model must be trained on the policy's own rollouts to transfer; not read.

### C2. Imagine-RL: Residual-Confidence-Guided Cross-Attention for WM-Augmented VLA RL
- arXiv:2609.24033 — Kejia Hu, Wentong Zhai, Bo Zhao, Shuai Liang — 21 Sep 2026. **CONFIRMED**.
- Method: noise-space RL steering a frozen VLA; a frozen visual-torque latent WM predicts compact future
  representations (no pixel recon) for each candidate action chunk; cross-attention over history +
  predicted futures, with previous-window prediction residual as confidence prior to down-weight tokens;
  critic scores candidates.
- Numbers: 4 real tasks x 50 trials; 100 RL trajectories; +23.6% over DSRL, +60% over VLA baselines (as reported).
- Relevance: WM used as *critic input* (feature), latent not pixel, with residual-based confidence —
  (a)/(b): consumes short-horizon predicted features, not multi-step optimization through the model.

### C3. Do Robotic World Models Really Follow Actions? (WorldEcho / WorldSync)
- arXiv:2608.24885 — Sixiang Chen, Jiaming Liu, ..., Shanghang Zhang (14 authors) — v1 25 Aug 2026, v2 23 Oct 2026. **CONFIRMED**.
- Method: WorldEcho benchmark measuring action following on off-expert action distributions (visual
  integrity + SE(3) end-effector trajectory alignment); WorldSync broadens action coverage, adds an
  "Action-Forcing Expert", aligns predicted vs ground-truth changes under action interventions.
- Numbers: abs gives none (claims lower integrity-gated error on RoboTwin, better iterative policy improvement sim + real).
- Relevance: (c) head-on: expert-trained video WMs follow demonstrated actions but ignore/violate
  off-expert ones ("action-blind"), exactly our matched-compute pixel-WM result; and the fix
  (action-intervention alignment, coverage beyond demos) is a concrete recipe. Also (e): coverage mismatch.

### C4. Pelican-Sim 1.0
- arXiv:2609.12036 — Shilong Zou, ... Xiaozhu Ju (11 authors) — 10 Sep 2026. **CONFIRMED**.
- Method: general action-conditioned video simulator; unified 28-D action space, URDF-rendered action-video
  injection, sparse MoE, causal adaptation + few-step distillation (4-step AR generator); ~1M trajectories.
- Numbers: +0.904 PSNR from action injection; 5.67x rollout speedup; adding 500 generated trajectories to
  50 demos/task: 70%→93% on RoboTwin; policy-eval Pearson 0.994 across only five checkpoints; +47.7% action
  selection, +20.3% policy improvement (relative).
- Relevance: (b)/(c) data point: five-checkpoint Pearson 0.994 is a tiny-n correlation (cf. our n=10 power
  caveat); the sturdier use shown is data augmentation (generated trajectories), not judging.

### C5. DexTouch-WM
- arXiv:2609.20649 — Yan Qin, ..., Renjing Xu (12 authors) — 17 Sep 2026; IROS-26 workshop. **CONFIRMED**.
- Method: action-conditioned WM predicting RGB + bilateral tactile; human + robot data with tactile retargeting; evaluated as surrogate env and trajectory generator.
- Numbers: scaling 0→100 h human data over fixed 5 h robot data improves held-out prediction; the
  Pearson 0.844 vs 0.646 figure came only from a search snippet (**UNCONFIRMED** against the paper).
- Relevance: low (tactile modality). Skip except as scaling-with-cross-embodiment-data evidence.

### C6. Flex-π: Multi-Stream World-Action Model with Compute Flexibility
- arXiv:2608.10860 — Ge Yan, ..., Jesse Zhang, Dieter Fox — 11 Aug 2026 (v3 29 Aug). **CONFIRMED**.
- Method: 6B WAM jointly denoising RGB, 3D pointmaps (frozen video VAE encodes them near-losslessly) and
  DINO semantics with actions in a Mixture-of-Transformers; per-stream dropout so one checkpoint runs
  action-only through full generation.
- Numbers: 2-7x over strongest baselines on real bimanual tasks; faster than π0.5.
- Relevance: (b)/(c) pointer: in the strongest frontier-style results the WM is a *co-trained auxiliary
  that can be dropped at inference* (action-only mode) — video prediction as representation shaping.

### C7. Genie 4, Odyssey-3, Runway Praxis-1 (industry, news-grade)
- Genie 4: Wikipedia ("Genie (world model)") says announced 27 Oct 2026 with 30 fps real-time, audio,
  egocentric view, runtime prompting, and internals "changed to prepare for robotic training"; cites a
  DeepMind blog "Genie 4 advances four key capabilities" (not opened) and the paragraph carries a
  [citation needed]. **UNCONFIRMED** (primary source not read).
- Odyssey-3 (8 Oct 2026, press release via Yahoo Finance) and Runway "Praxis-1" world action model for
  robots (2 Oct 2026, Japanese aggregator, open weights claimed): **UNCONFIRMED**.
- Relevance: no technical content verified; no evidence either is used for policy training/eval with numbers.

### Pre-window context (not counted; from search snippets, UNCONFIRMED unless opened earlier in repo)
RoboWorld 2607.01060 (Pearson 0.989 / Spearman 0.970 vs RoboArena, VLM judge); SC3-Eval 2606.18610
(Pearson 0.929, MMRV 0.119); HaWMPO-related Reward-as-an-Agent 2606.19990 (claims much WM-RL gain is
reward hacking); Control Theory of Predictability 2607.10362 (claims prediction error and control success
uncorrelated); FF-JEPA 2606.09311 (hierarchical latent planner, PushT long-horizon 3.52%→91.80%).

---

## D. Evaluator / verifier reliability

### D1. No Free Checker: A Survey of Verifiers for Robot Policies
- arXiv:2609.09250 — Yang Wan, ..., Linchao Zhu (10 authors) — 8 Sep 2026 (v2 13 Sep). **CONFIRMED**.
- Method: survey of ~150 verifiers (success detectors, reward models, runtime monitors, safety filters,
  formal specs) on *availability* (cheap, early, dense) vs *credibility* (hard to game); four families;
  argues credibility falls as availability rises; reviews validation (agreement with human labels,
  policy trained with the verifier, reward-hacking behaviour); proposes nine metrics for checkable claims.
- Numbers: 33 pp, 202 refs. No quantitative results.
- Relevance: (b) vocabulary + validation checklist for our judge arms; "policy trained with the verifier"
  and reward-hacking tests are the validations our rollout-judge arms lacked/had. Useful for G4 writeup framing.

---

## E. Model-based RL line

### E1. Generalizable Robotic Insertion with World Models (TD-MPC2-based)
- arXiv:2609.28258 — Nicklas Hansen, Iretiayo Akinola, ..., Dieter Fox, Yashraj Narang (NVIDIA et al.) — 23 Sep 2026; IROS-26. **CONFIRMED**.
- Method: one latent world model (proprioception + wrist camera) trained on up to 90 insertion tasks;
  generalist then fine-tuned on held-out objects.
- Numbers: 56% zero-shot on unseen objects vs 7% for a model-free baseline; performance grows with number of training objects.
- Relevance: (a)/(multitask): a *decision-time-planning TD-MPC WM with learned value/reward* succeeds
  real-world; multi-object generalization improving with task count mirrors our (f) positive-transfer
  finding. TD-MPC-line uses learned Q for terminal value (limits rollout horizon exploitation).

No new Dreamer 4 / DreamerV4 follow-up with robot-manipulation numbers was found in-window (searches returned only Dreamer 4 itself, 2509.24527, out of window).

---

# (1) State of the field, Nov 2026 — what is the WM actually USED FOR in the strongest results?

Evidence-weighted, from the items above (many claims are abs-page level; full texts mostly unread):

1. **Representation / auxiliary shaping (strongest, most consistent).** JEPA-WAM (86.3% LIBERO-Plus with
   π0.5), Flex-π (2-7x real bimanual, action-only inference mode), JEPA-x (state-view shapes dynamics),
   DA-LeWM/IDM variants. The WM's value is extracted *without* rollouts at inference. This is
   the same shape as our finding (b).
2. **Selector / reranker over policy proposals within a bounded range.** Planning-Limits (pick among 8
   VLA actions: 65%→77%), Imagine-RL (WM features into a critic over action chunks), SCOUT (LLM proposes,
   WM-MCTS verifies). Strongest evidence that *open-ended* latent planning is range-limited
   (5-10 steps even with a perfect simulator).
3. **RL simulator for VLA post-training.** HaWMPO (+15% LIBERO, G1 67.5→80%), plus pre-window WoVR/
   WMPO/RISE lines. The live problem is hallucination/exploitation; every method now carries a
   reliability gate, reward-model, or conservatism term. Reward-hacking is reportedly dominant (snippet-level).
4. **Data generator.** Pelican-Sim (500 generated trajs: 70→93%), DexTouch-WM. Sturdier than "judge" uses.
5. **Evaluator / policy ranker.** Many high correlations (0.87-0.99) but small n (Pelican n=5), VLM-judge
   dependent, and pre-window. In-window skeptical evidence: WorldEcho (action-blindness off expert
   distribution), No Free Checker (credibility vs availability). Treat as proxy, not ground truth.
6. **Teacher/planner (what our project did).** The bounded evidence in-window says latent planner
   ranking is weak: ARC-Bench (Hit@1 0-8% fixed candidates; closed-loop replanning masks it), D-JEPA, DA-LeWM,
   Traj-LeWM all patch the ranker; success is concentrated in short horizons or with subgoals/hierarchy.
   The strongest *real-robot* numbers in-window are not from rollout-optimized latent planners.

Overall: the field's actual product is "WM as co-trained representation + short-range candidate scorer +
guarded simulator", not "WM as long-horizon planner/judge". This is consistent with the toy project's
measured findings (a)-(e); nothing in-window contradicts them. Genuine caveat: no paper found tests a
*zero-rollout scene-conditioned judge* against rollout judges head-to-head; (b) appears unreplicated
externally (not confirmed absent; search coverage limited).

# (2) Top 5 items most likely to change the toy project's approach (ranked)

1. **ARC-Bench (2609.05461)** — gives a fixed-candidate ranking protocol (Hit@1, regret, Spearman) plus a
   replan-cadence ablation. Cheap to run on our s0 selection / chunked policy and on archived WMs; would
   separate "ranker is broken" from "closed loop rescued it", and it publishes the failure mode of
   finding (a) for released JEPA-WM. Action: add a fixed-candidate ranking audit + k-sweep instrument.
2. **The Planning Limits of Latent World Models (2609.39235)** — shows the horizon ceiling holds even with a
   perfect simulator, and that WM-as-reranker of policy proposals works. Reframes (a) and supports the
   routed/s0-selection form over any return to CEM-as-teacher; suggests subgoal-bounded WM use.
3. **Do Robotic World Models Really Follow Actions? (2608.24885)** — action-blindness off the expert
   distribution (finding (c)) with a benchmark and a training recipe (action-intervention alignment,
   coverage beyond demos). If a generative arm is revisited (G3-b), train with intervention coverage
   and gate with an action-following test.
4. **D-JEPA (2609.24749)** — outcome-supervised candidate-set ranker on top of a frozen latent WM;
   closest published recipe for turning (a)/(e) into a trained, on-distribution selector (our
   router/census data is exactly "executed outcomes over candidate sets"). Needs full-text check
   for transfer failure modes (finding (e)).
5. **JEPA-x (2608.24044)** (with Slot-JEPA 2610.28074 / Better Slots 2608.12078 as the (d) companions) —
   sim-privileged state as a second view through a shared predictor is free in our toy world and targets
   both rollout drift and identity loss; Slot-JEPA/Better-Slots give slot-identity as a measurable
   gate. Lower rank because abs-level evidence only and results on planar/workshop benchmarks.

Honorable mention: HaWMPO's reliability-weighted rollouts (if RL-in-WM is ever scheduled); EpicWorldModel's
variance term as an optimism price for CEM.

# Search coverage / honesty notes
- Search tool metadata is noisy; several ids were confirmed only through WebFetch abs pages, and abs
  pages were summarised by a small model (numbers may be slightly lossy; none contradicted another source).
- Not found in-window: new Cosmos/1X world-model technical reports, new Ctrl-World/WorldGym successors with
  confirmed in-window dates, Dreamer/TD-MPC successors beyond E1, any paper testing zero-rollout vs
  rollout judges. Absence reflects search coverage, not proof of nonexistence.
- Full texts read: ARC-Bench HTML (tables) only; Traj-LeWM per repo note.
