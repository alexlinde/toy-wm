# R5 — THE STEP-UP MEMO

**Date:** 2026-08-22. **Status:** the ladder's final rung (SPEC §2: no
training; the written recipe, the measured boundaries, and the
pre-registered w2 step-up design). R5 closes this project.
**Record:** five experimental rungs (R0–R4.5), ~66 GPU-trained runs,
~$72 of the $150–200 envelope, every verdict pre-registered and priced.

---

## 1. THE RECIPE (what worked, exactly)

A flat end-to-end visuomotor policy — pixels to chunked actions, no
planner, no scaffold, no pretraining — solves single- and multi-task
contact manipulation in a 64 px 2D world at these settings:

- **Observation:** 2 frames of 64×64×3 + 4-d proprio (eff x/z,
  grip-cmd, latched). Perception is NOT a constraint at this
  resolution: a trunk-scale readout localizes objects to 0.15 u mean
  (probe, R4). Never blame the eye without the probe.
- **Trunk:** small CNN → SpatialSoftmax-32 → 128-d cond — PLUS the
  one non-negotiable addition the ladder discovered: an
  **attribute-reconstruction auxiliary** (predict per-slot identity,
  position, goal from cond; 0.01M params; weight 0.1; discarded at
  deploy). Without it the trunk is a position extractor that discards
  attribute binding (decodability = chance) and any task requiring
  variable binding caps at ~63%; with it, decodability = 1.00 and the
  same task reaches 88% (p≈0). Merely CONCATENATING attribute
  features does nothing (p=0.32) — supervision, not availability.
- **Head:** Diffusion Policy (DDPM-100 train / DDIM-10 deploy) when
  the DEMONSTRATOR is multimodal — two-stage sequencing (R2: p≤2e-4)
  or geometry-dependent method choice (R4/4.5 guard: dp 63% vs l1
  50%); plain chunked L1 is its equal when demos are unimodal (R1
  p=0.31; R3 p≥0.18) at a third of the cost. The head lever tracks
  demonstrator ambiguity and NOTHING else — four regimes measured.
- **Chunking:** predict 16, execute 8, replan on fresh obs. Longer
  (32/16) hurts (R2, reactivity trade).
- **Data:** 10² demos per task-context from deterministic,
  observability-pure scripted teachers (A7: teachers act only on the
  student's information set). Success-only filter, last-N val split,
  20+20 video protocol with mandatory eyes. Teacher recipe items paid
  for: velocity-capped push servo, decelerating descents, top-latch
  crane carries, settle-aware finishes, hysteresis, per-step composite
  dispatch (push↔carry by geometry), demonstrated recoveries.
- **Goal specification:** IN PIXELS, and cue geometry matters ~20
  points: a shape/color-mirroring marker AT the goal (a success
  template the policy can lock onto) beats a floor tile landmark
  whose "delivered" state has no distinctive appearance (T1, R4.5).
- **Training:** batch 64, lr 1e-4 AdamW cosine, 60 k steps, EMA for
  dp, fully seeded/deterministic (the determinism repaid itself:
  scene-exact replications across rungs served as free sanity
  anchors). All truth constants in one frozen module; bit-exact
  cross-language physics (doubles, pinned op order) made web = lab.
- **Instrumentation as method:** per-scene truth censuses + paired
  exact McNemar (never sampled CIs); the binding-decodability probe
  and the perception readout are now standing instruments — cheap,
  and twice they overturned a wrong mechanistic story.

## 2. THE MEASURED BOUNDARIES (each priced, none guessed)

1. **Variable attribute binding without supervision** — the recipe's
   hard wall (R4 kill: channels ~25% vs 63% ceiling; wrong-object
   class). CAUSE probe-isolated: action gradients never install the
   binding. CURE measured: §1's auxiliary.
2. **Channel-borne task specification** at 10³ demos: any channel
   (flat token, compositional token, 8-frame demo tape) costs ~38
   points vs goal-in-pixels (p≈0). The tape is NOT special: it equals
   the flat token and loses to compositional slots (B6 falsifier
   FIRED — in-context conditioning is ordinary conditioning at
   trainable scale). What transfers to unseen combinations is
   compositional STRUCTURE (+22/−8, p=0.016), and goal-in-pixels
   composes for free.
3. **Delegation:** a conditioning channel trained always-present is
   TRUSTED even when redundant (R3: wrong token → 2/36; token-gated
   skill suppression confirmed in both heads by the corner probe);
   train-time channel dropout converts collapse to graceful default
   (R4). Corollary: supervision statistics leak into task priors
   (R4.5 aux held-out variance).
4. **Breadth at fixed capacity is not free** (R3: specialists superior
   on 2/3 families, p≤0.019; the tax lands on decision points and
   endgames). Contradicts the parent's scaffolded G1-(f); breadth
   claims need capacity accounting.
5. **Hierarchy** pays only as a TRAINING-TIME scaffold and only where
   sequencing structure exists (R3 F2 p=0.033; oracle ≈ null; nil
   everywhere else — π0.5's claim reproduced in exactly one cell).
6. **The last-nudge/endgame class** (~70% of F2's residual) is
   BEHAVIORAL, not perceptual (probe) and not data-coverage (uniform
   noise nil; targeted recovery states +18/−11 p=0.26): the student
   inherits the demonstrator's stop distribution. Cue geometry (§1)
   is the one lever that measurably moved endgame precision.
7. **Cross-skill recovery does not compose** from single-skill parts
   (corner probe: grip never fires under the push token; pick token
   grips but executes pick semantics). Wall-traps need demonstrated
   composite recovery (teacher v3) or sequenced conditioning.

## 3. THE FRONTIER MAP, AS THIS LADDER READS IT

Every frontier mechanism was caught earning its keep against one
specific ambiguity, or measured inert without it: expressive heads ↔
demonstrator multimodality; conditioning channels ↔ scene ambiguity
(and expensive); hierarchy ↔ deep stage structure at train time;
pretrained VLM backbones ↔ BINDING (they are attribute-supervision
amortized — our aux is the 0.01M-param version of why π0 rides
PaliGemma); GEN's no-LLM bet reads as prediction-objectives-as-
supervisor (B4's family at 270k hours); GEN-1.5's one-shot prompt
does not miniaturize (B6 fired). The toy-cot convergence: language
CoT, sensorimotor prediction, and reconstruction heads are one
mechanism — supervised intermediate scene structure — in three
carriers (research/2026-08-22_scene_report_convergence.md).

## 4. THE W2 STEP-UP (pre-registered design for the parent)

The parent's G2-(ii) found flat policies ≈ 0 where plan-scaffolded
ones held 16/16. This ladder says the flat collapse had nameable,
now-curable causes. The step-up experiment, in order:

- **S1 (the probe pair first, $0):** before ANY training, run the
  perception readout and binding-decodability probes on the parent's
  existing w2 trunks/checkpoints. Prediction: position decodable,
  task-relevant binding at chance. If binding is already decodable,
  this memo's diagnosis does not transfer — stop and rethink.
- **S2 (the minimal flat retry):** one w2 family, goal-in-pixels with
  a success-template cue, 200 deterministic pure-teacher demos, dp
  head, chunk 16/8, attribute-reconstruction aux on the w2 trunk
  (slots = the family's entities; targets = identity/position/goal).
  BAR (pre-registered): flat ≥ 60% where G2-(ii) measured ≈ 0, with
  aux-ablated control ≤ half the aux arm — otherwise the toy result
  does not step up, and THAT is the reportable finding.
- **S3 (the ladder, compressed):** add the second family (breadth
  read at matched capacity), then one sequencing family (head lever
  re-check), each with the census+McNemar+eyes discipline and the
  probes as instruments. Only after S3: revisit the scaffold question
  (does the parent still need plans once binding is supervised?).
- **Port, don't reinvent:** the iron rules (constants module, A7
  teacher purity, no defaults, per-item resume guards, pre-registered
  bars/kills, videos-before-trust), the probe scripts, the paired
  census machinery, and the concurrency/audit RUNBOOK rules. Budget
  shape: each S-step is a $10–30 A100 session under a named cap.

## 5. RECORDED, NOT SCHEDULED

Report-then-act (runtime scene report — the toy-cot/ECoT bridge);
future-prediction aux (B4's full form; reconstruction was its static
cousin); chained instructions with sequenced conditioning (the
corner-recovery composition; plan-execution vs parsing arms); B7's
few-shot-adaptation shape (skipped with the R4 kill; needs a working
recipe first — now exists); capacity-scaled breadth (B5's open half);
act-head removal (post-rung hygiene, key-filtering migration).

## 6. ACCOUNTING

R0 $0 · R1 $5.30 · R2 $9.15 · R3 $20.50 (+wave-3 in R4's session) ·
R4 $16.70 · R4.5 $9.75 ≈ **$62 GPU + margin ≈ $72 total** of the
$150–200 envelope. 10 beliefs in THESIS, all annotated against
evidence; 2 falsifiers fired, 1 resolved positive; every rung's
verdict derived from pre-registered bars by committed readers, with
the negative results priced as findings — which was the point.
