# THESIS — what we believe, and where each belief comes from
(founded 2026-08-20; beliefs are falsifiable inputs to rung designs,
not commitments — each names the evidence that would move it)

## The central bet

**B0. End-to-end learned control (pixels → chunked actions, no
hand-written planner or scaffold) is achievable in a minimal 2D world
at single-GPU cost, and the ingredients that make it work can be
identified one at a time and carried back up to a richer world.**
The parent project (toy-jepa/w2) proved the negative half at its scale:
plan-scaffolded reactive policies work; flat end-to-end policies
collapse (G2-(ii): every flat arm ≈0 while the same checkpoints under
plan-driven sequencing held 16/16). The literature proves the positive
half at small scale (see B1). The open question is the boundary between
them — that boundary is this project's subject.
- **R0–R4 annotation (2026-08-22): the boundary is LOCATED, and it is
  not where the folklore puts it.** End-to-end BC works at 64 px from
  10²–10³ demos for every task whose goal and arguments are carried by
  POSITION (R1 92%, R3 86–92%, even two-stage R2/F2 at ~65%+ with the
  right head). It fails — killed, pre-registered — the moment task
  identity must be carried by ATTRIBUTE BINDING (R4: two
  interchangeable objects bound by color-matching). The probes acquit
  perception (0.15 u readout) and convict the REPRESENTATION: action
  gradients never install the binding (pixels 100% decodable, trained
  trunk at chance). Not data (3× priced), not the head (dp banked),
  not resolution. See B10.

## The 2026-08-22 revision — rethinking the frontier map

With perception measured good and the trunk convicted, the frontier
stacks read differently than they did at founding:

1. **Why every VLA rides a pretrained vision(-language) backbone**
   (π0/PaliGemma, OpenVLA/Prismatic, GEN-0 multimodal): the standard
   story is semantics/instructions. Our ladder suggests a lower-level
   reading — the backbone SUPPLIES ATTRIBUTE BINDING that BC action
   gradients cannot install from scratch. A from-scratch toy trunk is
   the ablation of that choice, and it fails exactly on binding. This
   is now our sharpest transferable claim, and it is testable at toy
   scale (B10 falsifier).
2. **GEN-1.5's one-shot prompt**: at trainable scale the tape
   collapsed into ordinary conditioning (B6 falsifier, R4). Their
   emergence story lives or dies at pretraining scale; nothing about
   the MECHANISM survives miniaturization. What does survive:
   compositional structure generalizes where enumeration cannot (R4
   Q3) — slots, not examples, are the transferable part of task
   specification.
3. **π0.5's hierarchy**: reproduced only as a training-time scaffold,
   only where sequencing structure exists (R3 F2, p=0.033), never as
   runtime decision content — consistent with the parent's G2.
4. **The generalist claim (G1-(f), Octo/π0 folklore)**: breadth was
   NOT free at fixed capacity (R3, specialists superior on 2/3
   families) — capacity/optimization budgets are part of any honest
   breadth claim.
5. **What the frontier's machinery is FOR, per this ladder**:
   expressive heads answer demonstrator ambiguity (R2 sequencing, R4
   method choice — and nothing else); conditioning channels answer
   scene ambiguity (inert until ambiguity was constructed, then
   load-bearing but expensive); hierarchy answers deep stage
   structure at train time; pretrained backbones answer binding. Each
   mechanism has now been caught earning its keep against its
   specific ambiguity — or measured inert without it.

## Beliefs, with sources

**B1. Single-stage contact-rich manipulation is solvable end-to-end
from ~10² demonstrations with an expressive action head.**
- Diffusion Policy (Chi, Feng, Du, Xu, Cousineau, Burchfiel, Song —
  RSS 2023): visuomotor diffusion heads solve Push-T-class tasks from
  ~100–200 demos; the key mechanism is representing MULTIMODAL action
  distributions instead of averaging modes away.
- ACT / ALOHA (Zhao, Kumar, Levine, Finn — RSS 2023): chunked
  transformer action decoding + a CVAE latent solves fine bimanual
  tasks from ~50 demos; chunking fights compounding error.
- Implicit BC (Florence et al. — CoRL 2021): energy-based heads beat
  explicit regression on discontinuous/multimodal tasks; the original
  Push-T evidence line.
- Parent evidence consistent: its dense policies (unimodal regression +
  CE grip) never ran an expressive head — the gap is untested there,
  which is exactly why R1 reproduces the literature recipe first.
- **R1 annotation (2026-08-20, RESULTS R1):** scoped, not falsified.
  With goal-in-pixels and a deterministic observability-clean scripted
  teacher (zero demonstrator action-ambiguity by construction), a
  unimodal chunked L1 head PASSED the R1 bar (34/29/31) and matched
  the diffusion head (McNemar p=0.31). B1's mechanism claim concerns
  demonstrator multimodality (human/stochastic demos) — absent here by
  R0's own A7 design. The head question re-opens at R2 where
  multimodality is structural (stage order/switching), per B2.
- **R3 wrinkle (2026-08-22):** at pooled multitask under world v2 +
  teacher v2, l1-united ≈ dp-united on every family (p≥0.18), with l1
  markedly more seed-stable on the sequencing family. R2's decisive
  dp advantage is regime-dependent; whether the pooled capacity split
  hurts dp specifically, or teacher-v2 reduced demo multimodality, is
  an open attribution (RESULTS R3 #5).
- **R4 resolution of the regime question (2026-08-22):** dp 63% vs l1
  50% on identical XL corpora when the DEMONSTRATOR is multimodal at
  the METHOD level (geometry-determined push-vs-carry). The ladder's
  head story is now three-pointed: parity when demos are unimodal
  (R1), decisive for within-task sequencing multimodality (R2),
  decisive again for method multimodality (R4), parity when neither
  is present at multitask (R3). The lever tracks demonstrator
  ambiguity, exactly as B1's mechanism claim says.

**B2. The binding constraint at longer horizon is SEQUENCING, not
perception or reactive control.**
- **R2 annotation (2026-08-21): confirmed and sharpened.** Boundary
  failure reproduced (flat: stage-1 ~85%, full ~42% — a softened
  G2-(ii)); mechanism identified by eyes as a post-boundary idle trap
  (advance-state near-aliased at 64px/2 frames). BUT the resolving
  ingredient at this scale is HEAD EXPRESSIVITY (dp decisive,
  p≤2e-04), not the hierarchy decomposition — the training-prior and
  commitment levers both measured nil here (see B3 annotation and
  RESULTS R2 #4-5).

Parent, G2-(ii) + r2 (2026-08-13):
subtask identity is already linearly decodable from the trunk
(0.856/0.960), yet flat policies collapse without an external advance
signal; a runtime-predicted subtask stream oscillated 33× the oracle's
and even the ORACLE stream hurt one family. Corollary: hierarchy's
value decomposes into (i) a training-time prior and (ii) a commitment
protocol — not runtime decision content.

**B3. Implicit hierarchy — subtask supervision at training time, null
at runtime — is the transferable form of the frontier's HL/LL split.**
- **R3 annotation (2026-08-22, RESULTS R3): FIRST POSITIVE, off
  notice.** iHL (dp carrier, stage token dropout 0.3, 3 families)
  beat plain united on the sequencing family F2 +33/−17 (p=0.033);
  oracle ≈ null (p=0.86) — a pure TRAINING-TIME scaffold effect,
  exactly the π0.7/Ln form. Nil on F1/F3. Where R2's 2-stage single
  task read nil, richer stage structure pays where sequencing lives —
  the structure-depth hypothesis survives its first test. Modest p,
  one family: supported-not-confirmed; R4+ should retest where stage
  structure deepens further (chained instructions).
- **R2 annotation (2026-08-21, RESULTS R2): NOT reproduced at this
  scale/form.** The π0.7-form stage token (l1 carrier, dropout 0.3,
  200 demos, 2 stages) measured nil: null ≈ plain (p=0.51), oracle ≈
  null (p=0.12/0.80). Scoped, not falsified — the parent's Ln ran at
  w2 scale on richer stage structure; the belief was on notice pending
  R3's multi-task setting (resolved above).
- π0.5 (Physical Intelligence, 2025): joint training with high-level
  subtask prediction; the deployed low-level consumes its own implicit
  decomposition.
- Parent, G2-r2: the Ln arm (training-time subtask supervision, null
  runtime token) recovered the archived pile median 26 (21:10 over
  direct-goal) — the ONE hierarchy form that measured positive.
- Frontier reasoning-VLM planners work through knowledge asymmetry
  (the VLM knows what the LL cannot) plus low-frequency commitment;
  in a closed toy world the asymmetry is absent by construction, so
  only the training-prior and commitment mechanisms transfer.

**B4. Predict the future as a training objective; act reactively at
runtime.**
- **R4 sharpening (2026-08-22): re-motivated as a REPRESENTATION
  shaper.** The binding probe gives B4 its precise toy-scale job:
  a future-prediction (or attribute-reconstruction) auxiliary should
  force the trunk to RETAIN what action gradients discard. The
  standing lever now has a measurable target — trunk binding
  decodability — and belongs in the tile-rerun phase's arm grid.
- **R4.5 annotation (2026-08-22): the objective family DELIVERED** —
  attribute reconstruction (a static cousin of future-prediction) at
  0.01M params / weight 0.1, discarded at deploy, was the single
  largest capability lever the ladder has measured (+25 points, p≈0,
  RESULTS R4.5). The full future-prediction form remains untested
  (the parent's B4 evidence + this result make it the obvious next
  objective if the program continues past R5).
- DYNA-2 (2026; see research/2026-08-18_pseudocode_diff_dyna2.md):
  ablations show joint future-prediction training beats action-only at
  every data scale, while the deployed policy never consumes a
  predicted future.
- Parent, G3 (2026-08-13→16): the zero-rollout verdict — no runtime
  WM rollout improved any decision, on two substrates and two loop
  forms; and W2-era: don't ask the WM to predict what proprioception
  determines.
- Untested in the parent at policy level (the U4 cell died with G4's
  kill) — a cheap standing lever here.

**B5. Data breadth beats specialist depth at matched content.**
- **R3 annotation (2026-08-22, RESULTS R3): CHALLENGED at toy scale.**
  United vs matched-content specialists, end-to-end, fixed
  capacity/steps: specialists superior on F2 (p=0.019) and F3
  (p=0.003, near-ceiling); parity on F1. The breadth tax concentrates
  at decision points (stage boundaries, incl. observed cross-family
  mode leakage) and precision endgames — the places capacity
  shortage shows first (united train loss 0.0105 vs 0.0066
  single-family). Opposite sign to the parent's G1-(f), whose united
  arm ran under the plan scaffold (decision points externalized) —
  consistent with, not contradicting, the scaffold story. Standing
  falsifier: does the tax vanish with capacity/steps scaling (the B7
  shape question)? Untested here; candidate R4+ rider.
- Parent, G1-(f) (2026-08-12): the united demos-only multitask arm beat
  matched-content specialists on every seed-pair (knock 16 vs 7, pile
  26 vs 1 medians, McNemar decisive).
- Frontier: every generalist stack (Octo RSS 2024, OpenVLA 2024, π0
  2024, GEN-0 2025) trains one model on pooled cross-task data; the
  often-repeated "generalists lose to matched specialists" folklore
  did not survive our own measurement.

- **R7c wrinkle (2026-11-14, RESULTS R7c):** breadth paid for
  COMPOSITION even where it did not pay for per-family success: a
  marker model trained on F4 alone did the never-trained pairing
  52 / 216, R7b's joint marker model (its arm R3) 143 (p = 2e-18).

**B6. Distillation does not absorb a population; conditioning might.**
- **R4 annotation (2026-08-22, RESULTS R4): the third family's
  falsifier FIRED.** Trained-for prompt-tape conditioning ≈ the flat
  task token on a never-trained task variant (p=1.0) and LOSES to a
  compositional token (p=0.0026), far below its 40% bar. At trainable
  toy scale, in-context conditioning IS ordinary conditioning — the
  GEN-1.5 "physical prompt" adds nothing the token doesn't. Scoped to
  64 px / 1.5k demos / from-scratch; their emergence-at-270k-hours
  claim was never testable here. The positive residue: COMPOSITIONAL
  structure transfers to unseen combinations where enumeration cannot
  (+22/−8, p=0.016) — the channel that generalizes is the one with
  slots, not the one with examples.
- **R3 mechanism note (2026-08-22): redundant channels capture
  control.** The R3 task token added nothing over pixels when correct
  (p≥0.11) yet a wrong token collapsed F2/F3 to 2/36 and 5/36
  (p≤1e-05) — right skill, wrong task, both directions, confirmed by
  eyes. A conditioning channel trained always-present is TRUSTED even
  when redundant; the model delegates task identification to it.
  Design rule for R4 tapes/tokens: train-time channel dropout is
  mandatory, or delegation is built in (and the deploy-time channel
  becomes a single point of failure).
Parent: seven excluded mechanisms across off-policy distillation
(e3b→p5, six) and on-policy DAgger-style relabel (G4, the seventh —
audited step-exact and still lost stable-but-worse). The untested third
family is IN-CONTEXT conditioning: GEN-1.5 (Generalist AI, 2026-08 —
research/2026-08-20_generalist_gen15_sweep.md) shows a demo tape in
context acquiring a task with zero gradient updates at 270k-hour scale
(59% one-shot / 83% few-shot). At toy scale nothing emerges — R4
trains for it explicitly. DAgger itself: Ross, Gordon, Bagnell
(AISTATS 2011); the imitation-gap frame:
research/2026-07-27_imitation_gap_and_privileged_teachers.md.

**B7. Scale buys adaptability more than raw capability.** GEN-0
(2025-11): claimed power-law scaling of downstream POST-TRAINING error
with model/data size (the dependent variable is adaptation, not
zero-shot), with an ossification phase transition below ~7B. We cannot
test the law's magnitude at toy scale; we CAN test its shape (does
pretraining breadth improve few-shot adaptation on held-out tasks —
R3/R4 read).

**B8. Teacher-student observation mismatch caps imitation.** Parent:
the eleven-round retrieve ceiling diagnosed as an imitation gap
(observation aliasing — the F4 era close); the privileged-teacher
literature survey (research/2026-07-27_imitation_gap_and_privileged_
teachers.md, incl. LocoFormer CoRL 2025 and the shortcut-learning
line). Design consequence: R0's scripted teachers must act only on
information the student's observation carries, or the gap is designed
in from day one.

**B10. Action gradients do not install task-relevant perception;
binding must be SUPERVISED.** (New, 2026-08-22; verb revised same day
by the R4.5 result.)
- **R4.5 annotation (2026-08-22, RESULTS R4.5): SUPPORTED, revised.**
  The attribute-reconstruction auxiliary (candidate b) took the
  variable-binding task 63% → 88% (p≈0, every seed) and drove trunk
  binding decodability from chance to 1.00/1.00/1.00 — the
  pre-registered mechanism correlation exact. The architectural
  candidate (a) was NULL (p=0.32) with decodability barely off chance
  DESPITE the attributes sitting in its inputs: availability is not
  selection. Supervision is the operative verb — which is also the
  correct reading of why VLA backbones work (their pretraining
  supervised the attributes) and of GEN's no-LLM bet (prediction
  objectives as the supervisor; see the scene-report convergence
  note). Caveats carried: the supervision's label statistics leak
  into task priors (aux held-out variance {32,25,6}); static binding
  needs none of this (T2); goal-cue geometry is a separate ~20-point
  endgame effect (T1). Evidence: R4 probe pair — object x readable to 0.15 u and
the commanded object 100%-decodable from pixels, yet the trained
trunk's conditioning vector holds binding at chance; meanwhile the
same trunk supports 90%+ control wherever position proxies exist.
Supply candidates, in expected order of toy-scale cost: (a)
architecture (attribute-preserving features — e.g. per-keypoint
channel descriptors alongside coordinates), (b) auxiliary objectives
(B4's future-prediction / attribute reconstruction), (c) pretrained
backbones (the frontier's answer — see the 2026-08-22 revision §1).
Falsifier: an attribute-preserving trunk fails to lift the F4 marker
ceiling above the position-proxy regime → the binding diagnosis is
wrong or incomplete. This belief is the tile-rerun phase's subject.

- **R7c annotation (2026-11-14, RESULTS R7c): the supervision B10
  asks for can be small and from scratch, and WHERE the instruction
  enters matters as much.** With the marker replaced by instruction
  tokens, the never-trained pairing went late fusion 74 / 216, FiLM
  early fusion 92, FiLM plus a grounding auxiliary (regress the
  commanded object's and the destination's x) 176 (p = 2e-31 against
  the marker model's 52). The supervised quantity that installs
  binding is the INSTRUCTION-CONDITIONED position: a few auxiliary
  outputs, no reconstruction, no pretrained backbone. This weakens
  the 2026-08-22 revision §1 reading that a pretrained backbone is
  what supplies binding — at this scale a grounding loss does.
- **R8 annotation (2026-11-17, RESULTS R8; design
  `2026-11-14_r8_design.md` #31, #40, #43): SUPPORTED again, and the
  supervision does not need demonstrations.** In the wider instruction
  space one never-demonstrated pairing (blue → pedestal) stayed at
  126 / 303 with one joint FiLM generator. Separate object and
  destination generators took it to 275; per-frame position labels
  plus grounding co-training (the grounded outputs trained under all
  six instructions of each scene, no action loss) to 302 / 303, with
  trained rows up as well (3,055 against 3,038 of 3,072). The
  from-scratch retrain repeats it: blue → pedestal 303 / 303, all
  never-demonstrated rows 687 / 690 against 2,544 / 2,550 trained
  (99.6% against 99.8%), and 822 / 822 through the whole system from
  typed instructions.
  - What this claims: the policy is ASKED where every pairing's
    object and destination are, without being shown that pairing's
    actions, and the actions then compose. Composition is bought by
    supervising grounding over the whole instruction space.
  - What it does not claim: the hold-outs are never demonstrated, but
    they are not unseen; their object and destination are located in
    training. The position labels come from the simulator (SPEC §9);
    a real robot would need a tracker or annotation for them.
  - The first co-training build regressed trained rows (3,008 against
    3,038) because its labels were the object's START position and
    went stale once the object moved; labels of the CURRENT frame
    fixed it. Auxiliary targets must be true of the frame they are
    attached to.

**B9. Measurement is the product.** Per-scene truth tables, paired
dominance reads, pre-registered bars/kills, and eyes-on-video are what
made every parent negative a FINDING instead of a vibe. The entire
toy-jepa record is the evidence. This project inherits the discipline
at reduced scale, not reduced rigor.

## What would change our minds (standing falsifiers)

- R1 failing with faithful literature recipes → our substrate or
  reimplementation is defective (fix), OR the literature results don't
  transfer even one world over (a major, reportable surprise).
- R2 solved by expressive heads + chunking ALONE → B2's sequencing
  story was an artifact of the parent's unimodal heads; the scaffold
  finding gets re-read.
- ~~R4 prompt-conditioning matching R3's token form at equal data →
  B6's third family collapses into ordinary conditioning~~ **FIRED
  2026-08-22** (RESULTS R4 #3): tape ≈ flat token, loses to comp.
- ~~Tile-rerun phase: an attribute-preserving trunk failing to lift
  the binding ceiling → B10 wrong or incomplete~~ **RESOLVED
  2026-08-22 (RESULTS R4.5): the supervised trunk lifted the ceiling
  63%→88% (p≈0) with the mechanism instrument at 1.00; the
  UNSUPERVISED attribute trunk failed — B10 survives with its verb
  corrected to SUPERVISED.**

## Reference index (full reads live in research/)

Parent-project records: toy-jepa RESULTS.md / LEARNINGS_LATEST.md /
history/ (the era archives) — cited above by round tag.
Copied literature/mechanism docs: see research/README.md.
Primary external: Diffusion Policy (RSS 2023) · ACT/ALOHA (RSS 2023) ·
IBC (CoRL 2021) · DAgger (AISTATS 2011) · Octo (RSS 2024) · OpenVLA
(2024) · π0 (2024) / π0.5 (2025) · GEN-0 (2025-11) / GEN-1 (2026-04) /
GEN-1.5 (2026-08, generalistai.com/blog/gen-1.5) · DYNA-2 (2026, via
pseudo-code diff) · RECAP (via pseudo-code diff) · LocoFormer (CoRL
2025).

## B11 (added 2026-11-07, reopening — SPEC §7)

**B11. Learning from the policy's own experience against an outcome
reward is the step after imitation, and it is affordable here.** Source:
the 2026-11-07 sweeps — Skild Physical Self-Play (post-training needed
because imitation is "capped at human capability"; score-only reward,
no teacher), Gemini 4 Argon for Robotics (verifier-gated curricula,
`reward == 1.0` kept, fumbles down-weighted), Real-Time EXPO-FT
(42→97% from an edit policy over a chunk generator, ≤10 min online),
Q-Planning (SFT-on-own-successes stalls at 55/30% where Q-weighting
reaches 90/80%). Our own evidence: R5 §2.6 — the endgame residual is
behavioral, inherited from the demonstrator's stop distribution, which
BC cannot exceed by construction. Parent caveat: the parent's seven
post-imitation attempts were all OFFLINE BC variants (self-imitation,
trace distillation, RECAP advantage-conditioning, relabeling) and all
failed; on-policy RL from outcome reward was never run in either
project. **Falsifiers:** (i) RL on the R5 base fails to move the
measured residuals at a pre-registered budget → the residual is not
reward-reachable at this scale (re-read B11); (ii) the teacher-free
family cannot be acquired from reward without a scripted bootstrap →
"no scripted controller" holds only at runtime at this scale (a priced
finding, not a defect).

**R6 annotation (2026-11-07, RESULTS R6; design amendments #4–#6).**
B11 **supported in part; neither falsifier cleanly fired.**
- (i) **The residual is partly reward-reachable.** Critic selection
  plus a small edit actor over the frozen base (A2) closed half the F2
  gap (66 → 87/108, p = 0.0025, on the 0.50 bar). That is the first
  post-imitation gain in either project. At equal env steps it beats
  online SFT on the policy's own successes (A3: 68, NULL; A2 vs A3
  p = 0.009). RL removed the stage-1 and boundary-decision failures.
  **The endgame stop class (R5 boundary 6) survived every arm**, so
  "inherited stop distribution" is the part not reachable by
  selecting or nudging base draws at β ≤ 0.1.
- (ii) **Teacher-free acquisition needs a foothold.** From base
  p0 ≈ 0–3.6%, 500k steps of sparse reward did not acquire TF1 and
  acquired TF2 on the one seed with the highest p0 (8/108, genuine
  stacks by eyes). The falsifier half-fires: "no scripted controller"
  holds at runtime only where the base already samples the task
  occasionally. A bootstrap (curriculum, shaped starts, or a broader
  base) is the priced next lever.
- (iii) **Continual carry forgets.** The ACCRUE-style anchor plus 1:1
  critic replay did not protect the RL-acquired F2 gain (87 → 56/63)
  when the actor was carried to a new family. Gains made by
  deploy-time argmax live in the critic/actor, not the base, and are
  as fragile as the critic.

**R7 / R7b annotation (2026-11-13, RESULTS R7, R7b).** B11
**challenged at this scale: RL reached the residual and still did not
earn its place.**
- **R7:** joint RL removed the endgame stop class that survived R6
  (Q-e PASS, 32 of 34). The gain could not be distilled into the base
  (Q-d FAIL: F2 retention 18 / 33, so the critic and edit actor had
  to stay at deploy), and at full edit strength RL cost F4.
- **R7b:** on a from-scratch base with recovery starts, RL passed
  "no cost" only at select-only, and the teacher-free families were
  NOT ACQUIRED at every rule (TF1 2 / 4 / 2 of 36 per seed).
  Falsifier (ii) fired at the budgets tried.
- **What closed the residuals instead was demonstration coverage:**
  teacher recovery demos from near-miss starts (1,308 against 858 on
  near-miss starts, p ≈ 3e-86; R7 #12–#14) and, in R7c, a fine-tune on
  states where the teacher takes over from the running policy (TAKE,
  DAgger-shaped). The adopted recipe from R7b on is imitation only.
- **Read:** with a scripted teacher available, widening the state
  distribution of the demonstrations was cheaper than learning from
  reward. B11's premise (imitation is capped at the demonstrator)
  binds only where no better demonstrator can be queried — which is
  the frontier's situation, not this lab's.
