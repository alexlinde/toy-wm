# The imitation gap, privileged teacher–student distillation, idle-segment pathologies, and hybrid executors

**Date:** 2026-07-27

**Scope:** Online literature sweep: the imitation gap, privileged
teacher-student distillation, idle-segment pathologies, and hybrid
scripted+learned executors — commissioned to diagnose the F4-c retrieve-executor
ceiling in the toy-jepa project.

**Orchestrator summary.** The described symptom set — a privileged-pose FSM
teacher, a 60-dim sparse-observation student, mean-blended wandering under an
MSE head that flips to mode-committed freezing under a K=5 MDN, a detector
channel that is near-blind on the exact object the skill manipulates, eleven
one-knob rounds that all failed, and two DAgger passes that did not move the
number — maps almost point for point onto what the literature calls an
**unrealizable-teacher / state-aliasing imitation gap**, and *not* onto an
action-head-capacity or data-quantity problem. Three independent results
converge: (1) Weihs et al. (NeurIPS 2021) prove the imitation-optimal student
under partial observability is the *marginal* of the teacher's policy over the
unobserved state, which is literally the mean-blend signature; (2) Kim et al.
(2025) prove that under state aliasing the realizability error of a DAgger
dataset grows *monotonically* with every round (they report 0% success for
standard DAgger), which explains why interactive correction from the policy's
own failure states did nothing; (3) the idle/pause literature (Chi et al. RSS
2023; Chen et al. 2025; Codevilla et al. ICCV 2019) documents that when
demonstration data contains small/no-op actions in exactly the high-precision
engagement regions, policies acquire a dominant "hold" mode that a *mixture*
head commits to rather than dissolves — and that scaling demonstrations can make
this worse, not better. The remedy classes the literature most strongly
endorses, in order, are: enrich the student observation until the teacher is
realizable (with a probe from student observation → privileged variable as the
go/no-go test, per the RMA/Lee lineage); constrain or retrain the teacher to be
student-observable (A2D, SITT, TSRA); and only then interactive IL or IL+RL.
Retaining a scripted executor for the blocked skill families is well-precedented
(PerAct/RVT, ReinforceGen, MAPLE, OK-Robot) with off-the-shelf calibrated
switching criteria (Bayesian Controller Fusion, ThriftyDAgger, KnowNo,
Sentinel). No paper in the sweep offers a principled stopping rule for skill
distillation; the nearest substitutes are Lin et al.'s per-environment demo
saturation threshold, Codevilla's "more data made it worse" result, and Kim et
al.'s monotonic realizability-error growth.

---

## Verification notes

- Quoted text in quotation marks was extracted from the paper's own text or
  abstract via fetch, unless a line explicitly says otherwise.
- Two fetches returned unreliable or garbled output and were **not** trusted:
  the ACT/ALOHA RSS PDF (`roboticsproceedings.org/rss19/p016.pdf`, returned a
  wrong title) and the Codevilla ICCV PDF (403 from CVF; the arXiv PDF exceeded
  the fetch size limit). For both, authoritative substitutes were fetched
  instead (arXiv abstract page for ACT; ar5iv HTML for Codevilla) and only what
  those confirmed is reported.
- One quantitative claim is marked **secondhand**: the "~85% of dexterous
  manipulation failures contain idling" figure for PIP came from a search
  summary, not from the abstract text, which reports only the 15–35%
  improvement. Treat the 85% as approximate pending a body-text read.
- The widely repeated framing that ACT's chunking is motivated by *pauses*
  making demonstrations non-Markovian is **community-standard reading, not a
  verbatim ACT quote**. The verified ACT abstract wording is
  "non-stationary", not "pause".
- Papers listed in the final "peripheral leads" section were surfaced by search
  but **not fetched**; their descriptions are secondhand from search snippets
  and should be verified before being relied on.

---

## 1. The imitation gap / privileged-teacher realizability

### 1.1 The diagnosis (canonical statements)

**Bridging the Imitation Gap by Adaptive Insubordination (ADVISOR)** — Luca
Weihs, Unnat Jain, Iou-Jen Liu, Jordi Salvador, Svetlana Lazebnik, Aniruddha
Kembhavi, Alexander Schwing; NeurIPS 2021.
https://arxiv.org/abs/2007.12173

> "When the teaching agent makes decisions with access to privileged
> information that is unavailable to the student, this information is
> marginalized during imitation learning, resulting in an 'imitation gap' and,
> potentially, poor results."

The load-bearing theoretical content: the IL-optimal student policy is the
*expectation of the teacher's action distribution over the unobserved state*.
So on any observation where the teacher's action depends on hidden state, the
imitation loss actively pushes the student toward a (possibly useless) average
of incompatible expert actions. They further show that *gradual* IL→RL
annealing — the standard prior fix — fails on tasks that require **frequent
switching between exploration and memorization**. ADVISOR's remedy is per-state
adaptive weighting of the IL and RL losses, using an auxiliary
**observation-only policy** whose disagreement with the teacher localises the
states where the teacher is unimitable. Evaluated on gridworlds, multi-agent
particle environments, and high-fidelity 3D simulators; beats pure IL, pure RL,
and their sequential and parallel combinations.

**Robust Asymmetric Learning in POMDPs (A2D)** — Andrew Warrington, J. Wilder
Lavington, Adam Ścibior, Mark Schmidt, Frank Wood; ICML 2021 (PMLR v139).
https://arxiv.org/abs/2012.15566 · https://proceedings.mlr.press/v139/warrington21a.html
· code: https://github.com/plai-group/a2d

> "The expert does not know what the trainee cannot see, and so may encourage
> actions that are sub-optimal, even unsafe, under partial information."

They derive an update which, applied iteratively to the expert, maximises the
expected reward of the **trainee's** policy — i.e. the objective optimises an
expert that accounts for the student's observational limits. The resulting
algorithm, **adaptive asymmetric DAgger (A2D)**, jointly trains expert and
trainee. Outperforms both imitating a fixed expert and direct RL. This is the
canonical **"learnable teacher"** result and the earliest clean statement that a
*fixed* privileged expert can simply be unrealizable for a partially-observed
student.

**Distilling Realizable Students from Unrealizable Teachers** — Yujin Kim,
Nathaniel Chin, Arnav Vasudev, Sanjiban Choudhury (Cornell); 2025.
https://arxiv.org/abs/2505.09546 (HTML: https://arxiv.org/html/2505.09546)

Formalised as a **Contextual MDP**: teacher state is `s̃ = (c, s)` with
privileged context `c`; the student observes only `s` through a surjective
mapping. This produces **state aliasing** — multiple teacher states collapse to
one student observation, so the teacher's optimal action becomes *inconsistent
from the student's point of view*. The key negative result for DAgger: querying
the teacher at all student-visited states accumulates conflicting labels at the
same student state,

> "the dataset at a given student state sₙ grows as:
> D(sₙ) = {(sₙ,c₀,a₀), (sₙ,c₁,a₁), …}"

so the realizability error δ **grows monotonically** with each round — every new
query can add a conflicting label — and the policy diverges. Reported: "DAgger
achieves 0% success on most tasks due to conflicting labels." Remedies:
**CritiQ**, which queries the teacher only at *critical* states (identified by a
discriminator `G_φ` flagging states outside the teacher's visited support,
`G_φ(sₜ) < κ`), and **ReTRy**, an RL-based complement. Tasks: drawer search,
block pushing, navigation in sim; real-robot drawer manipulation. ReTRy holds
100% transferring to real; CritiQ drops to 66% under sim-to-real shift.
**This is the strongest formal statement in the literature that more DAgger
cannot fix an aliased observation.**

**Sequence Model Imitation Learning with Unobserved Contexts** — Gokul Swamy,
Sanjiban Choudhury, J. Andrew Bagnell, Zhiwei Steven Wu; 2022 (final rev. Jan
2023). https://arxiv.org/abs/2208.02225

The complementary *positive* result and the axis that separates it from Kim et
al. When the problem is **asymptotically realizable** — the hidden context *is*
recoverable from the episode history — on-policy / interactive IL (DAgger,
moment matching) provably performs **implicit system identification**, while
off-policy BC on histories fails with a characteristic pathology they name
**latching**: "a naive repetition of past actions", which arises because the
off-policy objective treats the learner's own earlier suboptimal actions as
expert demonstrations. Evidence: sharp phase transitions in toy bandits (
off-policy sometimes fails *asymptotically*); in continuous control, off-policy
methods **degrade when given access to history**. Read jointly with Kim et al.
this gives the operative decision rule: *realizable-from-history →
interactive IL helps; aliased → interactive IL hurts.*

**Causal Confusion in Imitation Learning** — Pim de Haan, Dinesh Jayaraman,
Sergey Levine; NeurIPS 2019, pp. 11693–11704.
https://proceedings.neurips.cc/paper/2019/hash/947018640bf36a2bb609d3557a285329-Abstract.html
· code: https://github.com/pimdh/causal-confusion

Discriminative BC is non-causal: "the training procedure is unaware of the
causal structure of the interaction between the expert and the environment."
The counter-intuitive headline: **access to *more* information can yield worse
performance** ("causal misidentification"). Remedy: targeted interventions —
environment interaction or expert queries — to determine the correct causal
model among candidates. The relevant transfer: an input channel that merely
*correlates* with the right action inside the demonstration distribution, but
is not its cause, will be latched onto and will fail off-distribution.

**Fighting Copycat Agents in Behavioral Cloning from Observation Histories** —
Chuan Wen, Jierui Lin, Trevor Darrell, Dinesh Jayaraman, Yang Gao; NeurIPS
2020. https://arxiv.org/abs/2010.14876

In partially observed settings with temporally correlated expert actions, the
imitator "cheats" by predicting the expert's **previous** action rather than
the next one — the **copycat problem**. Remedy: an adversarial objective that
strips excess information about the previous expert action from the feature
representation while retaining what is needed to predict the next action, via a
**Target-Conditioned Adversary (TCA)** — the adversary predicts the previous
action *conditioned on the current action*, so only genuinely unshared
information is removed.

**Keyframe-Focused Visual Imitation Learning** — Chuan Wen, Jierui Lin, Jianing
Qian, Yang Gao, Dinesh Jayaraman; ICML 2021 (PMLR v139).
https://arxiv.org/abs/2106.06452 ·
http://proceedings.mlr.press/v139/wen21d/wen21d.pdf

Explains the "seemingly paradoxical results [that] show better performance for
policies that only access the most recent observation": history-conditioned
policies get corrupted by action correlations in demonstration data. Remedy:
**upweight demonstration keyframes corresponding to expert action
changepoints**, on the reasoning that keyframes carry the actual decision
information while "intervening frames often show static or repeated actions."
Beats causal-graph learning and deep information-bottleneck baselines,
consistently improves image-based Gym MuJoCo control, and "resolves a
long-standing issue in behavioral cloning for driving" on CARLA. (Overlaps §3
— this is the cleanest citation for *reweighting away from hold-still frames*.)

**Fighting Fire with Fire: Avoiding DNN Shortcuts through Priming** — Chuan
Wen, Jianing Qian, Jierui Lin, Jiaye Teng, Dinesh Jayaraman, Yang Gao; ICML
2022 (PMLR v162). https://arxiv.org/abs/2206.10816 ·
https://proceedings.mlr.press/v162/wen22d.html ·
code: https://github.com/AlvinWen428/fighting-fire-with-fire

DNNs find shortcut solutions that fail under minor distribution change. Their
fix: supply an additional **"priming" feature** computed from task-relevant key
input features — usually a *coarse output estimate* — e.g. prioritising recent
frames over past frames for visual imitation, or salient foreground over
background for classification. Theoretically framed as "priming distracts the
optimizer away from poor shortcuts by creating better, simpler shortcuts."
Evaluated on NICO classification, MuJoCo control, CARLA driving; beats
state-of-the-art feature-selection and data-augmentation approaches.

### 1.2 Newer (2024–2026) work, mostly on the "fix the teacher" branch

**Student-Informed Teacher Training (SITT)** — Nico Messikommer, Jiaxu Xing,
Elie Aljalbout, Davide Scaramuzza (UZH Robotics and Perception Group); ICLR
2025. https://arxiv.org/html/2412.09149v2 ·
https://rpg.ifi.uzh.ch/docs/ICLR25_Messikommer.pdf ·
https://openreview.net/forum?id=Dzh0hQPpuf

Diagnosis: "the teacher tends to over-rely on its full observability of the
environment without considering the more limited observation space of the
student", producing target actions that are *uninferable* from the student's
inputs. Method has three parts: (1) modified teacher objective — maximise task
reward **while minimising KL divergence between teacher and student actions**,
penalising states with significant action mismatch; (2) a **proxy student**
network that predicts the student's action from *teacher* observations, so
high-dimensional student observations need not be rendered during teacher
training; (3) a **shared action decoder** across teacher, student, and proxy to
align feature spaces without separate behaviour policies. Training alternates
rollout (with KL penalty), policy update (KL gradient supervision), and
alignment (paired observations, L1 encoder alignment). Results: **Color Maze**
(teacher learns to avoid maze paths invisible to the student); **vision-based
quadrotor flight 46% vs 8% for DAgger**, with emergent camera-forward
orientation; **drawer opening 88% vs 34% for DAgger**, with the teacher learning
gripper behaviours that minimise self-occlusion. Note the emergent behaviour:
**the teacher learns to act so that the student can see what it needs.** The
teacher–student action KL is their *measure of imitability* and is used both as
a reward penalty and as a direct loss term.

**Teacher-Student Representational Alignment for Reinforcement Learning-Driven
Imitation Learning** — Meraj Mammadov, Pedro Zuidberg Dos Martires, Johannes
Andreas Stork; 2026 preprint (arXiv:2605.28372v1).
https://arxiv.org/abs/2605.28372 · https://openreview.net/forum?id=FKF1d65Qtf

Names the "**irreducible imitation gap**": the performance gap that appears when
teacher and student are learned in isolation and the teacher is free to exploit
privileged state. Method: learn a **shared embedding space via contrastive
self-supervised learning (InfoNCE)** that retains only information common to
both observation spaces, with alternating phases (embedding learning; teacher
policy learning with PPO on the shared embedding; **gradient blocking** so
policy gradients never update the encoders and therefore cannot extract
agent-private information), plus alignment and stability losses. Claim:
**imitable teachers by construction**, with unmodified rewards and no post-hoc
RL finetuning. Environments designed to expose imitation gaps: **TunnelVision**
(gridworld navigation with visibility constraints) and **CollectHealth** (3D box
collection with limited field of view). Near-zero imitation gaps (0.00 and 0.01
respectively) with high teacher performance. Positions itself against SITT,
which "modifies the original reward function" and requires difficult
hyperparameter tuning.

**A Bayesian Solution To The Imitation Gap (BIG)** — Risto Vuorio, Mattie
Fellows, Cong Lu, Clémence Grislain, Shimon Whiteson; 2024.
https://arxiv.org/abs/2407.00495

Sharpens the *behavioural* consequence of the gap: when the expert observes the
full Markov state and the imitator does not, "the expert will not demonstrate
the **information-gathering behavior** needed by the agent." Two-stage method:
Bayesian inverse RL over expert demonstrations with a prior penalising
unexplained exploratory behaviour to infer a **reward posterior**, then a
Bayes-optimal policy conditioned on that posterior, which can explore where the
expert never needed to. Results show test-time exploration emerges under an
imitation gap while standard performance is retained when no gap exists.

**IGDrivSim: A Benchmark for the Imitation Gap in Autonomous Driving** —
Clémence Grislain, Risto Vuorio, Cong Lu, Shimon Whiteson; 2024 (rev. Mar
2025). https://arxiv.org/abs/2411.04653

Verbatim from the abstract: "discrepancies between human perception and the
self-driving car's sensors can introduce an imitation gap, leading to imitation
learning failures… Our experiments show that this perception gap between human
experts and self-driving agents can hinder the learning of safe and effective
driving behaviors. We further show that **combining imitation with reinforcement
learning, using a simple penalty reward for prohibited behaviors, effectively
mitigates these failures.**" Built on the Waymax simulator; open-sourced. This
is the cleanest *isolated perception-gap* benchmark: the expert is unchanged and
only the agent's perception is restricted.

**Privileged Sensing Scaffolds Reinforcement Learning (Scaffolder)** — Edward
S. Hu, James Springer, Oleh Rybkin, Dinesh Jayaraman; ICLR 2024 Spotlight.
https://arxiv.org/abs/2405.14853 · https://penn-pal-lab.github.io/scaffolder/ ·
code: https://github.com/penn-pal-lab/scaffolder

The structural alternative that sidesteps the gap entirely: exploit privileged
sensing in **critics, world models, reward estimators and other training-time-
only components**, never in the deployed actor — so no unrealizable action
target is ever imposed on the student. Framed as "sensory scaffolding":
observation streams a master does not need may still aid a novice learner.
Introduces the **S3 suite** of ten simulated robotic tasks spanning practical
sensor setups (e.g. training-time motion-capture or tactile sensing, deployment
with one cheap camera).

**Asymmetric Actor Critic for Image-Based Robot Learning** — Lerrel Pinto,
Marcin Andrychowicz, Peter Welinder, Wojciech Zaremba, Pieter Abbeel; RSS 2018.
https://www.roboticsproceedings.org/rss14/p08.pdf

The origin of that lineage: **critic trained on full states, actor trained on
images**, combined with domain randomisation; real-robot picking, pushing, and
block moving. Privileged information accelerates training without ever entering
the deployed policy's input.

**Learning by Cheating** — Dian Chen, Brady Zhou, Vladlen Koltun, Philipp
Krähenbühl; CoRL 2019 (PMLR v100). https://arxiv.org/abs/1912.12294 ·
code: https://github.com/dotchen/LearningByCheating

The canonical two-stage privileged→sensorimotor distillation that *works*: stage
1 trains a privileged agent observing ground-truth layout and all traffic
participants; stage 2 uses it as a teacher for a purely vision-based
sensorimotor agent. Substantially beat the state of the art on CARLA and
NoCrash. Worth naming *why* it works, as contrast: the student's front camera
largely does contain what the privileged agent used, stage 2 is on-policy
(DAgger-style), and the supervision is white-box (the teacher's full action
distribution / waypoint targets, not just an argmax action).

### 1.3 Answer to the remedy-taxonomy question

The literature does **not** treat (i)–(iv) as interchangeable. It conditions
each on *realizability* — i.e. on whether the privileged variable is recoverable
from what the student can observe (possibly over history):

| Remedy class | Papers | Applies when |
|---|---|---|
| **(i) Enrich the student's observation until the teacher is realizable** | robomimic L4 ("observation design matters greatly"); Lee et al. 2020 and Miki et al. 2022 (belief-state / privileged reconstruction); Learning by Cheating | The missing variable is observable-in-principle from the student's sensors, or recoverable from history. Cheapest and most robust when true; the whole sim2real teacher–student lineage is built on this branch. |
| **(ii) Constrain / retrain the teacher to be student-observable ("learnable teacher")** | A2D (ICML 2021); SITT (ICLR 2025); TSRA (2026); restricted-observation teachers | The privileged variable is genuinely unobservable to the student **and** the teacher is retrainable (an RL loop or a re-derivable planner exists). Reports the largest gains over DAgger in the sweep: 8%→46% (quadrotor), 34%→88% (drawer). |
| **(iii) Mix IL with RL (ADVISOR-style)** | ADVISOR (NeurIPS 2021); IGDrivSim (2024); BIG (2024) | A reward, penalty, or verifier signal exists **and** the student needs behaviour the teacher never demonstrates — information gathering, active perception, exploration. ADVISOR specifically for tasks needing frequent explore↔memorise switching, where sequential IL→RL annealing fails. |
| **(iv) DAgger variants** | Swamy et al. 2022 (pro, under asymptotic realizability); Kim et al. 2025 (contra, under aliasing); CritiQ; ThriftyDAgger; LazyDAgger | Only when the hidden context **is** inferable from history. Under aliasing, standard DAgger provably degrades (δ grows monotonically; 0% success reported), so the salvage is *selective* querying at critical states, or gated/hysteretic switching. |

A fifth structural option, orthogonal to (i)–(iv): **never impose the
privileged action target at all** — put privileged information in the critic,
world model, or reward estimator only (Asymmetric Actor Critic, RSS 2018;
Scaffolder, ICLR 2024).

---

## 2. Teacher–student practice in sim2real RL (the RMA lineage)

**Learning quadrupedal locomotion over challenging terrain** — Joonho Lee,
Jemin Hwangbo, Lorenz Wellhausen, Vladlen Koltun, Marco Hutter; *Science
Robotics* 5(47):eabc5986, 2020. https://leggedrobotics.github.io/rl-blindloco/ ·
https://pubmed.ncbi.nlm.nih.gov/33087482/ · ar5iv:
https://ar5iv.labs.arxiv.org/html/2010.11251

What the teacher gets: "noiseless information that we receive directly from a
physics engine… mainly consists of information related to foot-ground
interactions such as **terrain profile, foot contact states and forces, friction
coefficients, and external disturbance forces** applied during training", with
terrain geometry encoded as "the elevation of 9 scan points around each foot."

What the student gets: proprioception only, through a **temporal convolutional
network over N = 100 timesteps (2 s at 50 Hz)** — three dilated causal
convolutional layers interleaved with strided dimensionality-reducing layers.

Three load-bearing design choices:

1. The hypothesis is stated explicitly, not assumed: "A key hypothesis here is
   that the latent features l̄ₜ can be **(partially) recovered** from a time
   series of proprioceptive observations, hₜ."
2. The loss is **action *plus* latent** reconstruction, not action alone:
   "The loss function is defined as ℒ ≔ (āₜ−aₜ)² + (l̄ₜ−lₜ)²".
3. The data is **on-policy**: "We employ the dataset aggregation strategy
   (DAgger). Specifically, training data is generated by rolling out
   trajectories by the student policy."

And the diagnostic worth copying: they train a *separate decoder* on the
student's history encoding — "the ability to reconstruct explicit environmental
information from the encoding of the proprioceptive history is a strong
indicator that the TCN policy learns to build an internal representation of the
environment." They also deliberately avoid explicit estimators: "We do not
employ explicit contact and slip estimation modules, which are known to be
brittle in challenging situations; rather, the TCN learns to implicitly reason
about contact and slippage events from proprioceptive history as needed."

**RMA: Rapid Motor Adaptation for Legged Robots** — Ashish Kumar, Zipeng Fu,
Deepak Pathak, Jitendra Malik; RSS 2021. https://arxiv.org/abs/2107.04034 ·
ar5iv: https://ar5iv.labs.arxiv.org/html/2107.04034

- **History length:** the adaptation module consumes k state–action pairs; "in
  our experiments, we use k=50 which corresponds to 0.5s."
- **Base policy conditioning:** "takes as input the current state xₜ∈ℝ³⁰,
  previous action aₜ₋₁∈ℝ¹² and the extrinsics vector zₜ∈ℝ⁸."
- **Phase 2 is plain supervised regression:** "φ can be trained via supervised
  learning to minimize: MSE(ẑₜ, zₜ) = ‖ẑₜ − zₜ‖²."
- **Identifiability, stated directly:** "We don't need perfect system
  identification for the approach to work. The vector of extrinsics zₜ is a
  lower-dimensional nonlinear projection of the environmental parameters. This
  takes care of some identifiability issues where some parameters could covary
  with identical effects on observables." And: "we don't need this vector of
  extrinsics to be correct in some 'ground truth' sense. What matters is that it
  leads to the 'right' action, and the end-to-end training optimizes for that."

The mechanism that makes the guarantee work is therefore twofold: the privileged
state is **compressed to a low-dimensional `z` containing only what the policy
needs**, and the **`ẑ`-vs-`z` regression error is a direct, cheap, measurable
probe** of whether the student's history suffices.

**Learning robust perceptive locomotion for quadrupedal robots in the wild** —
Takahiro Miki, Joonho Lee, Jemin Hwangbo, Lorenz Wellhausen, Vladlen Koltun,
Marco Hutter; *Science Robotics* 7(62):eabk2822, 2022.
https://www.science.org/doi/10.1126/scirobotics.abk2822

An **attention-based recurrent belief-state encoder** that fuses proprioceptive
and exteroceptive input and "learns to seamlessly combine the different
perception modalities" — trained with a reconstruction objective on the
privileged terrain information so the student is *explicitly supervised to
estimate the privileged quantity*, and gated so it learns **when to distrust**
an unreliable exteroceptive channel rather than trusting it blindly. Validated
over multiple seasons in natural and urban environments, including an hour-long
Alpine hike at human-recommended pace.

**Concurrent Training of a Control Policy and a State Estimator for Dynamic and
Robust Legged Locomotion** — Gwanghyeon Ji, Juhyeok Mun, Hyeongjun Kim, Jemin
Hwangbo; IEEE RA-L 2022. https://arxiv.org/abs/2202.05481

The **explicit-estimation** alternative to implicit history inference: a state
estimation network is trained concurrently with the policy and outputs base
linear velocity, foot height, and contact probability, which then feed the
policy. Traverses hills, slippery plates (μ = 0.22), bumpy roads; up to
3.75 m/s flat, 3.54 m/s on the slippery plate.

**LocoFormer: Generalist Locomotion via Long-context Adaptation** — Liu,
Pathak, Agarwal; CoRL 2025 (PMLR v305). https://generalist-locomotion.github.io/
· https://proceedings.mlr.press/v305/liu25a.html ·
https://openreview.net/forum?id=VqmAvBkFhw

Controls previously unseen legged and wheeled robots without precise knowledge
of their kinematics. Two choices make in-context adaptation work: (1) massive
RL training on **procedurally generated robots** (bipeds, quadrupeds, wheeled
variants) with aggressive domain randomisation; (2) a **Transformer-XL** context
extended "by orders of magnitude to span **episode boundaries**", combined with
an **adaptation time budget** in which the policy may take an arbitrary number
of trials before a scored final trial. Result: emergent cross-episode
adaptation — it learns from falls in early episodes to improve later — plus
robustness to weight changes and motor failures. Read as guidance: **if
identifying the hidden variable requires active probing across more than one
attempt, a short-history per-tick recurrent student structurally cannot do it;
both the context length and the training protocol have to admit multi-trial
identification.**

### 2.1 When a per-tick recurrent student fails — and the tells

The literature converges on four measurable tells, **none of which involve the
action head**:

1. **Latent-probe failure.** Regress the privileged variable from the student's
   encoding or history and measure the error — RMA's `MSE(ẑ, z)`; Lee et al.'s
   separate decoder trained on the TCN encoding ("a strong indicator that the
   TCN policy learns to build an internal representation"). High probe error
   means the target is unrealizable from that observation, and no amount of
   action-head capacity, chunking, or mixture components can fix it.
2. **Latching / repetition.** The student repeats its own previous action
   instead of adapting — proved as the characteristic pathology of off-policy
   history-conditioned BC (Swamy et al. 2022), and the copycat signature of Wen
   et al. 2020.
3. **Teacher–student action divergence at student-visited states.** KL between
   teacher and student action distributions stays high where the student
   actually goes (SITT's imitability measure); and per Kim et al., the
   **conflicting-label rate at a single student observation grows** with more
   DAgger rounds (monotonic realizability error δ).
4. **Runtime behavioural signature.** Temporal-action-consistency and
   task-progress monitors flag "confident and consistent actions that do not
   solve the task" — Sentinel's *task progression failure* category (Agia et
   al., CoRL 2024), which is precisely the freezing/parking signature rather
   than an erratic one.

A related practical note from the sweep (secondhand, from search summaries of
2025–2026 locomotion work): two-stage privileged distillation is *not* strictly
necessary — end-to-end POMDP RL with observation history, single-stage
asymmetric actor-critic, and joint teacher/student training from one rollout
buffer are all reported as viable alternatives; the two-stage route is chosen
for structured supervision (reconstruction + imitation losses) rather than
because direct training is impossible. See e.g. Distillation-PPO
(https://arxiv.org/abs/2503.08299) — **not fetched, description secondhand**.

---

## 3. Hold-still / idle segments in demonstration data

This is a documented, *named* failure mode in at least three independent
literatures: manipulation BC (idle actions), dexterous manipulation (policy
idling), and autonomous driving (the inertia problem).

**Diffusion Policy: Visuomotor Policy Learning via Action Diffusion** — Cheng
Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel,
Russ Tedrake, Shuran Song; RSS 2023 (extended in IJRR 2025).
https://arxiv.org/abs/2303.04137 ·
https://journals.sagepub.com/doi/10.1177/02783649241273668

§4.3, "Benefits of Action-Sequence Prediction", is the canonical statement:

> "Idle actions occur when a demonstration is paused and results in sequences
> of identical positional actions or near-zero velocity actions."
> "It is common during teleoperation and is sometimes required for tasks like
> liquid pouring."
> "However, single-step policies can easily overfit to this pausing behavior."

and BC-RNN and IBC "often get stuck in real-world experiments when the idle
actions are **not explicitly removed from training**." Empirically, §6.1
(real-world Push-T): "LSTM-GMM got stuck near the T block in 8 out of 20
evaluations." So the paper documents both facts: **explicit idle filtering is
standard practice for single-step policies**, and action-sequence prediction
with receding-horizon execution is the alternative that removes the need for it
(learning temporal consistency across a sequence rather than treating each
timestep independently).

**Exploiting Policy Idling for Dexterous Manipulation (PIP)** — Annie S. Chen,
Philemon Brakel, Antonia Bronars, Annie Xie, Sandy Huang, Oliver Groth, Maria
Bauza, Markus Wulfmeier, Nicolas Heess, Dushyant Rao; 2025 (arXiv:2508.15669).
https://arxiv.org/abs/2508.15669

The paper that directly analyses "the policy freezes at decision points."
Verbatim from the abstract:

> "One failure pattern that can be observed across many settings is that
> policies idle, i.e. they cease to move beyond a small region of states when
> they reach certain states. **This policy idling is often a reflection of the
> training data.** For instance, it can occur when the data contains small
> actions in areas where the robot needs to perform high-precision motions,
> e.g., when preparing to grasp an object or object insertion. **Prior works
> have tried to mitigate this phenomenon e.g. by filtering the training data or
> modifying the control frequency. However, these approaches can negatively
> impact policy performance in other ways.** As an alternative, we investigate
> how to leverage the detectability of idling behavior to inform exploration and
> policy improvement. Our approach, Pause-Induced Perturbations (PIP), applies
> perturbations at detected idling states, thus helping it to escape problematic
> basins of attraction… Furthermore, since the robot tends to idle at critical
> points in a movement, we also find that learning from the resulting episodes
> leads to better iterative policy improvement compared to prior approaches.
> Our perturbation strategy also leads to a 15-35% improvement in absolute
> success rate on a real-world insertion task that requires complex
> multi-finger manipulation."

Three transferable points: idling is a **data property**, not an architecture
defect; the two obvious remedies (filter, change control frequency) have
documented side-effects; and **idling states are *critical* states**, so
detecting them and collecting corrective experience *there* is more efficient
than uniform data collection. Secondhand (search summary, not abstract text):
idling appears in roughly **85% (reported as 84.9%) of failures** across
simulated and real dexterous manipulation — verify before quoting.

**Exploring the Limitations of Behavior Cloning for Autonomous Driving** —
Felipe Codevilla, Eder Santana, Antonio M. López, Adrien Gaidon; ICCV 2019,
pp. 9329–9338. https://arxiv.org/abs/1904.08980 ·
https://openaccess.thecvf.com/content_ICCV_2019/html/Codevilla_Exploring_the_Limitations_of_Behavior_Cloning_for_Autonomous_Driving_ICCV_2019_paper.html
(quotes below via ar5iv: https://ar5iv.labs.arxiv.org/html/1904.08980)

Names the **inertia problem**:

> "When the ego vehicle is stopped (e.g., at a red traffic light), the
> probability it stays static is indeed overwhelming in the training data."
> "This creates a spurious correlation between low speed and no acceleration,
> inducing excessive stopping and difficult restarting in the imitative policy."

Two findings that matter beyond driving:

- **Scaling demonstrations made it worse.** Fig. 4: "The percentage of episodes
  that failed due to the inertia problem … increases with the amount of data
  used for training" — episodes immobilised 8+ s before timeout rose across all
  traffic conditions as the dataset grew from 2 h to 100 h.
- **The remedy is an auxiliary head, and it is only partial.** CILRS: "We
  jointly train a sensorimotor controller with a network that predicts the ego
  vehicle's speed … this joint optimization enforces the perception module to
  have speed related features into the learned representation." With the
  explicit caveat: "It is, however, not a final solution to this problem, as we
  still observe instances of the inertia problem after using this approach."

They also report large seed variance ("The success rate can change by up to 42%
for tasks with dynamic objects") and diminishing-or-negative returns beyond ~10
hours of demonstrations on complex tasks.

**Bidirectional Decoding (BID): Improving Action Chunking via Guided Test-Time
Sampling / Closed-Loop Resampling** — Yuejiang Liu, Jubayer Ibn Hamid, Annie
Xie, Yoonho Lee, Maximilian Du, Chelsea Finn (Stanford); 2024, ICLR 2025.
https://arxiv.org/abs/2408.17355 · https://bid-robot.github.io/ ·
https://openreview.net/forum?id=qZmn2hkuzw

The quantitative treatment of chunk length **specifically on idle actions**.
Their 1-D diagnostic asks under what action horizon a learner better imitates
the distribution of *idle* actions taken by the expert across rollouts:

- Deterministic environment (δ = 0.0): "larger action horizons capture the
  expert distribution better"; with an action horizon of 10 the learner
  "achieves zero total variation distance" with the expert distribution.
- Highly stochastic (δ = 0.4): "an action horizon of 1 outperforms all other
  learners."
- Moderate noise (δ = 0.2): "there is no monotonic pattern and the optimal
  policy turns out to be the one with action horizon 5."

Formalised as **consistency–reactivity inequalities** (Prop. 1): longer horizons
gain access to executed past actions (better modelling of temporal dependencies)
but lose access to recent observations (worse adaptation). Framing note: the
authors present this as a fundamental trade-off rather than bias–variance.
Their remedy is at test time: sample multiple candidate chunks and select by
**backward coherence** (agreement with previous decisions) plus **forward
contrast** (high likelihood under future plans) — recovering chunk consistency
*and* per-step reactivity simultaneously. Boosts two state-of-the-art
generative policies across seven simulation benchmarks and two real tasks. The
paper opens by noting the field's inconsistency: "some studies find [action
chunking] crucial for achieving strong results, while others observe decreased
performance."

**Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
(ACT / ALOHA)** — Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn; RSS
2023. https://arxiv.org/abs/2304.13705 ·
https://www.roboticsproceedings.org/rss19/p016.pdf

Verified abstract wording: "errors in the policy can compound over time, and
human demonstrations can be **non-stationary**. To address these challenges, we
develop a simple yet novel algorithm, Action Chunking with Transformers (ACT),
which learns a generative model over action sequences." Chunk size k = 100, with
optional **temporal ensembling** (overlapping chunks aggregated by an
exponential weighting scheme). The community-standard elaboration — that a human
pause makes the trajectory non-Markovian because the same observation must map
to both "hold" and "move", which a single-step policy cannot represent — is
**not verbatim from the paper** in what I could verify; treat it as the standard
reading of the "non-stationary" motivation.

**Keyframe-Focused Visual Imitation Learning** — Wen et al., ICML 2021 (full
entry in §1.1). The explicit **reweighting** remedy for this pathology: upweight
frames at expert action changepoints, thereby downweighting the static /
repeated-action mass that dominates a demonstration by frame count.

**Waypoint-Based Imitation Learning for Robotic Manipulation (AWE)** — Lucy
Xiaoyang Shi, Archit Sharma, Tony Z. Zhao, Chelsea Finn; CoRL 2023 (PMLR v229).
https://arxiv.org/abs/2307.14326 · https://lucys0.github.io/awe/ ·
code: https://github.com/lucys0/awe

**Automatic Waypoint Extraction**: a preprocessing module that decomposes a
demonstration into a minimal set of waypoints which, linearly interpolated,
approximate the trajectory within a specified error threshold — structurally
deleting near-linear and idle segments. Key insight: "if a trajectory segment
can be approximated by linear motion, the endpoints can be used as waypoints."
Combines with any BC algorithm; **reduces the decision horizon by up to 10×**,
raising success by **up to 25% in simulation and 4–28% on real bimanual tasks**.

**What's the Move? Hybrid Imitation Learning via Salient Points (SPHINX)** —
Priya Sundaresan et al. (Stanford); ICLR 2025. https://arxiv.org/abs/2412.05426
· https://sphinx-manip.github.io/ ·
https://proceedings.iclr.cc/paper_files/paper/2025/hash/8063ef83cf43c341bc124b6175f2729d-Abstract-Conference.html

Splits the **action mode itself**: multimodal observations (point clouds +
wrist images) with a hybrid action space of low-frequency **sparse waypoints**
anchored to learned *salient points* for long-range free-space motion, switching
to high-frequency **dense end-effector movements** (from close-up wrist images)
for precise phases. **86.7% across 4 real and 2 simulated tasks, +41.1% over
the best IL baseline on average**, with 1.7× speedup and generalisation to novel
viewpoints, distractors, spatial arrangements, and execution speeds. The
relevance here: rather than asking one head to represent both "traverse" and
"engage" modes, the mode is made explicit and the switch is learned.

**What Matters in Learning from Offline Human Demonstrations for Robot
Manipulation (robomimic)** — Ajay Mandlekar, Danfei Xu, Josiah Wong, Soroush
Nasiriany, Chen Wang, Rohun Kulkarni, Li Fei-Fei, Silvio Savarese, Yuke Zhu,
Roberto Martín-Martín; CoRL 2021 (PMLR v164:1678–1690).
https://arxiv.org/abs/2108.03298 · https://arise-initiative.github.io/robomimic-web/

Framing: "Human demonstrations can differ substantially from machine-generated
demonstrations because **humans may not act purely based on a single current
observation**"; and "significant variance in both data quality and solution
strategy when collecting data from multiple humans." Six lessons (L1–L6), of
which four bear on this sweep:

- **L1** History-dependent architectures (BC-RNN, HBC, IRIS) significantly
  outperform single-frame methods on *human* datasets, with gaps up to ~55% on
  longer-horizon tasks.
- **L2** Offline RL (BCQ, CQL) struggles on human data despite excelling on
  machine-generated data.
- **L3** Offline model selection is hard: **validation loss is a poor guide**
  (~10–100% performance drops from choosing by it).
- **L4** "Observation design matters greatly" — low-dim agents are sensitive to
  proprioceptive features; wrist cameras and image randomisation are critical
  for visuomotor policies.
- **L5** larger human datasets substantially help multi-stage tasks; **L6**
  design decisions validated in sim transferred to real without retuning.

Note for the record: the terms "pause", "idle", and "stationary" do **not**
appear in the robomimic text I could search; its framing is non-Markovianity
and multimodality, not idle filtering.

**Unpacking Failure Modes of Generative Policies: Runtime Monitoring of
Consistency and Progress (Sentinel)** — Christopher Agia, Rohan Sinha, Jingyun
Yang, Zi-ang Cao, Rika Antonova, Marco Pavone, Jeannette Bohg; CoRL 2024.
https://arxiv.org/abs/2410.04640

Taxonomy that makes freezing a first-class category. Verbatim: "we propose
Sentinel, a runtime monitoring framework that splits the detection of failures
into two complementary categories: 1) **Erratic failures**, which we detect
using statistical measures of temporal action consistency, and 2) **task
progression failures**, where we use Vision Language Models (VLMs) to detect
when the policy **confidently and consistently takes actions that do not solve
the task**." Combining the two detects **18% more failures than either alone**.
Useful as the *measurement instrument* for a freezing signature, and as the
trigger for a fallback.

**Mode disambiguation by conditioning rather than by a richer action head.**
**Learning Latent Plans from Play (Play-LMP)** — Corey Lynch, Mohi Khansari,
Ted Xiao, Vikash Kumar, Jonathan Tompson, Sergey Levine, Pierre Sermanet; CoRL
2019. https://learning-from-play.github.io/ · arXiv:1903.01973. When the same
state maps to many behaviours, conditioning the policy on **(current state,
goal state, sampled latent plan)** removes the ambiguity: a *plan recognition*
encoder sees the whole window and recognises the executed behaviour, a *plan
proposal* encoder sees only initial and final state and outputs a distribution
over behaviours connecting them, and their KL is minimised. **85.5% average
across 18 user-specified manipulation tasks vs 70.3% for per-task models trained
on expert demonstrations.** robomimic's HBC (subgoal-conditioned hierarchical
BC) is the same move inside the manipulation benchmark; see also *Learning to
Generalize Across Long-Horizon Tasks from Human Demonstrations* (IRIS/GTI
lineage, https://arxiv.org/pdf/2003.06085 — **not fetched, secondhand**).

---

## 4. When to stop: hybrid scripted + learned executors

### 4.1 Precedent for splitting skills between learned and scripted

**Perceiver-Actor (PerAct)** — Mohit Shridhar, Lucas Manuelli, Dieter Fox; CoRL
2022. https://arxiv.org/abs/2209.05451 · https://peract.github.io/ ·
code: https://github.com/peract/peract. An end-to-end BC agent for
language-conditioned manipulation that "encodes a sequence of RGB-D voxel
patches and predicts discretized translations, rotations, and gripper actions
that are **executed with a motion-planner** in an observe-act loop."

**RVT: Robotic View Transformer for 3D Object Manipulation** — Ankit Goyal, Jie
Xu, Yijie Guo, Valts Blukis, Yu-Wei Chao, Dieter Fox; CoRL 2023 (Oral).
https://robotic-view-transformer.github.io/ · arXiv:2306.14896 ·
code: https://github.com/NVlabs/RVT. Same hybrid split, multi-view transformer
with virtual re-rendering; a single model handles **18 RLBench tasks / 249
variations at 26% higher relative success than PerAct and 36× faster training**.

This keyframe-plus-classical-execution division is the most widely deployed
hybrid pattern in manipulation: **learning owns where-to-act; a scripted or
classical planner owns how-to-move.**

**SPHINX** (ICLR 2025; full entry in §3) — hybrid *action space* with a
**learned mode switch**: sparse waypoints (scripted interpolation) in free
space, dense learned control for precision phases.

**ReinforceGen: Hybrid Skill Policies with Automated Data Generation and
Reinforcement Learning** — 2025 (arXiv:2512.16861).
https://arxiv.org/abs/2512.16861. A "**Hybrid Skill Policy**" bilevel
decomposition: *stage* decomposition into sequential sub-goals, and *skill*
decomposition into precision-intensive segments. Each stage is a **connect
segment** handled by motion planning (hand-coded, with target-pose prediction
updated during execution and replanning when necessary) followed by a **skill
segment** handled by a learned policy (IL from a dataset generated off 10 human
demonstrations, then online adaptation / RL fine-tuning). Reported **80%
success on all benchmarked Robosuite tasks with visuomotor control at the
widest reset range**. The stated split criterion is *precision-intensiveness /
direct responsibility for goal completion*. (Fetched only via search summary
plus abstract-level description — **treat details as lightly verified**.)

**MAPLE: Augmenting Reinforcement Learning with Behavior Primitives for Diverse
Manipulation Tasks** — Soroush Nasiriany, Huihan Liu, Yuke Zhu; ICRA 2022.
https://arxiv.org/abs/2110.03655 · code: https://github.com/UT-Austin-RPL/maple.
A learned hierarchical policy **selects among a pre-defined library of robust
scripted primitives** (grasping, pushing, …) and instantiates their input
parameters, with an atomic-action primitive for the residual. The
inverse-direction precedent: keep the reliable scripted skill and learn the
selection and parameterisation over it.

**OK-Robot: What Really Matters in Integrating Open-Knowledge Models for
Robotics** — Peiqi Liu, Yaswanth Orru, et al. (NYU); RSS 2024.
https://arxiv.org/abs/2401.12202 · https://ok-robot.github.io/ ·
code: https://github.com/ok-robot/ok-robot. Deliberately modular and largely
training-free: VLM-backed semantic memory + navigation primitives + grasping
primitives. **58.5% success on open-ended pick-and-drop in real homes, 82% in
uncluttered environments**, with explicit **per-module failure attribution**:
"failing to retrieve the right object to navigate to from the semantic memory
(9.3%), getting a difficult pose from the manipulation module (8.0%), and
hardware difficulties (7.5%)". Also the multiplicative-error argument: each
module at ~80% compounds to ~60% end-to-end. The standard citation for
*attribute the failure to a module before replacing the module*.

**Precise and Dexterous Robotic Manipulation via Human-in-the-Loop
Reinforcement Learning (HIL-SERL)** — Jianlan Luo, Charles Xu, Jeffrey Wu,
Sergey Levine; *Science Robotics* 2025.
https://www.science.org/doi/10.1126/scirobotics.ads5033 ·
https://hil-serl.github.io/static/hil-serl-paper.pdf · arXiv:2410.21845. The
negative control on "more imitation": **HG-DAgger averaged 49.7%** while the
RL-with-human-interventions loop reached near-perfect success **within 1–2.5 h
of real-world training**, roughly 2× success rate and 1.8× faster cycle time.
The paper's position is that imitating human demonstrations is *insufficient*
for these contact-rich tasks — the fix was a different learning signal (reward +
on-policy interaction), not more demonstrations or a bigger head. Related:
**SERL: A Software Suite for Sample-Efficient Robotic Reinforcement Learning**
(Luo et al., 2024, https://arxiv.org/abs/2401.16013 — **not fetched**).

**Sirius: Robot Learning on the Job — Human-in-the-Loop Autonomy and Learning
During Deployment** — Huihan Liu, Soroush Nasiriany, Lance Zhang, Zhiyao Bao,
Yuke Zhu; RSS 2023 (extended in IJRR). https://arxiv.org/abs/2211.08416.
"A principled framework for humans and robots to collaborate through a division
of work": the partially autonomous policy handles the majority of
decision-making where it works reliably; humans monitor and intervene in
challenging situations. Learning algorithm: **re-weight training samples by
approximated human trust** and optimise with weighted behavioural cloning.
Reports +8% in simulation and +27% on real hardware over prior methods, 2×
faster convergence, 85% memory reduction. Relevant as the *division-of-labour*
precedent with an explicit reliability-based allocation.

### 4.2 Principled switching / deferral criteria

**Bayesian Controller Fusion (BCF)** — Krishan Rana, Vibhavari Dasagi, Jesse
Haviland, Ben Talbot, Michael Milford, Niko Sünderhauf; IJRR 2023
(arXiv:2107.09822). https://arxiv.org/abs/2107.09822 ·
https://krishanrana.github.io/bcf. Fuses **uncertainty-aware distributional
outputs** of a hand-crafted control prior and a learned policy (policy ensemble
for the RL agent's uncertainty); the combined action is the Bayesian posterior
of prior and policy. Key property: "the control prior naturally **dominates the
action distribution in states unknown to the policy**" — a calibrated,
continuous version of "scripted for the states the policy has not earned",
giving safe exploration *and* safe deployment.

**ThriftyDAgger: Budget-Aware Novelty and Risk Gating for Interactive Imitation
Learning** — Ryan Hoque, Ashwin Balakrishna, Ellen Novoseller, Albert Wilcox,
Daniel S. Brown, Ken Goldberg; CoRL 2021 (PMLR v164).
https://arxiv.org/abs/2109.08273 · https://sites.google.com/view/thrifty-dagger.
A **learned switching policy** solicits intervention only at states that are
sufficiently (1) **novel** — the robot policy has no reference behaviour to
imitate — or (2) **risky** — low confidence in task completion.
**LazyDAgger** (same group) adds asymmetric switching thresholds forming a
**hysteresis band**, achieving coverage similar to SafeDAgger with far fewer
context switches. Both are directly reusable as *per-step allocation* criteria
between a learned and a scripted executor.

**Robots That Ask For Help: Uncertainty Alignment for Large Language Model
Planners (KnowNo)** — Allen Z. Ren, Anushri Dixit, Alexandra Bodrova, Sumeet
Singh, Stephen Tu, Noah Brown, Peng Xu, Leila Takayama, Fei Xia, Jake Varley,
Zhenjia Xu, Dorsa Sadigh, Andy Zeng, Anirudha Majumdar; CoRL 2023 (PMLR v229).
https://proceedings.mlr.press/v229/ren23a.html · https://robot-help.github.io/.
Builds on **conformal prediction** to give "statistical guarantees on task
completion while minimizing human help." The deferral rule is crisp: "if the
prediction set at a scenario is not a singleton (i.e., includes more than one
option), KnowNo deems the robot uncertain about the correct action and triggers
human help." The cleanest formal template for *hand this step to the fallback
when the learned component is not confidently unimodal* — note how directly this
maps onto a mixture head whose max-weight component is ambiguous.

**Sentinel** (Agia et al., CoRL 2024; full entry in §3) — the runtime monitor
whose output can trigger a fallback, splitting erratic from task-progression
failures.

**Deployment-Time Reliability of Learned Robot Policies** — Christopher Agia;
Stanford PhD dissertation, 2026 (arXiv:2603.11400).
https://arxiv.org/abs/2603.11400. Assembles three mechanisms: runtime
monitoring via temporal action consistency + VLM progress ("over 97% detection
of unknown failures"); **data-centric interpretability** using influence
functions to trace deployment successes/failures back to influential training
demonstrations (a dataset-curation instrument); and **policy coordination** —
estimating and maximising the success probability of behaviour sequences for
long-horizon tasks via feasibility-aware planning. Honest negative for this
question: the dissertation **does not** give criteria for choosing learned vs
scripted, nor a stopping rule; it assumes the learned policy ships and hardens
around it.

**No paper in this sweep states a principled stopping rule for skill
distillation.** The nearest substitutes:

1. **Data Scaling Laws in Imitation Learning for Robotic Manipulation** — Fanqi
   Lin, Yingdong Hu, Pingyue Sheng, Chuan Wen, Jiacheng You, Yang Gao; 2024
   (arXiv:2410.18647). https://arxiv.org/abs/2410.18647 ·
   https://data-scaling-laws.github.io/. From 40,000+ demonstrations and
   15,000+ real-world rollouts: generalisation follows a roughly **power-law**
   relation with the number of **environments and objects**, but "**once the
   number of demonstrations per environment or object reaches a certain
   threshold, additional demonstrations have minimal effect**" — diversity
   dominates raw count. Operational reading: past that threshold, more
   same-distribution data is not the lever.
2. **Codevilla et al. ICCV 2019** — for a dominant-idle / spurious-correlation
   failure, **more data monotonically increased the failure rate**; only a
   representational change (auxiliary speed prediction) moved it, and only
   partially. A documented case where scaling demonstrations is
   counterproductive.
3. **Kim et al. 2025** — under state aliasing the realizability error grows
   monotonically with each DAgger round. This is a *formal* stop signal:
   measure whether the same student observation carries conflicting teacher
   labels; if it does, further interactive data collection provably cannot
   converge, and the remedy must be the observation space or the teacher.
4. **Chen et al. 2025 (PIP)** — prior remedies for idling (filtering data,
   changing control frequency) "can negatively impact policy performance in
   other ways", and detectable idling states are *critical* states, so the
   productive move is targeted intervention at those states rather than
   continued uniform scaling.

---

## 5. Synthesis

The description in the brief matches, almost point for point, the literature's
canonical picture of an **unrealizable-teacher / aliased-observation imitation
gap**, not an action-head or data-quantity problem — and the literature most
strongly points at remedy class **(i) enrich the student's observation until the
teacher's policy is realizable**, with **(ii) constrain the teacher to what the
student can see** as the structural fallback and **(iii) IL+RL / interactive
correction** as viable only *after* realizability is restored. The evidence:

(a) Weihs et al. prove that where the teacher's action depends on state the
student cannot see, the imitation-optimal student is the **marginal** of the
teacher's policy — exactly the mean-blended wandering observed with the MSE
head, and exactly what an MDN converts into mode-commitment rather than
resolves, since a mixture over a genuinely ambiguous observation still has to
*pick*, and will pick the mode with the largest support. Chen et al. 2025 and
Chi et al. 2023 independently document that this dominant mode is the
**hold/idle** mode whenever the data contains small-action segments in
high-precision engagement regions (Chi: "single-step policies can easily overfit
to this pausing behavior… BC-RNN and IBC often get stuck when the idle actions
are not explicitly removed"; Chen et al.: idling "is often a reflection of the
training data… data contains small actions in areas where the robot needs to
perform high-precision motions, e.g., when preparing to grasp").

(b) A detector channel that is near-blind on the manipulated object mid-episode
(~27 cm error, confidence 0.16) is precisely the **state-aliasing** condition of
Kim et al. 2025 — multiple distinct teacher states collapsing onto one student
observation — under which they prove DAgger's realizability error grows
monotonically and report **0% success**. That explains why two DAgger rounds,
including corrective demonstrations collected from the policy's own failure
states, did not move the number; and why an eleven-round ladder plateaued:
capacity, chunking, and mixture heads all sit *downstream* of the ambiguity.

(c) The affirmative side of the same axis — Swamy et al. 2022 — says
interactive IL *does* recover hidden context, but only when the problem is
**asymptotically realizable**, i.e. the context is inferable from history.
Recurrence in the GRU buys nothing if the detector channel never carries the
manipulated object's mid-push position at all.

(d) The RMA / Lee lineage supplies both the mechanism and the test: privileged
distillation works when the student is *explicitly supervised to reconstruct the
privileged quantity* (RMA's `MSE(ẑ, z)`; Lee et al.'s `(l̄−l)²` plus a decoder
probe described as "a strong indicator that the TCN policy learns to build an
internal representation"), and the diagnostic is a probe from the student's
observation history to the privileged variable. If that probe fails, the ceiling
is realizability, not the action head.

(e) On the idle mode specifically, every documented remedy is **upstream of the
head**: filter or downweight stationary frames (Chi et al.), upweight
action-changepoint keyframes (Wen et al., ICML 2021), waypoint-decompose away
near-linear/idle segments (AWE: −10× horizon, +25% sim / +4–28% real), add an
auxiliary head that forces the ambiguous variable into the representation
(Codevilla's speed prediction — with the explicit caveat that it is *not* a
final fix), condition on a subgoal or latent plan so the mode is determined
rather than inferred (Play-LMP, HBC), split the action space by mode (SPHINX),
or perturb at detected idle states and learn from those critical-state episodes
(PIP: +15–35% real). Chunk length is a genuine but secondary lever with a
characterised trade-off (BID: long horizons match idle distributions in
deterministic settings, horizon 1 wins under stochasticity, non-monotone in
between).

(f) Retaining the scripted executor for the skills where distillation is
blocked is well-precedented rather than an admission of defeat — PerAct/RVT ship
learned where-to-act with a classical planner doing how-to-move, ReinforceGen
learns precision segments and plans the connects, MAPLE learns selection over
scripted primitives, SPHINX learns the mode switch, and OK-Robot's
multiplicative-error accounting argues for keeping the reliable module — with
calibrated switching available off the shelf (BCF's prior-dominates-in-unknown-
states, ThriftyDAgger's novelty/risk gating with LazyDAgger's hysteresis,
KnowNo's conformal "defer unless the prediction set is a singleton", Sentinel's
progress/consistency monitor).

The one thing the literature does **not** provide is a principled stopping rule
for skill distillation. The nearest substitutes are Lin et al.'s
per-environment demo-count saturation threshold, Codevilla's demonstration that
scaling data made a dominant-idle failure *worse*, and Kim et al.'s
monotonic-realizability-error result — which together read as: once the same
student observation demonstrably carries conflicting teacher labels, further
data and further heads are the wrong axis.

---

## 6. Peripheral leads (surfaced but NOT fetched — secondhand, verify before use)

These appeared in search results and may be worth a read, but were not opened;
descriptions are from search snippets only.

- **Is Behavior Cloning All You Need? Understanding Horizon in Imitation
  Learning** — NeurIPS 2024. https://arxiv.org/abs/2407.15007. Claims the gap
  between offline and online IL is not fundamental; linear horizon dependence
  achievable in offline IL under dense rewards.
- **The Pitfalls of Imitation Learning when Actions are Continuous** — Block et
  al., 2025. https://arxiv.org/html/2503.09722v4. Theory on why continuous-
  action BC is unstable and what smoothing/structure is needed.
- **Adaptive Information Gathering via Imitation Learning** — Choudhury et al.,
  RSS 2017. https://www.roboticsproceedings.org/rss13/p41.pdf. Precursor on
  imitation for information-gathering policies.
- **Shortcut Learning in Generalist Robot Policies: The Role of Dataset
  Diversity and Fragmentation** — 2025. https://arxiv.org/pdf/2508.06426.
- **Distillation-PPO: A Two-Stage RL Framework for Humanoid Perceptive
  Locomotion** — 2025. https://arxiv.org/abs/2503.08299. Source for the
  two-stage-vs-end-to-end framing noted in §2.1.
- **Self-Guided Action Diffusion** — 2025. https://arxiv.org/html/2508.12189.
  Follow-up in the BID line on test-time guidance.
- **Leave No Observation Behind: Real-time Correction for VLA Action Chunks** —
  2025. https://arxiv.org/pdf/2509.23224. Chunk-staleness correction.
- **Adaptive Action Chunking for Robotic Imitation Learning** — MDPI
  Biomimetics 2026. https://www.mdpi.com/2313-7673/11/5/316. Source of the
  secondhand claim that chunk lengths {6,8,10,12,14} were ablated with H=10
  most robust, and that the effective horizon should be adapted per context.
- **Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime
  Monitoring** — 2026. https://arxiv.org/pdf/2605.30834.
- **Failing Forward: Adaptive Failure-Informed Learning for VLA Models** —
  2026. https://arxiv.org/abs/2605.08434. Uses failure distributions as
  contrastive counterexamples.
- **CUPID: Curating Data your Robot Loves with Influence Functions** — 2025.
  https://arxiv.org/pdf/2506.19121. Influence-function data curation, related to
  the Agia dissertation's second mechanism.
- **Teacher privileged distillation: How to deal with imperfect teachers?** —
  Knowledge-Based Systems 2025.
  https://www.sciencedirect.com/science/article/pii/S0950705125003855.
- **Toward Understanding Privileged Features Distillation in
  Learning-to-Rank** — NeurIPS 2022.
  https://proceedings.neurips.cc/paper_files/paper/2022/file/aa31dc84098add7dd2ffdd20646f2043-Paper-Conference.pdf.
  Non-robotics but the cleanest theory venue for privileged-feature distillation.
