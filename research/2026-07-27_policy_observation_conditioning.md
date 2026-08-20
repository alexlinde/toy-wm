# Policy observation conditioning, frozen features, execution mechanics, and action heads

**Date:** 2026-07-27
**Scope:** Online literature sweep: observation stacks of deployed imitation
policies, frozen-encoder features for control, deployment-time execution
mechanics, and action-head choices under ambiguous conditioning —
commissioned to evaluate observation enrichment as the lever for the F4-c
retrieve-executor ceiling in the toy-jepa project.
**Method:** WebSearch + WebFetch against primary sources (arXiv full texts via
`arxiv.org/html` or `ar5iv`, official project pages, official code repos).
Two background subagents covered Q2 (frozen encoders) and Q3 (execution
mechanics); the orchestrating agent covered Q1 and Q4 directly and verified
the two citations nominated as load-bearing. Provenance of every number is
marked — see the "Verification ledger" at the end.

---

## Orchestrator summary (bottom line)

Across every deployed contact-rich imitation stack — Diffusion Policy, ACT /
ALOHA, ALOHA Unleashed, TRI's LBM, OpenVLA, Octo, π₀ / π₀.₅ — there is **not
one instance of a detector, keypoint reader, or pose estimator sitting
between pixels and policy**. The uniform pattern is 2–6 cameras (wrist views
heavily over-represented) feeding visual features that are trained or
finetuned *against the control objective*; where a bottleneck exists at all
it is *learned* (Diffusion Policy's 32-point spatial softmax, LBM's
per-camera CLIP CLS token), never a fixed set of hand-picked class channels.
The keypoint-input line that does work in 2024–25 (P3-PO, Point Policy) wins
on out-of-distribution generalization for quasi-static picks using many
geometry-covering points tracked *continuously* by a temporal tracker, and
both papers name upstream-perception failure under occlusion and lost scene
context as their limits. On the head side the literature draws a clean line:
a multimodal head buys a great deal when observability is poor (Octo:
diffusion 83% / MSE 35% / discrete 18%) and essentially nothing once
conditioning is rich (OpenVLA-OFT: L1 95.3% ≈ diffusion 95.4%); and the one
paper that measured freezing directly found a diffusion head cuts idling
from ~85% to 22% of failures but never removes it, with idling states showing
*lower* action variance — mode commitment, not hesitation. Three independent
lines (policy idling, copycat/latching, the imitation gap) converge on the
same statement: when the observation under-determines the mode, the head is
estimating a genuinely-spread conditional, and the levers that move it are
conditioning, data weighting, or on-policy correction — not the output
distribution family. The tightest single measurement of the conditioning
variable, with a *frozen* encoder and only a small head trained, is Patch
Policy: collapsing dense patch tokens to a global-pooled / CLS summary costs
40% relative performance (one-week-old preprint; peer-reviewed corroboration
in DINO-WM, Push-T 0.90 patch vs 0.44 CLS on frozen DINOv2).

---

## Q1. What deployed imitation stacks feed the policy

### 1.1 Observation-stack table

All rows verified by the orchestrator from primary full texts unless the row
says otherwise.

| System | Cameras | Visual features → policy | Proprio | Obs history | Detector / keypoint intermediate? |
|---|---|---|---|---|---|
| **Diffusion Policy** (Chi, Xu, Feng, Cousineau, Du, Burchfiel, Tedrake, Song; RSS 2023 / IJRR 2024) | 2 per real task, 320×240 @ 10 fps, **separate encoder per view** | ResNet-18 **trained from scratch**; BatchNorm→GroupNorm; global-avg-pool **replaced by spatial softmax** (32 learned 2-D feature points) | yes (per task) | T_o = **2** | none |
| **ACT / ALOHA** (Zhao, Kumar, Levine, Finn; RSS 2023) | **4** — 2 wrist + front + top, 480×640, Logitech C922x | ResNet-18 → 15×20×512 per cam; flattened over 4 cams → **1200×512 dense token sequence** + 2-D sinusoidal position embedding | 14-D joint positions | **1 frame** (no history) | none |
| **ALOHA Unleashed** (Zhao et al.; CoRL 2024) | **4** @ 480×640 | ResNet-50 per cam, ImageNet-init; stage-4 output 15×20×512 → **1200 dense 512-d tokens**; transformer-decoder diffusion head cross-attends to encoder latents | 12 joints + 2 gripper | 1 frame | none |
| **TRI LBM** (Toyota Research Institute; *Science Robotics* 2025) | **6** — 2 FRAMOS D415e scene + **4 FLIR wrist** (2 per wrist); 256×342 → random-crop 224×224 + colour jitter | **CLIP ViT-B/16 CLS token only**, extractor **shared across all cameras and finetuned through**; CLIP text encoder **frozen**; concat vision + language + proprio + diffusion timestep → **6,732-d DiT conditioning** | EE poses w.r.t. base, EE-relative poses, continuous gripper width | **n_obs = 2** | none stated |
| **OpenVLA** (Kim, Pertsch, Karamcheti et al.; CoRL 2024) | **1** @ 224×224 (224 vs 384 made no difference) | DINOv2 + SigLIP patch features passed separately then **concatenated channel-wise**; 2-layer MLP projector → Llama-2-7B token stream | **none** | **none** | none |
| **π₀** (Physical Intelligence; 2024) | 2–3 per platform (base + 1–2 wrist); e.g. bimanual ARX/AgileX = 2 wrist + 1 base | PaliGemma-3B, standard late-fusion VLM recipe (image patch tokens into the shared embedding space) | yes — state q_t linearly projected to the transformer dim | single timestep | none |
| **π₀.₅** (Physical Intelligence; 2025) | **4** — forward, backward, 2 wrist; low-level inference uses **wrist + forward**, high-level uses all four | VLM image-patch tokens | yes — joint angles, gripper pose, torso lift, base velocity; **discretized and input as text tokens** | not stated | none perceptual; but a **predicted language subtask** intermediate |
| **RT-1** (Brohan et al.; 2022) | 1 @ 300×300 × **6-frame history** | FiLM-conditioned EfficientNet-B3 → 9×9×512 → 81 tokens → **TokenLearner → 8 tokens/frame, 48 total** | none | **6 frames** | none |
| **Octo** (Octo Model Team; RSS 2024) | 3rd-person 256², wrist 128² (**wrist present in only 27% of the data**) | shallow conv stem → 16×16 flattened patches → **256 tokens (3rd person) + 64 (wrist)** | yes | **2 frames** — "significantly diminishing gains beyond the first additional frame" | none |
| **Gemini Robotics 1.5** (Google DeepMind; 2025) | multi-embodiment (ALOHA, bi-arm Franka, Apollo humanoid) | hierarchical ER↔VLA split; **full observation spec not verified — the PDF exceeded fetch limits and the HTML was not reachable** | — | — | none *perceptual*; embodied-reasoning intermediates at the plan level |

**RT-1 caveat:** one extraction described the EfficientNet as "frozen
pretrained". The RT-1 paper describes an ImageNet-pretrained EfficientNet-B3
with inserted FiLM layers (identity-initialised to preserve pretrained
features); whether it is held frozen is *not* something I could verify
cleanly, so no frozen/trained claim is made for RT-1 here. The token counts
and 6-frame history are verified.

### 1.2 What the table says

**Zero deployed stack uses a detector / keypoint / pose-estimator
intermediate as policy input.** Every one feeds learned visual features
trained or finetuned jointly with the action objective, and compensates for
representational sparsity with *viewpoint redundancy* (2–6 cameras, wrist
views heavily represented) rather than with symbols.

The one place symbols survive at the frontier is the **plan / subtask
level** — π₀.₅'s predicted semantic subtask, Gemini Robotics 1.5's ER↔VLA
split — never as a perceptual bottleneck. This distinction (task-level
symbols: yes; perceptual-level symbols: no) is worth holding onto, because
it is precisely the boundary a planner-distillation architecture straddles.

### 1.3 Nuance: it is *not* simply "dense tokens win"

The field does **not** universally use dense token grids as policy input:

- TRI's LBM uses a **single CLS vector per camera** — but the extractor is
  finetuned end-to-end, and there are **six** views including four wrist
  cameras.
- Diffusion Policy uses a **32-keypoint spatial softmax** — a learned,
  differentiable, task-trained keypoint bottleneck, descended from Levine,
  Finn, Darrell, Abbeel, "End-to-End Training of Deep Visuomotor Policies"
  (JMLR 2016) and Finn et al., "Deep Spatial Autoencoders for Visuomotor
  Learning" (ICRA 2016), and carried forward as robomimic's
  `SpatialSoftmax(num_kp=32)`. Mechanism: convolutions reduce channels to K
  keypoints, a 2-D softmax over pixel locations gives a spatial
  distribution per keypoint, and its expected pixel location is the 2-D
  output; K such 2-D points are the encoder output.
- RT-1 compresses 81 spatial tokens to **8** per frame with TokenLearner.

The invariant across all of them is therefore **not token count**. It is
that the visual representation is optimized against the control objective,
and that its bottleneck — if any — is *learned* rather than hand-specified,
and is *dimensioned by the task* rather than by an ontology of object
classes.

### 1.4 Direct ablation evidence: observation enrichment moves contact-rich performance

- **FMB: a Functional Manipulation Benchmark for Generalizable Robotic
  Learning** — Jianlan Luo, Charles Xu, Fangchen Liu, Liam Tan, Zipeng Lin,
  Jeffrey Wu, Pieter Abbeel, Sergey Levine; 2024;
  <https://arxiv.org/abs/2401.08553>. Insertion task, same policy class,
  only inputs varied (Table 3): 3× RGB + velocity = **2/25**; 3× RGB +
  velocity + **force/torque** = **11/25**; 3× RGBD + velocity = 2/25; RGBD +
  velocity + F/T = **5/25**. A 5.5× swing from adding one missing
  observation channel — and depth actively *hurt* when combined with F/T.
  Conclusion quoted: force/torque "is crucial for contact-rich manipulation
  tasks like this."
- **Fine-Tuning Vision-Language-Action Models: Optimizing Speed and
  Success** (OpenVLA-OFT) — Moo Jin Kim, Chelsea Finn, Percy Liang; 2025;
  <https://arxiv.org/abs/2502.19645>. Adding wrist camera + proprioceptive
  state took LIBERO from **95.3% → 97.1%**.
- **What Matters in Learning from Offline Human Demonstrations for Robot
  Manipulation** (robomimic) — Ajay Mandlekar, Danfei Xu, Josiah Wong,
  Soroush Nasiriany, Chen Wang, Rohun Kulkarni, Li Fei-Fei, Silvio
  Savarese, Yuke Zhu, Roberto Martín-Martín; CoRL 2021;
  <https://arxiv.org/abs/2108.03298>. Omitting wrist-camera observations
  costs **10–45%** absolute (Can: 73.3% → 43.3%). *[subagent-extracted]*
- **PEAfowl** (2026) — <https://arxiv.org/abs/2601.17885>, evaluated on
  RoboTwin 2.0. Monotone view ablation: 47.1% (all views) → 35.0% (drop
  front) → **26.8%** (head camera only). The collapse concentrates on the
  *fine* tasks: Hanging Mug 30 → 11 → **2**. *[subagent-extracted; low-profile
  preprint]*
- **Imagination at Inference** (2025) —
  <https://arxiv.org/abs/2509.15717>. Real strawberry picking: 30% (agent
  view only) → 60% (*synthesized* in-hand view) → 80% (real in-hand view).
  Even a hallucinated extra viewpoint recovers half the deficit.
  *[subagent-extracted]*

### 1.5 The keypoint line, and the documented reasons the field moved

**Ancestry.** kPAM: KeyPoint Affordances for Category-Level Robotic
Manipulation — Lucas Manuelli, Wei Gao, Peter Florence, Russ Tedrake; ISRR
2019; <https://arxiv.org/abs/1903.06684>. Semantic 3-D keypoints as the
object representation, with manipulation targets specified as geometric
costs/constraints on keypoints. Follow-up kPAM-SC (Gao et al. 2020) adds
shape completion. Dense Object Nets — Peter Florence, Lucas Manuelli, Russ
Tedrake; CoRL 2018 (best paper) — and Self-Supervised Correspondence in
Visuomotor Policy Learning — Florence, Manuelli, Tedrake; RA-L 2020;
<https://arxiv.org/abs/1909.06933> — are the visuomotor branch. Worth
noting: these were already **dense per-pixel descriptors**, not sparse
class-specific reads; the paper reports sample-complexity and generalization
benefits over autoencoding and end-to-end training with as few as 50 demos,
including on deformables and textureless symmetric objects.

**The explicit rationale for abandoning explicit object representations** is
in Transporter Networks: Rearranging the Visual World for Robotic
Manipulation — Andy Zeng, Pete Florence, Jonathan Tompson, Stefan Welker,
Jonathan Chien, Maria Attarian, Travis Armstrong, Ivan Krasin, Dan Duong,
Ayzaan Wahid, Vikas Sindhwani, Johnny Lee; CoRL 2020;
<https://arxiv.org/abs/2010.14406>. Verbatim, from the Introduction:

> "Integrating object-centric assumptions – e.g., object keypoints,
> embeddings, or dense descriptors – has been shown to improve sample
> efficiency. However, these representations often impose data collection
> burdens (i.e., configuring scenes with specific singulated objects) and
> still struggle to address challenging scenarios with unseen classes of
> objects, occluded objects, highly deformable objects, or piles of small
> objects."

and their alternative:

> "In this work, we propose the Transporter Network, a simple end-to-end
> model architecture that preserves spatial structure for vision-based
> manipulation, without object-centric assumptions."

**Lineage observation (factual, from authorship):** the same lab lineage
(Tedrake, MIT CSAIL / TRI) that produced kPAM and Dense Object Nets now
ships Diffusion Policy and LBM with no keypoint intermediate at all.

**The general modular-pipeline critique** is codified in End-to-end
Autonomous Driving: Challenges and Frontiers — Li Chen, Penghao Wu, Kashyap
Chitta, Bernhard Jaeger, Andreas Geiger, Hongyang Li; IEEE TPAMI 2024;
<https://arxiv.org/abs/2306.16927>: modular pipelines suffer **information
loss between modules, compounding errors, and inefficient resource use**
because of decoupled learning and hand-designed information flow across
interfaces trained on proxy objectives; end-to-end systems benefit from
joint feature optimization for perception and planning.

### 1.6 Honest counter-evidence: sparse keypoints do work, under conditions

- **P3-PO: Prescriptive Point Priors for Visuo-Spatial Generalization of
  Robot Policies** — Mara Levy, Siddhant Haldar, Lerrel Pinto, Abhinav
  Shrivastava; 2024; <https://arxiv.org/abs/2412.06784>. A human prescribes
  semantically meaningful points on **one** demo frame (<5 s); **DIFT**
  (diffusion-based correspondence) transfers them to other demos' first
  frames; **Co-Tracker**, modified for online frame-by-frame tracking,
  follows them through the whole trajectory; points are **back-projected to
  3-D with depth** (ground-truth RGB-D or Depth Anything 2 — equivalent
  performance). Tasks: pick mug, lift plate, mug on plate, take out bottle
  (all quasi-static), plus sweeping and microwave opening. Baselines: BAKU
  on full RGB, BAKU on RGB-D, GROOT (object-centric 3-D point cloud).
  Results: **+43%** in-domain, **+58%** novel object instances, **+80%**
  with background distractors. Limitations section, verbatim:
  > "P3-PO's reliance on existing vision models makes it susceptible to
  > their failures. For instance, point tracking failures under occlusion
  > hurt policy performance."
  > "Point abstractions facilitate better generalization, [but] they lose
  > information about scene context that could be important for navigation
  > amid obstacles or clutter."
  Residual failures are attributed largely to depth noise.
- **Point Policy: Unifying Observations and Actions with Key Points for
  Robot Manipulation** — Siddhant Haldar, Lerrel Pinto; Feb 2025;
  <https://arxiv.org/abs/2502.20391>. Semantically meaningful key points
  from off-the-shelf vision models; human hand poses translated to robot
  poses for a morphology-agnostic representation; learns from human video
  only, no teleop. Eight real tasks; **+75%** absolute over prior work in
  matched settings, **+74%** on novel object instances, robust to clutter.
- **Object-Centric Representations Improve Policy Generalization in Robot
  Manipulation** — Alexandre Chapin, Bruno Machado, Emmanuel Dellandrea,
  Liming Chen; May 2025; <https://arxiv.org/abs/2505.11563>. Benchmarks
  object-centric vs global vs dense encoders across sim and real tasks under
  lighting / texture / distractor shift; OCR-based policies "outperform
  dense and global representations in generalization settings, even without
  task-specific pretraining." The abstract does not separate in-distribution
  from OOD, and no failure modes for OCR are identified in the accessible
  text.
- Related object-centric line, for completeness: SORNet (Yuan et al., CoRL
  2021, best-systems finalist), GROOT — Learning Generalizable Manipulation
  Policies with Object-Centric 3D Representations (Zhu et al., CoRL 2023,
  <https://arxiv.org/abs/2310.14386>), POCR — Composing Pre-Trained
  Object-Centric Representations for Robotics From "What" and "Where"
  Foundation Models (Shi et al., ICRA 2024,
  <https://arxiv.org/abs/2404.13474>), DOCIR (2025,
  <https://arxiv.org/abs/2503.11565>).

**The conditions under which sparse points win, read precisely:** many
points covering object geometry, **tracked continuously through the episode
by a temporal tracker**, lifted to 3-D with depth, on quasi-static tasks —
and the win is in *generalization*, not precision. All three keypoint papers'
advantage is OOD robustness, and P3-PO names upstream-perception failure and
lost scene context as its failure modes.

### 1.7 Adjacent evidence on modality, trimmed from the headline report

- **Implicit Behavioral Cloning** — Florence, Lynch, Zeng, Ramirez, Wahid,
  Downs, Wong, Lee, Mordatch, Tompson; CoRL 2021;
  <https://arxiv.org/abs/2109.00137>. Energy-based (implicit) BC beats
  explicit MSE BC on contact-rich, tight-tolerance tasks; a precursor to the
  diffusion-head line and a Diffusion Policy baseline.
- Secondary/aggregated claim encountered in search, primary source not
  isolated: "in contact-rich tasks, state observations as inputs do not
  perform well compared with image pixel inputs." **Flagged as unverified.**
  The verified nearby result is FMB §1.4.
- Tactile/force line for contact-rich sensing: VibeCheck (2025,
  <https://arxiv.org/abs/2504.15535>), "Blind Dexterous Grasping via
  Real2Sim2Real Tactile Policy Learning" (2026). Not pursued.

---

## Q2. Frozen pretrained vision encoders as policy inputs

*Most of this section is subagent-extracted; the DINO-WM table and the Patch
Policy abstract were verified directly by the orchestrator and are marked.*

### 2.1 The benchmark line disagrees with itself

- **R3M: A Universal Visual Representation for Robot Manipulation** — Suraj
  Nair, Aravind Rajeswaran, Vikash Kumar, Chelsea Finn, Abhinav Gupta; CoRL
  2022; <https://arxiv.org/abs/2203.12601>. Claims frozen Ego4D-pretrained
  features beat training from scratch by >20% absolute.
- **Real-World Robot Learning with Masked Visual Pre-training** (MVP) —
  Ilija Radosavovic, Tete Xiao, Stephen James, Pieter Abbeel, Jitendra
  Malik, Trevor Darrell; CoRL 2022; <https://arxiv.org/abs/2210.03109>.
  Same claim for frozen MAE features. *Per-task margins not independently
  confirmed.*
- **Where are we in the search for an Artificial Visual Cortex for Embodied
  Intelligence?** (VC-1 / CortexBench) — Arjun Majumdar, Karmesh Yadav et
  al.; NeurIPS 2023; <https://arxiv.org/abs/2303.18240>. Across 17 tasks
  there is **no universal winner**: VC-1 68.7, MVP 67.5, R3M 58.0, CLIP
  57.0, frozen random-init 20.4. The adaptation table is the load-bearing
  part: **end-to-end finetuning helps data-rich navigation (ImageNav 70.3 →
  81.6) but destroys few-shot BC (Adroit 59.3 → 15.9, MetaWorld 88.8 →
  22.7), while in-domain self-supervised (MAE) adaptation with the policy
  still reading frozen features helps everywhere** (Adroit → 72.0, MetaWorld
  → 96.0, DMControl 66.9 → 80.9).
- **On Pre-Training for Visuo-Motor Control: Revisiting a
  Learning-from-Scratch Baseline** — Nicklas Hansen, Zhecheng Yuan, Yanjie
  Ze, Tongzhou Mu, Aravind Rajeswaran, Hao Su, Huazhe Xu, Xiaolong Wang;
  ICML 2023; <https://arxiv.org/abs/2212.05749>. A shallow scratch ConvNet
  **with random-shift augmentation** matches or beats frozen
  R3M/MVP/VC-1 — real-robot Pick **55.0 (scratch) vs 35.0 (best
  pretrained)**. Finetuning frozen encoders moves results wildly and
  inconsistently (R3M 64.0 → 80.5, but MVP 44.0 → **31.1**). Diagnosis:
  augmentation, not pretraining, does most of the work at small in-domain
  data scale.
- **An Unbiased Look at Datasets for Visuo-Motor Pre-Training** — Sudeep
  Dasari, Mohan Kumar Srirama, Unnat Jain, Abhinav Gupta; CoRL 2023;
  <https://arxiv.org/abs/2310.09289>. Sim and real rankings are essentially
  uncorrelated (**R² ≈ 32%**); ImageNet/Kinetics pretraining beats
  Ego4D/MVP on hardware. Direct consequence: encoder A/Bs read on one
  substrate are weak evidence for another.
- **Encoder Winners Do Not Reliably Transfer Across VLA Backbone Scale**
  (2026) — <https://arxiv.org/abs/2606.14153>. Extends the same caution to
  policy-trunk scale. *[low-profile preprint]*

### 2.2 The confound running through all of it: how the features are consumed

Every paper reporting frozen features *failing* consumes a **global
vector** — VC-1's CLS token on manipulation, Dasari's 768-d pooled vector,
DINOv3-DP's global FiLM condition, Diffusion Policy's frozen-R3M comparison.
Every paper reporting frozen features *succeeding at precision* consumes the
**dense grid**. No paper runs the full frozen/finetuned × pooled/dense 2×2
on the same tasks — a genuine hole in the literature.

### 2.3 The direct pooled-vs-dense ablations

- **Patch Policy: Efficient Embodied Control via Dense Visual
  Representations** — Gaoyue Zhou, Zichen Jeff Cui, Ada Langford, Bowen Tan,
  Yann LeCun, Lerrel Pinto; arXiv **2607.18236**, submitted **20 July
  2026**; <https://arxiv.org/abs/2607.18236>.
  *Verified by the orchestrator from the primary abstract:* a
  transformer-based policy consuming **dense pretrained ViT patch tokens**
  without full-VLM overhead, using a **block-causal attention mask** for
  temporal causality while attending over many patch tokens per
  observation; **"40% relative improvement over policies using
  state-of-the-art global-pooled representations"**, and it **"surpasses
  fine-tuned OpenVLA-OFT by 18% while using roughly 0.7% of the
  parameters"**, across four simulated and three real-world suites.
  *Full-text detail (subagent-extracted, NOT verified by the
  orchestrator):* all backbones held frozen, only the head trains; Push-T
  patch-count sweep **256 → 0.69, 64 → 0.52, 16 → 0.53, 4 → 0.51, 1 (CLS)
  → 0.48**; on the same frozen features Push-T global-pool 0.54 / CLS 0.59
  / **patch 0.80**; real 2 mm cable insertion **70% (patch) vs 60%
  (pooled) vs 30% (OpenVLA-OFT)**; frozen-backbone ranking WebSSL ≈ DINOv2
  > DINOv3 ≈ V-JEPA 2 > SigLIP-2.
  **Caveats: single group, one-week-old preprint at time of writing, no
  frozen-vs-finetuned arm.**
- **Attentive Feature Aggregation** (AFA) — Tsagkas et al.; 2025;
  <https://arxiv.org/abs/2511.10762>. Learned attention pooling over patch
  tokens vs global pooling, across 14 pretrained visual representations.
  In-domain gain is marginal (63.1% → 66.4%) but **OOD is enormous**: real
  SO-101 pick-place **17.5% → 75.0%**; KUKA pushing **0% → 100%**. Reports
  that spatial softmax gives little OOD robustness and that TokenLearner
  loses spatial information. *[subagent-extracted; frozen-vs-finetuned
  comparison read off figures]*
- **The counter-result — PRISM** (2026) —
  <https://arxiv.org/abs/2606.15232>. With a **scratch** ResNet-18 on
  robomimic: **spatial softmax (64-d) 90.0% > AvgPool 81.1% > MaxPool 71.9%
  > NoPool flattened-dense 70.7%.** Flattening a grid into an MLP is the
  *worst* option tested. Their bottleneck claim is **resolution**, not
  pooling (ToolHang 4.7% → 7.3% → 11.3% with progressively less
  downsampling). *[subagent-extracted]*
  **Reconciliation, and it matters: "dense" only pays if the head can
  *attend*.** Patch Policy's win comes with a transformer head over the
  tokens; PRISM's loss comes from flattening tokens into an MLP. The head
  architecture is load-bearing, not the raw token count.
- **Theia: Distilling Diverse Vision Foundation Models for Robot Learning**
  — Jinghuan Shang et al.; CoRL 2024; <https://arxiv.org/abs/2407.20179>.
  Offers a quantitative diagnostic: the **entropy of the spatial-token
  feature-norm distribution correlates with downstream policy performance at
  R = 0.943** across regular (non-outlier) models. *[subagent-extracted]*

### 2.4 Adapters as the settled compromise

- **Lossless Adaptation of Pretrained Vision Models for Robotic
  Manipulation** — Mohit Sharma, Claudio Fantacci, Yuxiang Zhou, Skanda
  Koppula, Nicolas Heess, Jon Scholz, Yusuf Aytar; ICLR 2023;
  <https://arxiv.org/abs/2304.06600>. Full finetuning causes representational
  drift; **~1% adapter parameters close most of the frozen↔finetuned gap**.
  Critically: frozen features cope on easy tasks and **degrade as tasks get
  harder** — multi-object interaction, wider initial-state randomization.
  *[subagent-extracted]*
- **Convolution Injector for Pretrained Transformers** — ICML 2024;
  <https://arxiv.org/abs/2406.06072>. Argues pretrained ViTs lack the
  locality and translation-equivariance inductive biases control needs, and
  injects convolutions into the frozen ViT. *[subagent-extracted]*
- **DINOBot** — Norman Di Palo, Edward Johns; ICRA 2024. Frozen DINO-ViT
  features used for retrieval + alignment rather than as direct policy
  conditioning; relevant as the "frozen features for correspondence, not
  control" branch. *[not independently fetched]*

### 2.5 JEPA-style frozen features for policy conditioning

- **V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction
  and Planning** — Mahmoud Assran, Adrien Bardes et al. (Meta); 2025;
  <https://arxiv.org/abs/2506.09985>. **Encoder frozen**; a ~300M
  **block-causal action-conditioned predictor over the full 16×16×1408 patch
  feature map** (3-D RoPE; never pooled), post-trained on <62 h of unlabeled
  Droid interaction video. Zero-shot Franka results: grasp cup 70/60 vs Octo
  20/10; pick-place cup 80/80 vs 20/10; **16 s per action vs Cosmos's 4 min
  per action**, with Cosmos at 0% on grasp-cup. Stated limitations are
  exactly the sufficiency question: camera-pose sensitivity, autoregressive
  error accumulation, dependence on image goals. *[subagent-extracted]*
- **DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot
  Planning** — Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto; v1 Nov
  2024, v2 Feb 2025; <https://arxiv.org/abs/2411.04983>.
  **Verified by the orchestrator from the full text.** §3.1.1: *"The
  observation model remains frozen during training and testing."* §4.4:
  *"world models that encode observations as a single latent vector show a
  significant drop in performance"* on complex spatial tasks. Table 2 —
  frozen encoder swapped, everything else fixed (↑ success for
  Maze/Wall/Reach/PushT; ↓ Chamfer distance for Rope/Granular):

  | Encoder | PointMaze ↑ | Wall ↑ | Reach ↑ | PushT ↑ | Rope ↓ | Granular ↓ |
  |---|---|---|---|---|---|---|
  | R3M | 0.94 | 0.34 | 0.40 | 0.42 | 1.13 | 0.95 |
  | ResNet | 0.98 | 0.12 | 0.06 | 0.20 | 1.08 | 0.90 |
  | DINO CLS | 0.96 | 0.58 | 0.60 | 0.44 | 0.84 | 0.79 |
  | **DINO Patch (theirs)** | **0.98** | **0.96** | **0.92** | **0.90** | **0.41** | **0.26** |

- Skeptical 2026 preprints on JEPA latents for control (**low-profile,
  unreplicated**): **Delta-JEPA** (<https://arxiv.org/abs/2606.31232>)
  argues V-JEPA latents are insufficiently *action-sensitive*;
  **value-guided action planning with JEPA world models**
  (<https://arxiv.org/abs/2601.00844>) finds the frozen self-supervised
  latent geometry is not automatically a good planning metric.
  *[subagent-extracted]*

---

## Q3. Deployment-time execution mechanics

*Primary-source items verified by the orchestrator are marked; the code-repo
constants and the 2025–26 async line are subagent-extracted.*

### 3.1 ACT temporal ensembling — exact mechanism

*Verified from the ACT paper (ar5iv).* The policy is queried **every**
timestep (not every k), so up to **k** overlapping chunks contain a
prediction for time t. The executed action is

```
a_t = Σ_i w_i · A_t[i] / Σ_i w_i        with  w_i = exp(−m · i)
```

where `w_0` is the weight for the **oldest** action, and — verbatim — *"the
speed for incorporating new observation is governed by m, where a smaller m
means faster incorporation."* Chunk size **k = 100** at 50 Hz control (2 s of
action). Observation stack per §1.1: four cameras, dense 1200×512 token
sequence, single timestep, 14-D joints. The CVAE encoder conditions on
current joint positions + the target action sequence and **excludes images**
for faster training.

**The shipped constant.** *[subagent-extracted from `tonyzhaozh/act` /
LeRobot]* `m = 0.01`, with weights explicitly normalized. Over ≤100 entries
the oldest/newest ratio is only `exp(−0.99) ≈ 0.37` — i.e. in practice
**near-uniform averaging of up to 100 predictions**, mildly favouring older,
more-consistent ones.

**Reported ablations** *(verified from the paper)*: chunking is worth **+43
pp** — k = 1 → ~1%, k = 100 → ~44% averaged over four settings, tapering at
k ≥ 200 (attributed to lack of reactive behaviour). Temporal ensembling is
worth only **+3.3 pp for ACT** and **+4 pp for BC-ConvMLP**. Removing the
CVAE on human data collapses 35.3% → 2%.

**The field has since abandoned temporal ensembling.**
- LeRobot ships `temporal_ensemble_coeff = None` (full 100-step open-loop
  replay) and forces `n_action_steps == 1` when TE is enabled.
  *[subagent-extracted]*
- ALOHA Unleashed: *"we do not need the temporal ensembling from [ACT], and
  simply execute the 50 actions in the chunk open loop."* (The
  open-loop-execution half of this quote is orchestrator-verified; the
  explicit "we do not need" clause is subagent-extracted.)
- Strongest negative, from RTC (§3.3): *"TE performs poorly across the
  board, even with an inference delay of d = 0 … averages of valid actions
  are not necessarily valid"*, and at +100/+200 ms delay TE variants *"do
  not run at all due to causing such high oscillations."*
- Structural reason: TE requires a forward pass per control tick (20 ms at
  50 Hz). ACT's ~10 ms pass fits; ALOHA Unleashed's 43 ms diffusion pass
  (RTX 4090) does not.

### 3.2 Diffusion Policy receding-horizon control

*Verified from the paper (ar5iv + HTML v5).* At time t the policy takes the
latest **T_o** steps of observation, predicts **T_p** steps of action, and
executes **T_a** steps **without replanning**, then replans. Values: **T_o =
2, T_p = 16, T_a = 8** for most tasks (T_p = 80 for Kitchen and Real Push-T;
T_a = 6 for Real Push-T) — i.e. **T_a ≈ T_p / 2**.

Two named benefits of sequence prediction, both directly relevant to an
idle/hold failure mode:

1. **Temporal action consistency.** Without sequence prediction, single-step
   policies produce *"jittery actions that alternate between the two valid
   trajectories"* when the demonstration distribution is multimodal.
2. **Robustness to idle actions.** *"Idle actions occur when a demonstration
   is paused and results in sequences of identical positional actions"*;
   *"single-step policies can easily overfit to this pausing behavior"*; and
   **"BC-RNN and IBC often get stuck in real-world experiments when the idle
   actions are not explicitly removed from training."** Summary sentence:
   *"Having an action horizon greater than 1 helps the policy predict
   consistent actions and compensate for idle portions of the
   demonstration, but too long a horizon reduces performance due to slow
   reaction time."*

Observation-horizon ablation (Fig. 12): vision-based Diffusion Policy
*"prefers low but > 1 observation horizon"* — performance **decreases** with
longer observation horizon; state-based is insensitive.

**Diffusion Policy does not use temporal ensembling at all** — pure receding
horizon.

Visual-encoder findings from the same paper (see also §2.2): different camera
views use **separate encoders**, encoded independently per timestep then
concatenated; end-to-end training is *"still the most effective way to
incorporate visual observation into Diffusion Policy"*; Square task
**end-to-end ResNet-18 94% vs frozen pretrained 58% vs finetuned 92%**; and
on real Push-T, **"Diffusion Policy with R3M achieves an 80% success rate but
predicts jittery actions and is more likely to get stuck compared to the
end-to-end trained version"**, with ImageNet features showing *"abrupt
actions and poor performance."*

### 3.3 Real-time / asynchronous chunk execution (2025–26)

*[all subagent-extracted]*

- **Real-Time Execution of Action Chunking Flow Policies** (RTC) — Kevin
  Black, Manuel Y. Galliker, Sergey Levine (Physical Intelligence); Jun
  2025; <https://arxiv.org/abs/2506.07339>. Poses asynchronous chunking as
  **inpainting**: freeze the first `d` actions (the already-executed
  prefix, `d = ⌊δ/Δt⌋` ticks of inference latency), soft-mask-guide the
  overlap region, leave the tail free — with a guidance-weight clip β
  required for stability. **No retraining needed.** Real π₀.₅: H = 50,
  s = 25, latency 76 ms → 97 ms; **RTC is "completely robust to injected
  delay, showing no degradation" out to +200 ms, while synchronous
  execution "degrades linearly."** BID underperforms RTC at 2.3× its
  latency; hard masking underperforms soft masking.
- **Training-Time RTC** (2025) — <https://arxiv.org/abs/2512.05964>.
  Conditions on action prefixes at training time (108 ms vs 135 ms; no
  inference-time overhead).
- **Bidirectional Decoding: Improving Action Chunking via Guided Test-Time
  Sampling** (BID) — Yuejiang Liu, Jubayer Ibn Hamid, Annie Xie, Yoonho Lee,
  Maximilian Du, Chelsea Finn; 2024/2025;
  <https://arxiv.org/abs/2408.17355>. **The crisp theory of the chunk-length
  tradeoff.** Two opposing quantities: *observation advantage* (recent states
  favour short horizons) vs *maximum inference disadvantage* (worst-case
  divergence from wrongly inferring unobserved state). Prop. 1 gives a
  two-sided bound; **Corollary 2 (consistency): in deterministic
  environments with a multimodal demonstrator, longer horizons win.
  Corollary 3 (reactivity): in stochastic environments with large prediction
  error, shorter horizons win.** So the short-chunk failure is **mode
  idiosyncrasy** — each re-query independently re-samples a mode, giving an
  incoherent executed trajectory. Method: backward coherence (L2 to the
  previous chunk over the overlap) + forward contrast (pull toward a strong
  policy's samples, push away from a weak one's). Results: **+32% relative
  (+46% with EMA)** over vanilla across 7 sim tasks; VQ-BeT Push-T under
  noise 13.0% → 31.7%; real dynamic picking 2× success; ~2× inference cost.
  Their 1-D diagnostic instantiates the corollaries: optimal h = 10 at noise
  0.0, h = 5 at 0.2, **h = 1 at 0.4**.
- **A2C2 / "Leave No Observation Behind"** (2025) —
  <https://arxiv.org/abs/2509.23224>. A lightweight **per-control-step
  correction head** on top of any chunked VLA, taking the latest observation
  + the base action + a positional encoding of the action's index within the
  chunk: **+23 pp over RTC on Kinetix, +7 pp on LIBERO-Spatial**, with gains
  growing with longer execution horizons **even at zero injected delay**.
  The cleanest "small residual head restores per-tick reactivity" result.
- **LeRobot asynchronous inference** (HuggingFace) — merges chunk overlaps
  with a default `weighted_average` and re-queries at
  `chunk_size_threshold ≈ 0.5–0.6`.
- Also in this cluster: **Streaming Flow Policy** (2025,
  <https://arxiv.org/abs/2505.21851>); **Consistency Policy** (Prasad et
  al., RSS 2024, <https://arxiv.org/abs/2405.07503>); **Mixture of
  Horizons** (2025, <https://arxiv.org/abs/2511.19433> — π₀.₅ + MoH → 99%
  LIBERO at 2.5× throughput); **entropy-triggered adaptive chunking** (2026,
  <https://arxiv.org/abs/2604.04161>); **Improving Generative Behavior
  Cloning via Self-Guidance and Adaptive Chunking** (2025,
  <https://arxiv.org/abs/2510.12392>).

### 3.4 Recurrent policies vs chunked transformers, and the recurrent-state pitfall

- **robomimic** (Mandlekar et al., CoRL 2021): **BC-RNN (2-layer LSTM, 400
  hidden units) is the strongest standard BC baseline** — *"Methods that
  make decisions based on history … outperform other methods on human
  datasets"*, with a gap up to **~55% on Transport (proficient-human)**. But
  sequence length swept over {10, 30, 50} showed *"longer sequence length
  does not improve performance significantly"* (shipped default 10). Same
  paper, opposite direction: adding extra proprioceptive observations
  **hurts low-dim agents by 49–88% relative**. *[subagent-extracted]*
- The published recurrent failure mode **is** the freeze: Diffusion Policy
  reports BC-RNN and IBC *"often get stuck"* on unfiltered idle actions
  (§3.2, orchestrator-verified). ACT names the general cause: a single-step
  policy *"would struggle with temporally correlated confounders, such as
  pauses in the middle of a demonstration."*
- **Causal Confusion in Imitation Learning** — Pim de Haan, Dinesh
  Jayaraman, Sergey Levine; NeurIPS 2019;
  <https://arxiv.org/abs/1905.11979>. *"Access to more information can
  yield worse performance"* — BC is non-causal and will treat an *effect* of
  the expert's action as a cause. Adding previous-action information to
  MountainCar drops reward ~450 → ~250. *[subagent-extracted]*
- **Fighting Copycat Agents in Behavioral Cloning from Observation
  Histories** — Chuan Wen, Jierui Lin, Trevor Darrell, Dinesh Jayaraman,
  Yang Gao; NeurIPS 2020; <https://arxiv.org/abs/2010.14876>. *"In
  partially observed settings when expert actions are strongly correlated
  over time: the imitator learns to cheat by predicting the expert's
  previous action, rather than the next action."* The pathology is **worst
  exactly on hold-still frames**, where `a_t = a_{t−1}` identically, and it
  is a closed-loop fixed point. *[subagent-extracted]*
- **Keyframe-Focused Visual Imitation Learning** — Chuan Wen, Jierui Lin,
  Jianing Qian, Yang Gao, Dinesh Jayaraman; ICML 2021;
  <https://arxiv.org/abs/2106.06452>. Reported fix: upweight frames where
  `a_t ≠ a_{t−1}` (changepoints / keyframes). *[subagent-extracted]*
- **Sequence Model Imitation Learning with Unobserved Contexts** — Gokul
  Swamy, Sanjiban Choudhury, J. Andrew Bagnell, Zhiwei Steven Wu; NeurIPS
  2022; <https://arxiv.org/abs/2208.02225>. **Orchestrator-verified from the
  full text.** Off-policy learners with history produce **"latching
  behavior: a naive repetition of past actions"**, because *"even if the
  first action was chosen at random, by treating it as though it was
  produced by the expert … the learner is likely to continue to repeat the
  past action."* Theorems 5.4 / 5.5: under asymptotic realizability the
  on-policy asymptotic imitation gap is bounded by `ε_on(∞)·H` while the
  off-policy bound **sums** error across time, and there exist CMDPs where
  the off-policy bound is attained. Empirically (HalfCheetah velocity
  tracking; Ant with a target revealed at t = 200): *"adding history to BC
  actually reduces the performance of the learned policies, in contrast to
  DAgger"* and *"using sequence models harms BC performance while reducing
  DAgger moment-matching error."*
- Also relevant, not pursued: Codevilla et al., "Exploring the Limitations
  of Behavior Cloning for Autonomous Driving" (ICCV 2019).

---

## Q4. Multimodality head choices under ambiguous conditioning

### 4.1 Where a better head clearly wins (observation-poor regime)

- **Octo: An Open-Source Generalist Robot Policy** — Octo Model Team; RSS
  2024; <https://arxiv.org/abs/2405.12213>. *Orchestrator-verified.* Head
  ablated on fixed architecture and data, WidowX: **diffusion 83% / MSE 35%
  / discretized 18%.** Conclusion: diffusion decoding *"can model
  multi-modal action distributions (unlike the MSE head) while retaining the
  precision of continuous actions (unlike the discrete head)"*; qualitatively
  diffusion policies *"act more decisively than MSE-trained policies, and
  more precisely than those trained with discretized actions."* Observation
  context: **1–2 cameras, wrist present in only 27% of data, 2-frame
  history** — a genuinely observation-poor regime.
- **Diffusion Policy** beats LSTM-GMM (i.e. a GMM/MDN head), IBC, and BeT by
  **~47% average** across its benchmark suite.
- **Behavior Transformers: Cloning k modes with one stone** — Nur Muhammad
  Shafiullah, Zichen Cui, Ariuntuya Altanzaya, Lerrel Pinto; NeurIPS 2022.
  k-means action discretization + offset head; the ancestor of the
  tokenized-head line.
- **Behavior Generation with Latent Actions** (VQ-BeT) — Seungjae Lee,
  Yibin Wang, Haritheja Etukuru, H. Jin Kim, Nur Muhammad Shafiullah,
  Lerrel Pinto; ICML 2024; <https://arxiv.org/abs/2403.03181>.
  *Orchestrator-verified.* Hierarchical **residual VQ** over action chunks
  (N_q = 2: primary "coarse cluster" codes + secondary refinement codes),
  focal-loss code prediction with β-weighted secondary codes, plus an
  **offset head** for full fidelity. Results: PushT final IoU **0.78** (vs
  DiffPolicy-T 0.74, BC 0.65, BeT 0.39); Kitchen 3.66/4 (vs 3.44, 0.18,
  3.07); Multimodal Ant 3.22 (vs 2.90); BlockPush 1.79 (vs 1.93 — a loss);
  best in 5/7 unconditional and 6/7 conditional tasks, at **5× the
  inference speed of diffusion policies**. Stated diagnosis of BeT's limit:
  k-means *"struggles to scale for high-dimensional action spaces or long
  sequences, and lacks gradient information."* On partial observability the
  paper only reframes BC as `P(a_t | o_{t−h:t})` — **it does not run a
  dedicated partial-observability experiment**, contrary to how the abstract
  reads. Real-robot note: a low-cost mobile manipulator's controller noise
  *"causes models to go out of distribution during even a short period
  (three timesteps) of open-loop rollout."*

### 4.2 Where a better head stops mattering (observation-rich regime)

- **OpenVLA-OFT** (Kim, Finn, Liang 2025). *Orchestrator-verified.* LIBERO
  averages: autoregressive discrete tokens **76.5%** → parallel decoding +
  chunking with discrete tokens **90.2%** → **+ continuous L1 regression
  95.3%** → **+ continuous diffusion 95.4%.** Verbatim: *"L1 regression and
  diffusion variants achieve comparable performance, indicating that the
  high-capacity OpenVLA model can effectively model the multi-task action
  distribution even with simple L1 regression"*, and L1 *"offers practical
  advantages … faster training convergence and inference speed while
  maintaining strong performance."* Observation context: **2 cameras +
  proprioception** (low-dim state via a separate projection network into one
  extra input embedding).
  **The Octo↔OFT contrast is the cleanest available statement of the
  regime dependence: the head advantage shrinks as observability improves.**
- **π₀.₅** and **Knowledge Insulating Vision-Language-Action Models: Train
  Fast, Run Fast, Generalize Better** — Danny Driess et al. (Physical
  Intelligence); 2025; <https://arxiv.org/abs/2505.23705> — treat the
  discrete-vs-flow choice as a **training-speed and knowledge-transfer**
  question, not an expressivity one: naively attaching a continuous
  diffusion/flow expert *harms* both training speed and VLM knowledge
  transfer, so they finetune the backbone on **discretized** actions with
  next-token prediction while adapting a flow-matching action expert
  **without propagating its gradients into the backbone**. π₀.₅ itself
  pretrains with FAST discrete tokens and post-trains a flow-matching action
  expert (combined cross-entropy + flow L2 loss); rationale quoted: *"VLA
  training can be much faster when actions are represented by discrete
  tokens … Unfortunately, such discrete representations are less
  well-suited for real-time inference."*
- **FAST: Efficient Action Tokenization for Vision-Language-Action Models**
  — Karl Pertsch et al.; 2025; <https://arxiv.org/abs/2501.09747>. Naive
  per-dimension per-timestep binning *"performs poorly when learning
  dexterous skills from high-frequency robot data"*; a DCT-compression
  tokenizer lets discrete-token π₀ **match diffusion VLAs** while cutting
  training time up to 5×. I.e. a better *tokenizer*, not a better
  distribution family, closed that gap.
- **π₀** (2024) makes the architectural (not statistical) case against
  discretization: *"OpenVLA struggles on these tasks because its
  autoregressive discretization architecture does not support action
  chunks."* π₀ itself: flow matching, **H = 50**, 10 Euler integration steps
  (δ = 0.1), up to 50 Hz.
- **Discrete Diffusion VLA** (2025) — <https://arxiv.org/abs/2508.20072>.
  On LIBERO-Goal-OOD, language-perturbation degradation **0.8%** vs 8.0%
  (parallel decoding), 2.4% (continuous diffusion), 3.2% (L1); vision
  degradation 20.4% vs 22.6% / 29.0% / 23.2%. Notably **OpenVLA-OFT (L1)
  achieves the highest in-distribution accuracy** while the discrete
  diffusion head is most OOD-robust — i.e. head choice trades in-distribution
  precision against robustness, and neither dominates.

### 4.3 The direct answer: no head choice fixes under-determined conditioning

Three independent lines converge.

**(1) Empirical, on precisely the wandering→freezing signature.**
**Exploiting Policy Idling for Dexterous Manipulation** — Annie S. Chen,
Philemon Brakel, Antonia Bronars, Annie Xie, Sandy Huang, Oliver Groth,
Maria Bauza, Markus Wulfmeier, Nicolas Heess, Dushyant Rao (DeepMind); Aug
2025; <https://arxiv.org/abs/2508.15669>. *Orchestrator-verified from the
full text.*
- Definition: *"a sequence of consecutive states where the ℓ2-norm of the
  change in robot joint positions between consecutive transitions falls
  below a threshold ε for a duration exceeding T timesteps."*
- Causes named: *"pauses preceding difficult maneuvers"* in expert demos
  that policies mirror at rollout, plus *"uncertainty due to data
  scarceness, or action multi-modality in certain parts of the state
  space."*
- Diagnostic that matters: idling states have **significantly *lower*
  average action variance** than non-idling states — the policy is
  **mode-committed**, *"repeatedly predict[ing] the same suboptimal
  actions"*, not oscillating.
- Fraction of failures containing idling: **PAC (Perceiver Actor Critic,
  sim ALOHA) 84.9%; ACT (real DEX-EE connector insertion) 90%; diffusion
  policies 22.3%.** The multimodal generative head reduces idling ~4× but
  does **not** eliminate it — diffusion policies *"can still become stuck
  retrying the same strategy."*
- Their fix is data/objective-side, not architectural: **Pause-Induced
  Perturbations (PIP)** — detect idling at rollout, apply a perturbation
  interpolating toward the initial joint configuration
  (`a_δ = σ·s_joints,t + (1−σ)·s_joints,0`), then preference-based
  imitation learning on the collected trajectories. Gains: **+4.4% average
  absolute** in sim ALOHA (up to +10% on Fruit Bowl); **+15–35% absolute**
  on real connector insertion (+25–30% on grasp success); sustained across
  iterative rounds where baselines plateau.
- On filtering: removing small actions (ℓ2 < 0.0015) and lengthening
  open-loop execution (40 vs 20 steps of a 50-step chunk) cut idling
  failures to **3.5%** — **but** the strategy *"can compromise overall task
  performance"*, because *"small actions often coincide with difficult parts
  of the task requiring precision."*

**(2) Causal — the copycat / latching line.** de Haan et al. 2019, Wen et
al. 2020, Wen et al. 2021, and Swamy et al. 2022 — full details in §3.4.
The precise claim: when the observation stream under-determines the action
and actions are temporally correlated, an off-policy learner minimizes its
training loss by reproducing its own previous action; this is a closed-loop
fixed point and is worst on hold-still frames. Reported fixes:
keyframe/changepoint reweighting, dropping idle frames, pruning the leaking
channel, or moving to on-policy (DAgger-style) supervision.

**(3) Information-theoretic — the imitation gap.** **Bridging the Imitation
Gap by Adaptive Insubordination** (ADVISOR) — Luca Weihs, Unnat Jain, Iou-Jen
Liu, Jordi Salvador, Svetlana Lazebnik, Aniruddha Kembhavi, Alexander
Schwing; NeurIPS 2021; <https://arxiv.org/abs/2007.12173>. When the expert
has privileged information the student lacks, *"this information is
marginalized in the student policy during imitation learning resulting in an
'imitation gap' and, potentially, poor results."* The gap is a property of
the **observation space**, not of the head — matching the teacher's
conditional is *provably* the wrong objective for the student. ADVISOR's own
remedy is an auxiliary actor that judges, per observation, whether an IL or
an RL loss should apply, outperforming pure IL, pure RL, and their
sequential/parallel combinations.

**Corollary from practice:** the standard recipe for privileged-teacher →
partial-observation-student distillation in manipulation is **on-policy
DAgger with a rich sensory student**, not offline BC. E.g. **DextrAH-RGB**
(<https://arxiv.org/abs/2412.01791>) trains a state-based RL teacher then
distills it into an **RGB** student with online DAgger; the same
teacher-student-with-DAgger pattern recurs across depth-image dexterous
manipulation and legged locomotion (Lee et al., *Science Robotics* 2020;
RMA, Kumar et al. 2021; Learning by Cheating, Chen et al., CoRL 2019). The
locomotion cases work because the student's proprioceptive *history* makes
the privileged latent inferable — history helps only when the latent is
actually recoverable from the student's observation stream, which is the
same condition SeqIL formalizes.

### 4.4 MDN-specific evidence

- Mixture density networks are documented to suffer **mode collapse** —
  mixture weights driven arbitrarily close to zero when the component count
  exceeds what the data needs, so the model attains the same loss with fewer
  effective components — plus slow convergence; and GMM heads are reported
  in practice to be *"heavily biased toward specific modes."* Sources
  encountered are secondary/aggregated rather than a single canonical
  robotics ablation (lineage: Bishop, "Mixture Density Networks", 1994;
  recent restatements in <https://arxiv.org/abs/2603.27058> and
  <https://arxiv.org/abs/2505.03296>). **Flagged as lower-confidence.**
  The high-confidence quantitative statements about GMM/MDN-class heads are
  the *comparative* ones: Diffusion Policy vs LSTM-GMM (~47% average
  advantage) and Octo's diffusion-83 / MSE-35 / discrete-18.
- Consequence worth stating plainly: a mixture head's **argmax-component
  execution** is expected, under ambiguity, to commit to the dominant mode
  rather than resolve it — which is a change in *failure signature* (mean
  blending → mode commitment), not an addition of information.

### 4.5 One dissent worth weighing

**Understanding Multimodal Failure in Action-Chunking Behavioral Cloning**
(May 2026) — <https://arxiv.org/abs/2605.22493>. Attributes chunked-BC
failure to policy **parameterization**: KL regularization provably
suppressing action-conditioned information (`I(A;Z|S) ≤ C/β`), and
small-Lipschitz samplers unable to stretch base noise across separated
modes. States that **"mode coverage is necessary but not sufficient"** —
recovering the modes does not deliver rollout success. It does **not** run
the enrich-the-observation experiment, so it cuts against a naive
head-capacity story without testing the observability story.
*[subagent-extracted; recent preprint]*

---

## Synthesis

Read together, the deployed-stack evidence says that **the frontier's answer
to "the policy can't tell these situations apart" has never been a better
action head or a better hand-specified symbol set — it has been more, and
more jointly-optimized, visual conditioning.** No shipped contact-rich stack
(Diffusion Policy, ACT, ALOHA Unleashed, TRI LBM, OpenVLA, Octo, π₀ / π₀.₅)
puts a detector or keypoint reader between pixels and policy; they run 2–6
cameras (wrist views heavily over-represented), and whatever bottleneck
exists — DP's 32-point spatial softmax, LBM's per-camera CLS token — is
*learned against the control objective* and *finetuned*, never a fixed set
of hand-picked class channels. The keypoint-input papers that do work
(P3-PO, Point Policy) win on OOD generalization for quasi-static picks with
many geometry-covering points tracked continuously by a temporal tracker,
and both name upstream-perception failure under occlusion and lost scene
context as their limits — which is the same failure a class-conditioned
detector trained on end-states and read per-frame mid-episode would exhibit,
only worse. Meanwhile the head literature draws a clean line: a multimodal
head buys a lot when observability is poor and data diverse (Octo: diffusion
83 / MSE 35 / discrete 18) and essentially nothing once conditioning is rich
(OpenVLA-OFT: L1 95.3 ≈ diffusion 95.4), and the one paper that measured
freezing directly found diffusion cuts idling from ~85% to 22% of failures
but never removes it, with idling states showing *lower* action variance —
mode commitment, exactly the wandering→freezing flip. Three independent
lines (idling, copycat/latching, imitation gap) converge on the same
statement: when the observation under-determines the mode, the head is
estimating a genuinely-spread conditional, and the levers that work are on
the *conditioning*, the *data weighting* (keyframe/changepoint upweighting),
or the *objective* (on-policy correction) — not the output distribution
family. **The single most load-bearing citation for the conditioning reading
is Patch Policy** (Zhou, Cui, Langford, Tan, LeCun, Pinto, arXiv
<https://arxiv.org/abs/2607.18236>, 20 Jul 2026): with the vision encoder
held *frozen* and only a small head trained — our exact configuration —
going from dense patch tokens to a global-pooled / CLS summary costs **40%
relative** performance, and the dense-token policy beats a fully finetuned
OpenVLA-OFT by 18% at 0.7% of the parameters, including on a 2 mm-tolerance
real cable insertion. Because that is a one-week-old preprint from a single
group, the peer-reviewed anchor for the same claim is **DINO-WM** (Zhou,
Pan, LeCun, Pinto, <https://arxiv.org/abs/2411.04983>), verified directly:
frozen DINOv2 throughout, and swapping only the *read* of those frozen
features gives Push-T **0.90 (patch) vs 0.44 (CLS)** and Wall **0.96 vs
0.58**, with the paper's own conclusion that *"world models that encode
observations as a single latent vector show a significant drop in
performance."* The important caveat from PRISM
(<https://arxiv.org/abs/2606.15232>) is that "dense" is not self-executing:
flattening a token grid into an MLP scored **worse** (70.7%) than a 64-d
spatial softmax (90.0%) — the gain requires a head that can *attend* over
the tokens, which is what every deployed stack's transformer does and what a
flat concatenation does not.

---

## Verification ledger

**Fetched and read directly by the orchestrator (primary full text or
abstract as noted):** ACT (ar5iv full text), Diffusion Policy (ar5iv + HTML
v5 full text), OpenVLA (HTML v3 full text), TRI LBM (HTML v1 full text, two
passes), π₀ (HTML v1), π₀.₅ (HTML v1), ALOHA Unleashed (HTML v1), Octo (HTML
v2), RT-1 (ar5iv), OpenVLA-OFT (HTML v1), FMB (ar5iv), Transporter Networks
(ar5iv), Sequence Model Imitation Learning with Unobserved Contexts (ar5iv),
Exploiting Policy Idling (HTML v1), VQ-BeT (HTML v1), P3-PO (HTML), Point
Policy (abstract), Object-Centric Representations Improve Policy
Generalization (abstract), DINO-WM (HTML v2 full text — quote, frozen
statement, and Table 2 all verified), Patch Policy (**abstract only** —
title, authors, date, the 40%-relative and 18%-over-OFT claims verified;
the patch-count sweep, pooled/CLS/patch split, cable-insertion numbers, and
backbone ranking are **subagent-extracted from full text and unverified**).

**Subagent-extracted, not independently verified by the orchestrator:** all
of §2.1 except the framing (R3M, MVP, VC-1/CortexBench, Hansen et al.,
Dasari et al., encoder-transfer preprint), AFA, PRISM, Theia, Lossless
Adaptation, Convolution Injector, V-JEPA 2 / V-JEPA 2-AC, Delta-JEPA,
value-guided JEPA planning, PEAfowl, Imagination at Inference, robomimic
numbers (wrist-camera deltas, BC-RNN gaps, sequence-length sweep,
proprioception regression), the `m = 0.01` ACT repo constant and LeRobot
defaults, RTC, Training-Time RTC, BID, A2C2, Streaming Flow Policy,
Consistency Policy, Mixture of Horizons, entropy-triggered adaptive
chunking, causal confusion, copycat agents, keyframe-focused imitation, and
the 2605.22493 dissent.

**Explicitly flagged as low-confidence or unresolved:** whether RT-1's
EfficientNet is frozen; Gemini Robotics 1.5's full observation spec (PDF
exceeded fetch limits, HTML unreachable); MVP's per-task margins; the
aggregated "state inputs underperform pixels in contact-rich tasks" claim
(no primary source isolated); MDN mode-collapse citations (secondary
sources); several 2026 preprints with low citation profile (2601.17885,
2606.14153, 2606.15232, 2606.31232, 2601.00844, 2605.22493, 2603.27058).
