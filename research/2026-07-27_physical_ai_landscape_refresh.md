# Physical AI landscape refresh — 2026-07-27

**Date:** 2026-07-27
**Scope:** Online landscape sweep: Skild AI / Field AI / Walden Robotics
updates and corrections, the 2025–26 frontier world-model landscape,
world-model-verified execution, language-to-goal parsing with calibrated
refusal, and small-N robot-evaluation methodology — commissioned to refresh
`PHYSICAL_AI_THESES.md` and steer the toy-jepa project's remaining phases.

**Method / reliability note.** All findings below are from live web search
and page fetches on 2026-07-27. Quantitative figures and "verbatim" quotes
were extracted by the fetch tool's summarizing model from the source page or
PDF; passages marked *verbatim* are believed exact but **should be
spot-checked against the source before being cited in any writeup**. Items
I could not confirm from a primary source are explicitly flagged
UNCONFIRMED or marked as secondary citations.

---

## Orchestrator summary (bottom line)

Three papers published in the three weeks before this sweep land squarely
on our thesis and shift the relative value of our remaining phases.
World-model-*verified* execution has become a named subfield: EV-WM
(15 Jun 2026) independently reinvented predicate-grounded verification of
latent rollouts and reports **no** false-accept rates; an RSS-2026-workshop
paper (8 Jul) argues world-model verdicts are inadmissible as safety
evidence until certified and shows visual-fidelity metrics anti-correlate
with action-following robustness; and a companion diagnosis (7 Jul) shows
DreamerV3's imagined rollouts are kinematic-not-dynamic, off real physics by
two orders of magnitude, and *flat* across the exact regime boundary where
the policy collapses. Our stack already holds what all three lack — a
measured, calibrated, 0-phantom accounting of when the world model's verdict
is trustworthy — and our F3 factoring (analytic kinematics + WM confined to
free dynamics and release/settle) was independently validated by the
kinematic-vs-dynamic paper. Meanwhile F5's technical core has been
commoditized (grammar-constrained decoding is now default vLLM/SGLang
infrastructure) and F6's plain generative-vs-latent question is partly
pre-answered, so the recommendation is: retrofit the cheap evaluation-
statistics upgrades first, accept F4 executor-bounded, then prioritize an
**F6 reframed as certification** (same suites, same honesty instruments,
report phantom/honest-decline rates and an admissibility level for both
substrates) over F5, and skip a cross-morphology arc entirely — Skild owns
that ground.

---

## 1. COMPANY UPDATES (through 2026-07-27)

### 1.1 Skild AI

#### Claims from our brief — verdicts

**"Fine-tune-then-distill deployment" — CONFIRMED verbatim.**
Skild's own post states: *"Trained on diverse data, tasks and hardware, our
omni-bodied brain is fine-tuned and distilled to meet deployment needs."*
The same post confirms the hierarchical split: *"(1) a low-frequency
high-level manipulation and navigation action policy which provides inputs
to a (2) high-frequency low-level action policy."* The low-level policy
translates high-level commands into joint angles and motor torques.
Source: [Building the general-purpose robotic brain](https://www.skild.ai/blogs/building-the-general-purpose-robotic-brain),
2025-07-29.

The March 2026 partnership post adds the post-training mechanics:
*"For any new industrial task, the base Skild Brain model, which is an
end-to-end neural network, will be finetuned with a small amount of task
data in a process called post-training."*
Source: [The Reindustrial Revolution](https://www.skild.ai/blogs/reindustrial-revolution),
2026-03-19.

Context from the general robot-learning literature (not Skild-specific):
distillation transfers knowledge from teacher policies with *privileged
information* to student policies operating under partial observation — which
is the RMA-lineage reading our thesis doc already carries.

**"Three data pillars" — NOW OUTDATED; it is four as of January 2026.**
The Series C post enumerates four sources in two stages:

| Stage | Pillar | Skild's phrasing |
|---|---|---|
| Pretraining | 1. Large-scale simulation | "trillions of synthetic experiences" |
| Pretraining | 2. Internet human video | "billions of human action videos" |
| Post-training | 3. Teleoperation | maps "images and proprioception to a sequence of joint torques" |
| Post-training | 4. **Real-world deployments** | security, construction, delivery, data centers, warehouses, factory assembly |

Source: [Announcing Series C](https://www.skild.ai/blogs/series-c),
2026-01-14. The July 2025 post named only three (sim + internet video for
pretraining → "targeted real-world data to deliver working solutions").

**Recommendation for `PHYSICAL_AI_THESES.md`:** update to four pillars and
note that the fourth is a *deployment flywheel* — a materially different
claim from "targeted real-world data," because it makes commercial
deployment itself the data source.

**LocoFormer is published, not a preprint.**
Min Liu, Deepak Pathak, Ananye Agarwal, *"LocoFormer: Generalist Locomotion
via Long-context Adaptation,"* **CoRL 2025, PMLR v305, pp. 532–546**.
- Proceedings: https://proceedings.mlr.press/v305/liu25a.html
- arXiv: 2509.23745 — https://www.alphaxiv.org/overview/2509.23745v1
- Project site: https://generalist-locomotion.github.io/
- OpenReview: https://openreview.net/forum?id=VqmAvBkFhw (behind a bot
  check; could not read decision/award status)

Abstract (verbatim fragment): *"Humans and animals exhibit flexible
locomotion strategies, such as learning to walk within minutes, and
efficient adaptation to changes in morphology. In contrast, modern
locomotion controllers are manually tuned for specific embodiments. In this
paper, we present LocoFormer, a generalist policy that can control
previously unseen legged and wheeled robots, even without precise knowledge
of their kinematics."*

Two claimed enablers:
1. Massive-scale RL on **procedurally generated** robots with aggressive
   domain randomization.
2. **Context extended by orders of magnitude, spanning episode
   boundaries** — in contrast to prior policies that are "myopic with short
   context lengths." This yields few-shot *multi-episodic* adaptation:
   LocoFormer uses suboptimal initial rollouts to improve in subsequent
   ones.

Demonstrated: zero-shot transfer to unseen legged *and wheeled* bodies,
including bodily changes from damaged limbs; robust control under large
disturbances such as added weight and motor failures.

**UNCONFIRMED — the "Best Paper Nominations" claim.** PMLR v305 shows no
award or nomination note on the LocoFormer entry, and OpenReview was
unreadable. Skild's marketing language ("a research breakthrough that
gathered Best Paper Nominations in top robotics conferences," per Series C
coverage) **cannot be verified as attaching to LocoFramework specifically**.
Treat as unconfirmed company marketing until the OpenReview decision page or
a CoRL award list is read directly.

#### New since our brief

| Date | Item |
|---|---|
| 2024-07-09 | Series A, $300M announced. |
| 2025-01 | Series B ~$500M, led by Amazon / NVIDIA / SoftBank / Samsung (per technical.ly). |
| 2025-07-29 | Skild Brain publicly announced — hierarchical unified robotics foundation model, vision + proprioception inputs. |
| 2025-08-06 | Blog: "One Model, Any Scenario: End-to-end Locomotion from Vision". |
| 2025-09-24 | Blog: "The case for an omni-bodied robot brain". |
| **2026-01-12** | Blog: "Learning by watching human videos" — **the most recent technical/research post; nothing since.** |
| **2026-01-14** | **$1.4B Series C at >$14B valuation.** SoftBank-led; NVentures (NVIDIA), Macquarie Capital, Bezos Expeditions, Disruptive, 1789 Capital; Lightspeed / Felicis / Coatue / Sequoia doubled down; strategics Samsung, LG, Schneider, CommonSpirit, Salesforce Ventures. Total >$2B across three rounds in 18 months. Revenue "**zero to about $30M in just a few months in 2025**." |
| 2026-02-19 | Blog: "Skild AI Expands Global Footprint To Bengaluru". |
| **2026-03-19** | **ABB Robotics + Universal Robots + MiR + NVIDIA partnerships** — Skild Brain to be integrated into partner robot portfolios; explicitly framed (per Reuters-derived coverage) as increasing training-data volume by embedding the software into partner robots. Uses NVIDIA Isaac Lab, Isaac Sim, and Cosmos for synthetic data. |
| **2026-04-15** | **Acquired Zebra Technologies' robotics business (formerly Fetch Robotics).** Stated goal: "the first organization that can provide a full end-to-end automation solution for warehouses: humanoids for pick-place, robotic dogs for inspection, robotic arms for packing, AMRs for material movement and an orchestration layer to control them all." |
| **2026-06-01** | Founding member of the **NVIDIA Cosmos Coalition** (with Agile Robots, Black Forest Labs, Generalist, LTX, Runway). |
| **2026-06-08** | **VinDynamics MoU** — embodied AI research, robot manipulation, sim-to-real, edge AI deployment, humanoid validation. |

Sources: [BusinessWire Series C](https://www.businesswire.com/news/home/20260114335623/en/Skild-AI-Raises-$1.4B-Now-Valued-Over-$14B);
[TechCrunch 2026-01-14](https://techcrunch.com/2026/01/14/robotic-software-maker-skild-ai-hits-14b-valuation/);
[Skild blog index](https://www.skild.ai/blogs);
[Robot Report — Zebra/Fetch](https://www.therobotreport.com/skild-acquires-fetch-robotics-assets-from-zebra-automation/);
[Skild — Zebra post](https://www.skild.ai/blogs/skild-zebra);
[NVIDIA Cosmos 3 launch](https://nvidianews.nvidia.com/news/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai);
[VinDynamics MoU, 2026-06-08](https://vir.com.vn/vindynamics-and-skild-ai-sign-mou-to-advance-humanoid-robotics-and-embodied-ai-154303.html);
[NVIDIA case study](https://www.nvidia.com/en-us/case-studies/skild-ai/).

#### Additional technical/positioning details worth carrying

- **Omni-bodied claim:** "can control any robot without prior knowledge of
  its body form, including quadrupeds, humanoids, tabletop arms, and mobile
  manipulators."
- **Task breadth claim:** "household chores like cleaning, loading a
  dishwasher, making an egg" through to "navigating slippery terrain."
- **Safety framing:** applies "low force" and is "highly adaptive to human
  interactions."
- **Pathak's differentiator:** the model targets everyday tasks requiring
  "vision and reasoning about contact dynamics," distinguishing it from
  systems focused on "free-space actions" like dancing.
- **In-context memory:** "In-context memory allows for long-horizon task
  execution spanning several minutes" (assembly demo); recovery from
  disturbances "without explicit hand-coding."
- **Deployment posture:** "For all testing, Skild deployed the robot in
  each new environment without any prior planning or mapping" — single
  network walks flat ground, climbs stairs, steps over obstacles with no
  planning/mapping/behavior switching.

#### Skepticism to carry

[technical.ly](https://technical.ly/entrepreneurship/skild-brain-unveiled-ai-human-robot/)
notes that against ~$814M+ reported raised (PitchBook), only "just over $1
million" appears in SEC Form D filings under the Skild name; HQ
categorization is inconsistent (Pittsburgh claimed, counted as generic
"Pennsylvania" in a VC monitoring report, SF office opened); and Skild "did
not immediately return" requests to clarify near-term commercial deployment
strategy. Grokipedia has a Skild Brain page — **not a reliable source, do
not cite.**

---

### 1.2 Field AI — the significant correction

#### GrndCtrl, full details

**Citation:** Haoyang He, Jay Patrikar, Dong-Ki Kim, Max Smith, Daniel
McGann, **Ali-akbar Agha-mohammadi**, **Shayegan Omidshafiei**, Sebastian
Scherer. *"GrndCtrl: Grounding World Models via Self-Supervised Reward
Alignment."* arXiv:2512.01952 — **v1 2025-12-01, v2 2026-02-07.**
https://arxiv.org/abs/2512.01952

**Affiliations: Carnegie Mellon University (He, Scherer) + FieldAI
(remainder).** Note: **no "FAIRI" designation appears on the paper itself** —
the institute branding is a website construct, not a paper affiliation.

**Abstract (verbatim, full):**

> "Recent advances in video world modeling have enabled large-scale
> generative models to simulate embodied environments with high visual
> fidelity, providing strong priors for prediction, planning, and control.
> Yet, despite their realism, these models often lack geometric grounding,
> limiting their use in navigation tasks that require spatial coherence and
> stability. We introduce Reinforcement Learning with World Grounding
> (RLWG), a self-supervised post-training framework that aligns pretrained
> world models with a physically verifiable structure through geometric and
> perceptual rewards. Analogous to reinforcement learning from verifiable
> feedback (RLVR) in language models, RLWG can use multiple rewards that
> measure pose cycle-consistency, depth reprojection, and temporal
> coherence. We instantiate this framework with GrndCtrl, a reward-aligned
> adaptation method based on Group Relative Policy Optimization (GRPO),
> yielding world models that maintain stable trajectories, consistent
> geometry, and reliable rollouts for embodied navigation. Like
> post-training alignment in large language models, GrndCtrl leverages
> verifiable rewards to bridge generative pretraining and grounded
> behavior, achieving superior spatial coherence and navigation stability
> over supervised fine-tuning in outdoor environments."

**Method specifics:**

- **Base model = NVIDIA `Cosmos-Predict2-2B-Video2World`** — a diffusion
  model with latent VAE backbone and temporal attention. SFT'd for 20k
  steps on three navigation datasets before RL.
- **Four verifiable rewards:**
  1. **Translation reward** — Euclidean deviation between predicted and
     evaluator-estimated camera translation (penalizes trajectory drift).
  2. **Rotation reward** — axis-angle cumulative error between predicted
     and estimated rotations.
  3. **Depth Temporal Reprojection (DTRI)** — depth inlier ratio from
     **MapAnything** evaluations, as a verifiable geometric reward.
  4. **Video quality** — VideoAlign visual + motion quality at equal
     weights (0.5 / 0.5).
- **GRPO setup:** G = 8 stochastic rollouts per context, generated by
  diffusion with controlled noise injection (η). Per-step likelihood ratios
  computed over **the first 60% of diffusion timesteps** for numerical
  stability. Advantages normalized within each rollout group; clipped
  surrogate objective.
- **Datasets (2k sequences each):** **CODa** (campus wheeled-robot
  navigation), **SCAND** (social navigation, robots + quadrupeds),
  **CityWalk** (egocentric urban walking from YouTube).
- **Three evaluation regimes: Seen (in-distribution) / Counterfactual
  (inverted actions) / Unseen (novel scenes and actions).** The
  counterfactual regime is effectively an action-following-robustness test.

**Results:**

| Metric | Seen | Counterfactual | Unseen |
|---|---|---|---|
| CODa translation error reduction (full reward set) | −31% | −43% | −45% |
| CODa rotation error reduction | −28% | −8% | −11% |
| CityWalk translation error reduction vs. SFT baseline | — | **−64%** | — |

Table 2 (mean ± std): translation error **73.2 ± 243.7 m → 18.4 ± 68.1 m**
after 200 GRPO iterations.

**Stated limitations:** GrndCtrl requires "sufficient reward variance across
stochastic rollouts" for stability; lacks pixel-level supervision (may
accumulate visual noise); no adaptive weighting schemes explored for the
multi-objective rewards; limited to moderate training budgets.

#### What this means for our thesis doc

**This partially contradicts our framing of Field AI as "belief-space,
uncertainty-first, non-generative."** Their flagship 2026 publication is
*post-training a 2B generative diffusion video world model* (NVIDIA Cosmos)
with verifiable geometric rewards. The method is closer in spirit to the
Cosmos/Genie generative camp than to a latent belief model, and the
"verifiable reward" framing is explicitly borrowed from RLVR in LLMs.

**Suggested rewrite:** Field AI's *public research posture* in 2026 is
"generative world model + verifiable-reward geometric grounding," with the
belief/risk machinery kept proprietary. The NeBula/FIRM lineage claim
remains well-supported by their publication list, but should no longer be
presented as excluding generative video WMs.

#### Belief World Model — confirmed but thin

fieldai.com homepage (fetched 2026-07-27): Field Foundation Models™ (FFMs)
are *"a new class of risk-aware robotics AI built around a Belief World
Model (BWM)"*; the BWM is *"the predictive engine that reasons under
uncertainty,"* enabling reliable operation "even in the presence of
unexpected events."

Named components on the site: **EDGE™** (General-Purpose Robot Brain) and
**Belief World Model (BWM)**. Three headline pillars:
**ON-EDGE AUTONOMY / RISK-AWARE WORLD MODELING / PROVEN GLOBAL
DEPLOYMENT.**

**Note: `fieldai.com/technology` now returns HTTP 404** — the "four pillars"
page our brief cited is gone. If the brief quotes it, mark the quote as
from a now-removed page.

#### "Risk layer filters candidate actions by modeled uncertainty" — UNCONFIRMED

No Field AI primary source describes an action-filtering risk layer. The
site describes "risk-aware world modeling" but not a filtering mechanism.
Ali Agha, [IEEE Spectrum, 2024-04-30](https://spectrum.ieee.org/autonomy-unstructured-field-ai):

> "We look at AI quite differently from what's mainstream. We do very heavy
> probabilistic modeling."

and, decisively:

> "Much more technical detail would get into Field AI's IP."

That article also notes FFMs let robots understand "how to move in the
world, rather than just where to move," and that "real-time world modeling
becomes a by-product of Field AI's robots operating in the world rather
than a prerequisite for that operation." It does **not** discuss
risk-awareness mechanics, uncertainty quantification, or action filtering.

**Mark the risk-layer claim as OUR HYPOTHESIS**, supported only
circumstantially by the FAIRI-lineage publication list.

#### "Dynamics Foundation Model" — NO PUBLIC TRACE FOUND

Not on fieldai.com, not on the FAIRI publication page, no arXiv hit under
Field AI authorship. Either renamed, unannounced, or a mis-attribution in
our brief. **Flag as unverified.**

#### FAIRI publication page — what is actually listed

[fieldai.com/fairi](https://www.fieldai.com/fairi) claims "hundreds of
impactful publications" and that FieldAI "pioneered advancements in the
science of risk- and uncertainty-aware foundation models." Selected entries
(venue/DOI metadata is **not** provided on the landing page; 50+ more from
2023 and earlier):

| Title | Date | Authors (selected) |
|---|---|---|
| NeBula: TEAM CoSTAR's Robotic Autonomy Solution that Won Phase II of DARPA Subterranean Challenge | n/a | Ali Agha, Kyohei Otsu, Benjamin Morrell, et al. |
| Quest for Robotic Autonomy in Challenging Environments | n/a | Ali Agha, Kyohei Otsu, Benjamin Morrell, et al. |
| Toward General-Purpose Robots via Foundation Models: A Survey and Meta-Analysis | n/a | Yafei Hu, Quanting Xie, Vidhi Jain, et al. |
| Collision Avoidance Verification of Multiagent Systems With Learned Policies | 2024 | Zihao Dong, Shayegan Omidshafiei, Michael Everett |
| Low Frequency Sampling in Model Predictive Path Integral Control | 2024 | Bogdan Vlahov, Jason Gibson, David Fan, et al. |
| **Risk-aware Meta-level Decision Making for Exploration Under Uncertainty** | 2024 | Joshua Ott, Sung-Kyun Kim, Amanda Bouman, et al. |
| SayComply: Grounding Field Robotic Tasks in Operational Compliance | 2024 | Muhammad Fadhil Ginting, et al. |
| SEEK: Semantic Reasoning for Object Goal Navigation | 2024 | Muhammad Fadhil Ginting, Sung-Kyun Kim, et al. |
| **Semantic Belief Behavior Graph** | 2024 | Muhammad Fadhil Ginting, David Fan, et al. |

The three bolded/risk-relevant entries are the best available circumstantial
support for the risk-layer hypothesis. **No 2026 FAIRI publication other
than GrndCtrl was located.**

#### Field AI business news

- **$405M raised across two oversubscribed rounds at a $2B valuation**
  (Series D completed 2025-08-20). Investors: Bezos Expeditions, NVentures
  (NVIDIA), Khosla Ventures, Intel Capital, Canaan Partners, Prysm Capital,
  Temasek, BHP Ventures, Emerson Collective; returning Gates Frontier and
  Samsung. Founded 2023 by **Ali Agha** (~decade at NASA JPL); based in
  Irvine, CA.
  Sources: [FieldAI news release](https://www.fieldai.com/news/fieldai-announces-over-400m-in-funds-raised-to-advance-embodied-ai-at-scale);
  [CNBC 2025-08-20](https://www.cnbc.com/2025/08/20/gates-nvidia-fieldai-robotics.html);
  [Robot Report — "physics first"](https://www.therobotreport.com/fieldai-raises-405m-scales-physics-first-foundation-models-robots/).
- **Shayegan Omidshafiei** leads FieldAI's AI and Science efforts (LinkedIn).
- FieldAI is the **inaugural corporate tenant at CMU's Robotics Innovation
  Center**. A separate entity **fieldaifederal.com** exists.
- Robots deployed "in daily operations at numerous customer sites
  worldwide... from Japan to Europe to the U.S." across construction,
  energy, manufacturing, urban delivery, inspection.

2026 news items from [fieldai.com/news](https://www.fieldai.com/news):

| Date | Item |
|---|---|
| 2026-02-06 | Business blog: How FieldAI and Boston Dynamics Made Robot Autonomy Practical on Construction Sites |
| 2026-02-23 | Certis strategic partnership — autonomous robotics for security operations |
| **2026-03-12** | **Boston Dynamics + FieldAI partnership** — robots into uncharted and dynamic environments |
| 2026-03-16 | Press release: FieldAI Accelerates Industrial Customers' Adoption of AI in Collaboration with NVIDIA |
| 2026-03-16 | Tech blog: FieldAI and NVIDIA Omniverse: Building the Next Generation of Industrial AI |
| 2026-04-02 | Business blog: Bringing General-Purpose Robots to Every Construction Site — Big-D Construction expansion |
| **2026-06-02** | **Ouster partnership** — Rev8 native-color digital lidar integrated into FieldAI's general-purpose mobile robots, for unmapped GPS-denied industrial environments with no pre-planned routes or added infrastructure. Target sectors named: construction, mining, energy, manufacturing, security, government. ([Ouster/FieldAI coverage](https://letsdatascience.com/news/ouster-and-fieldai-partner-for-robot-navigation-80ccb55a)) |

**No news items on fieldai.com after 2026-04-02** (the Ouster item surfaced
via third-party coverage).

---

### 1.3 Walden Robotics — all three of our claims confirmed

#### Claims from our brief — verdicts

**"$300M at $1.1B" — CONFIRMED (2026-07-15).**
Seed round co-led by **Toyota** (Toyota Motor Corp, Toyota Invention
Partners, Toyota Ventures) and **Deviation Capital**, at a **$1.1B**
valuation. Additional investors: **NVIDIA, Boeing, AE Ventures, Samsung
Ventures, Prologis Ventures, CoreWeave Ventures, Calibrate Ventures, Colle
Capital, Shine Capital, NextView Ventures, Squarepoint Capital, One Madison
Group, KAS Venture Partners, Menlo Ventures.**
Sources: [BusinessWire](https://www.businesswire.com/news/home/20260715089377/en/Walden-Robotics-Launches-with-$300-Million-to-Put-General-Purpose-Robots-to-Work-Today);
[Walden's own release](https://www.waldenrobotics.com/news/walden-robotics-launches-from-stealth);
[Bloomberg](https://www.bloomberg.com/news/articles/2026-07-15/toyota-backed-robotics-startup-walden-launches-with-1-1-billion-valuation);
[Boston Globe](https://www.bostonglobe.com/2026/07/15/business/walden-robotics-cambridge-toyota-humanoid/);
[The Robot Report](https://www.therobotreport.com/walden-robotics-launches-1-1b-valuation-general-purpose-robots/).

**"Robots in a Toyota plant since February 2026" — CONFIRMED.**
Spun out of TRI in **January 2026**; began customer work immediately. Since
**February 2026**, robots doing "useful work in production at a Toyota plant
in North America," "moving from first pilot to real work in under two
months." Tasks named across sources: **machine tending, tool setting, parts
kitting, assembly**, plus car-part transportation, machinery cleaning, and
parts preparation. One unit reportedly working **eight-hour shifts**
alongside people ([The Conveyor](https://www.theconveyor.co/p/walden-robotics-300m-humanoid-launch)).

**"No legs for certification" — CONFIRMED, and now properly sourced.**
Hardware: **humanoid torso with two arms and a head fitted with two
eye-like sensors, on a wheeled (or fixed) base rather than legs.** The
Robot Report states the semi-humanoid form was chosen because it *"makes it
easier to certify for safety in factories."* Coverage reasoning: the
manufacturing industry has approved safety standards for rolling machines
but not yet for walking robots; wheels let the company move fast and stay
productive in factories today while walking humanoids remain in a
regulatory gray zone.
[TNW headlines it "launches with $300M, and no legs"](https://thenextweb.com/news/walden-robotics-300-million-toyota-humanoid).

**Note:** Walden's own press release and "Why Walden" post provide **no**
hardware or certification detail — the morphology/certification facts come
entirely from press coverage. Cite The Robot Report / TNW, not
waldenrobotics.com, for those.

#### New detail worth adding: teleop fallback is part of the product

Walden's own ["Why Walden"](https://www.waldenrobotics.com/news/why-walden)
post: the deployment approach combines *"powerful autonomy combined with a
human available for remote assistance, providing a fully-capable robot
immediately upon deployment."* This is a deployed-honesty mechanism
structurally analogous to our refusal path — worth noting in the thesis doc
as the commercial form of "decline rather than fabricate."

That post also names the full research lineage the team helped create:
**Diffusion Policy, Universal Manipulation Interface (UMI), Large Behavior
Models, OpenVLA,** and **Drake** (open-source simulator). It closes with a
promise to *"share more technical details soon"* — **nothing published as
of 2026-07-27.**

#### Leadership and framing

**Dr. Russ Tedrake** — co-founder and CEO; MIT professor (Toyota Professor
of EECS, Aero/Astro, MechE); former SVP of Large Behavior Models / VP of
Robotics Research at TRI. Co-founders from TRI, MIT, Stanford, Amazon.
Cambridge, MA (one of the Boston area's largest-ever robotics deals).

Tedrake quotes (The Robot Report):
> "Core advances in physical AI, and all of the excitement and attention
> surrounding it, has made disruptive change possible."

> "We are building the 'full stack' — hardware, software, AI, plus the
> application layer. We are super focused on deploying into real production
> environments."

Technical framing in press: LBMs "learn physical actions by connecting
sensor inputs and natural language instructions with robot behavior,"
combined with Diffusion Policy for "complex, multi-step skills by learning
from human demonstrations." Deployment model: "Instead of programming every
task, workers demonstrate a job and the robot learns to perform similar
ones."

#### TRI LBM report follow-ups — status

**There is no LBM 2.0 / second LBM report.** The primary methodology paper
remains:

**"A Careful Examination of Large Behavior Models for Multitask Dexterous
Manipulation,"** arXiv:2507.05331 (2025).
- https://arxiv.org/abs/2507.05331
- HTML: https://arxiv.org/html/2507.05331v1
- Project site: https://toyotaresearchinstitute.github.io/lbm1/
- Simulation benchmark open-sourced: **49 tasks** at
  https://github.com/ToyotaResearchInstitute/lbm_eval
- Community reimplementation: https://github.com/lucidrains/TRI-LBM

Headline: diffusion-based LBMs trained on ~**1,700 hours** of robot data;
**1,800 real-world** + **>47,000 simulation** rollouts; 4,200 rollouts
across 29 tasks for the pretrained models. Finding: LBMs deliver consistent
improvements over from-scratch policies and learn new tasks with **3–5×
less data** (reported elsewhere as "up to 80 percent less data") in settings
requiring environmental robustness. Co-led by **Scott Kuindersma and Russ
Tedrake**.

**However — the statistics half of LBM has two direct successors, both
TRI-co-authored, both re-analyzing "LBM 1.0" data.** See §4: **STEP**
(arXiv 2503.10966) and **N-SCORE** (arXiv 2603.13616). Our brief should
treat these, not the 2507.05331 appendix, as the current state of the art
in Walden-lineage evaluation methodology.

Related TRI/LBM context: Boston Dynamics + TRI demonstrated an LBM
controlling the **Atlas** humanoid for long task sequences without
hand-coded instructions (Aug 2025). TRI has publicly targeted **1,000+
tasks by 2026** (secondary reporting; unverified against a TRI primary
source).
Sources: [TRI — pretrained LBMs accelerate robot learning](https://www.tri.global/news/tri-pretrained-large-behavior-models-accelerate-robot-learning);
[TRI LBM program page](https://www.tri.global/our-work/large-behavior-models);
[TRI/Boston Dynamics Atlas](https://www.tri.global/news/ai-powered-robot-boston-dynamics-and-toyota-research-institute-takes-key-step-towards-general).

---

## 2. FRONTIER WORLD-MODEL LANDSCAPE (2025 → July 2026)

### 2.1 V-JEPA 2 / V-JEPA 2-AC and the 2.1 upgrade

**V-JEPA 2** — arXiv:2506.09985, *"V-JEPA 2: Self-Supervised Video Models
Enable Understanding, Prediction and Planning."*
https://arxiv.org/abs/2506.09985 · HTML https://arxiv.org/html/2506.09985v1
· code https://github.com/facebookresearch/vjepa2 ·
[Meta blog](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/).

**V-JEPA 2-AC** is the action-conditioned post-trained variant: a
**300M-parameter transformer with block-causal attention**, trained on as
little as **62 hours of unlabeled interaction data from Droid**, then used
to plan on a Franka arm from a **monocular RGB camera, zero-shot in a new
environment**, with no environment-specific data collection, task-specific
training, or calibration.

**Limitations, quoted from the paper's own §4.3** — these read like a
description of our own open items:

1. **Camera-pose sensitivity.** The model must *"implicitly infer the action
   coordinate axis from the monocular RGB camera input"* without
   calibration; the authors *"manually tried different camera positions
   before settling on one that worked well."*
2. **Long-horizon drift.** *"Autoregressive prediction suffers from error
   accumulation: the accuracy of the representation-space predictions
   decreases with longer autoregressive rollouts."*
3. **Goal specification.** The approach *"assumes that we have access to
   visual goals"* rather than language specifications — acknowledged as
   less natural for real deployment.

**Reported success rates (Table 2, two independent labs):**

| Task | Lab 1 | Lab 2 |
|---|---|---|
| Reach | 100% | 100% |
| Grasp — cup / box | 70% / **30%** | 60% / **20%** |
| Reach with object — cup / box | 90% / 80% | 60% / 80% |
| Pick-and-place — cup / box | 80% / 80% | 80% / 50% |

**Planning cost (Table 3):** **16 s per action vs. Cosmos's 4 minutes** —
reported elsewhere as 16× or ~30× faster depending on the comparison, with
equal or superior success rates on Grasp and Pick-and-Place. Aggregate
figure widely quoted: **65–80% pick-and-place success** on novel objects in
novel environments, planning in a 1024-d latent space.

**V-JEPA 2.1** — arXiv:2603.14482, *"V-JEPA 2.1: Unlocking Dense Features
in Video Self-Supervised Learning,"* released **2026-03-15/16**.
https://arxiv.org/abs/2603.14482 ·
https://huggingface.co/papers/2603.14482

Three innovations:
1. **Dense predictive loss** — a masking-based objective in which *both*
   visible and masked tokens contribute to the training signal, encouraging
   explicit spatial and temporal grounding.
2. **Deep self-supervision** — the loss applied hierarchically at multiple
   intermediate encoder layers, letting local spatial information flow into
   the final layers.
3. **Modality-specific tokenizers.**

Sizes: ViT-base 80M, ViT-large 300M, ViT-giant 1B, ViT-gigantic 2B.
Results: **7.71 mAP** on Ego4D short-term object-interaction anticipation;
**40.8 Recall@5** on EPIC-KITCHENS high-level action anticipation; and
**+20% real-robot grasping success over V-JEPA 2.**
Commentary: [TechTalks 2026-03-23](https://bdtechtalks.com/2026/03/23/v-jepa-2-1/).

#### Load-bearing caution for our stack: the Poisson Labs robustness study

["Where V-JEPA 2.1's Dense Features Hold Up (and Where They Don't)"](https://poissonlabs.ai/research/vjepa-2-1-robustness/),
**2026-05-06.** Pre-registered study across all four model sizes
(80M–2B), **322 perturbation conditions** on Something-Something-V2 and
DAVIS.

**Where features hold up:** under frame drops and occlusion, features remain
predictive of downstream task failure (**r ≈ +0.35 to +0.37**);
temporal-gradient consistency is maintained.

**Where they fail:**
- **Image-noise robustness:** Gaussian noise, motion blur, and low-light
  corruption show **near-zero correlation with task degradation
  (r ≈ −0.06 to +0.09)** — features drift substantially *without predicting
  functional failure.*
- **No reflection invariance:** horizontal flips disrupt representations as
  severely as reverse playback (M2 ≈ 0.91).
- **Non-monotonic scaling:** the **300M variant outperforms the 2B** on
  several perturbations; the 2B is *less* robust on Gaussian noise, motion
  blur, and low light.

**Their stated deployment implications for frozen-JEPA-feature
manipulation:** temporal-consistency metrics are unreliable predictors of
performance under image noise; fine-grained readouts require explicit
robustness testing on task-specific corruptions rather than assuming
architectural claims transfer; orientation rectification is necessary where
camera pose varies.

**Direct relevance to us:** latent-distance health metrics on our frozen
encoder are *not* a valid proxy for keypoint-readout reliability under
photometric shift, and our fine detector's per-class accuracy should be
re-read under a photometric perturbation sweep before it is trusted as a
verification instrument.

### 2.2 Genie 3 / DeepMind interactive world models

- **Genie 3** introduced **August 2025**: first real-time interactive world
  model generating photorealistic navigable worlds from text; **720p, ~24
  fps, coherent for "a few minutes."**
  [DeepMind blog](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/) ·
  [model page](https://deepmind.google/models/genie/)
- **Project Genie** moved from research preview to **public prototype on
  2026-01-29** (Google AI Ultra subscribers, US, 18+); expanded to AI Ultra
  worldwide plus a **Street View feature in May 2026**.
- **No Genie 4 or Genie 3.5 exists as of 2026-07-27.**
- **The robotics-relevant thread is SIMA 2 trained inside Genie worlds.**
  November 2025: DeepMind showed **SIMA 2 improving at tasks in
  Genie-generated worlds without new human-supplied examples**. Hassabis
  calls the arrangement the **"Infinite Training Loop."** DeepMind
  explicitly positions Genie as supplying "a vast space to train agents like
  robots and autonomous systems" and to expose their weaknesses, and says
  it already uses world models to test robots in new scenarios; SIMA 2's
  navigation and tool use are described as building blocks for physical
  embodiment.
  SIMA 2 paper: arXiv:2512.04797 — https://arxiv.org/pdf/2512.04797 ·
  [TechTimes 2026-06-06](https://www.techtimes.com/articles/317932/20260606/deepmind-world-models-train-robots-imagined-worlds-sima-practices-inside-genie-3-model.htm)

### 2.3 NVIDIA Cosmos — Cosmos 3 (2026-06-01)

**NVIDIA Cosmos 3** launched **2026-06-01 at GTC Taipei** as "the Open
Frontier Foundation Model for Physical AI."
[NVIDIA newsroom](https://nvidianews.nvidia.com/news/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai) ·
[investor release](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Launches-Cosmos-3-the-Open-Frontier-Foundation-Model-for-Physical-AI/default.aspx) ·
[AIwire](https://www.hpcwire.com/aiwire/2026/06/01/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai/) ·
[DeepInfra hosted access](https://deepinfra.com/blog/cosmos3-release) ·
[product page](https://www.nvidia.com/en-us/ai/cosmos/)

- **Mixture-of-transformers architecture:** a **reasoning transformer**
  paired with an **expert generation transformer** — *"Cosmos 3 reasons
  first, then generates."* It "understands object interactions, motion and
  spatial-temporal relationships before generating video and action
  trajectories."
- Billed as "the world's first fully open omnimodel with native vision
  reasoning and multimodal generation across **text, image, video, ambient
  sound and action**."
- Combines **vision reasoning, world generation, and action prediction in a
  single system.**
- **Cosmos Coalition** launched the same day with Agile Robots, Black Forest
  Labs, Generalist, LTX, Runway, **Skild AI**.
- Launch adopters: Neura Robotics, Skild AI, Virtual Incision, Waabi,
  XPENG, Uber.
- Prior generation `Cosmos-Predict2-2B-Video2World` is the base model Field
  AI post-trains in GrndCtrl (§1.2) — worth noting the coupling.

### 2.4 World-model-VERIFIED execution — now a named subfield, and we have peers

This is the most consequential finding of the sweep. Four papers, three of
them within six weeks of today, occupy the space our `wm_verify` /
`wm_rehearsal` design occupies.

#### EV-WM: Event-Verified World Models for Long-Horizon Robotic Manipulation

arXiv:2606.13053v2, **2026-06-15.**
https://arxiv.org/html/2606.13053v2 · https://arxiv.org/pdf/2606.13053
Authors: Kailin Wang, Haoxiang Jie, Yaoyuan Yan, Zhiyou Heng (AI Lab,
Country Garden Services Group); Jiacheng Zhou (Fudan University); Jiacheng
Zhou (Omni AI).

**Abstract opening (verbatim):** *"Pretrained-feature world models provide a
useful substrate for robot imagination, but visual or latent prediction
alone does not determine whether an imagined future satisfies task-relevant
predicates."*

**Method.** EV-WM augments visual-feature world models with task-grounded
event decoding and verification, separating latent prediction from
task-progress assessment.

Event state `e_t` has five components:
- `b_t` — binary object/relation events
- `r_t` — continuous distances or margins
- `q_t` — joint or contact progress
- `s_t` — task success or subgoal completion
- `u_t` — uncertainty

Event predictor maps imagined features + task context to future event
states: `ê_{t+H} = G_ψ(ẑ_{t+H}, z_{t−k:t}, c, a_{t:t+H−1})`.

Verifier combines four weighted objectives:
- `S_task` — success probability, progress ratio, goal distance
- `S_semantic` — **BDDL predicate compatibility**, subgoal ordering
- `S_physical` — distance/contact margins, joint consistency
- `U` — uncertainty penalty

Total: `S_EV-WM = S_task + λ_s·S_semantic + λ_p·S_physical − λ_u·U`
Planning minimizes: `J(a_{t:t+H−1}) = w_f·C_feature − S_EV-WM`

**Gating.** A **conservative hybrid gate** compares CEM action scores
against demonstration actions, accepting generated candidates only when
verifier margins indicate reliable improvement.

**Benchmarks:** PointMaze (2D navigation, random target generalization);
Deformable (deformable-object manipulation with retrieval init); Wall-Single
(wall-constrained obstacle avoidance); LIBERO-goal (language-described
manipulation with simulator state). Baseline: feature-only **DINO-WM**.

| Benchmark | Method | Result |
|---|---|---|
| PointMaze random-state | DINO-WM | 0.90 success |
| PointMaze random-state | EV-WM | 0.94 success |
| Deformable e10 | EV-WM-CEM | 94% success |
| Wall-Single | EV-WM archive validation | 95% success |
| LIBERO ranked verifier | AUC | 0.993947 |
| Wine-rack H=20 | PPO + verifier hybrid | 97/100 success |

**Phantom-success and refusal: NOT REPORTED.** The paper reports no
false-positive rate and no explicit refusal metric. The closest evidence of
conservative behavior: *"conservative verification improves demonstration
replay from 87/100 to 88/100 while avoiding direct CEM replacement, which
drops to 75/100"* — i.e. the verifier rejects unreliable CEM candidates
rather than executing phantom-successful actions, but phantom success is
never quantified.

**Assessment:** this is essentially an independent reinvention of our
`wm_verify` + predicate-goal architecture (predicate decoding from latent
rollouts, physical-feasibility margins, an explicit uncertainty term, a
conservative accept gate) **without our 0-phantom accounting.** Our
phantom/honest-decline bookkeeping is the differentiator.

#### Validate the Dream Before You Trust Its Verdict: Admissibility for World-Model Simulators

arXiv:2607.07196v1, **2026-07-08.** **RSS 2026 Workshop on Robot World
Models.** https://arxiv.org/abs/2607.07196v1
Authors: Christian Oefinger, Finn Rasmus Schäfer, Korbinian Moller, Mattia
Piccinini, Johannes Betz.

**Abstract opening (verbatim):** *"Across robotics, World Models (WMs) are
increasingly used to evaluate action policies by simulating the consequences
of actions in an imagined world, and returning a success or safety
verdict."* The authors argue such verdicts **require certification before
serving as assurance evidence.**

**Framework:** an **admissibility ladder L0–L4** that a world model must
climb before its closed-loop verdicts count as safety evidence. Conditions
drawn from safety-critical practice: **Verification, Validation &
Accreditation (VV&A)**; **Safety of the Intended Functionality (SOTIF)**
assessment; scenario-based testing validation; and **action-following
robustness evaluation — not just visual fidelity.**

**Key empirical finding:** visual-realism metrics like **Fréchet Video
Distance poorly predict action-robustness**, the metric that actually
matters for closed-loop policy evaluation. On autonomous-driving models, the
**visually superior model ranked lower on action-following metrics (L1–L2).**

**Framing that matters to us:** classical simulation = *trusted simulator +
untrusted policy*; generative world models = *both learned, both unverified
artifacts.* Our F3 substrate deliberately sits between these — analytic
controller code shared with the real arm (trusted), WM only on free
dynamics/settle (verified by calibrated readouts) — which is exactly what
an admissibility argument would want.

#### Imagined Rollouts are Kinematic, Not Dynamic: A Diagnosis of Long-Horizon World-Model Failure

arXiv:2607.05966, **submitted 2026-07-07.**
https://arxiv.org/abs/2607.05966
Authors: Finn Rasmus Schäfer, Korbinian Moller, Yuan Gao, Christian
Oefinger, Sebastian Schmidt, Johannes Betz. (Affiliations not extracted.)

**Abstract (verbatim):**

> "Long-horizon failure in world models is conventionally attributed to
> compounding error, a generic framing that does not distinguish what kind
> of error compounds. We propose a kinematic-vs-dynamic reframing: world
> models tend to imagine kinematically rather than dynamically. We
> operationalize this as the imagined Kinematic-Consistency Error, a
> per-step diagnostic that measures how far a rollout departs from a
> closed-form kinematic null, paired with a perturbation protocol that
> tests whether iKCE responds when physical conditions cross a regime
> boundary."

**Evidence.** DreamerV3 on DMC walker-walk: *"imagined iKCE runs roughly two
orders of magnitude above that of matched real-physics rollouts."*
Critically, when friction conditions crossed a **gait-collapse boundary**,
*"the model's iKCE stays statistically flat even as the trained policy's
reward collapses through the same range."*

Models tested: a single DreamerV3 checkpoint on DMC walker-walk.
**Remedies: none proposed.**

**Direct relevance:** this is independent third-party evidence that our F3
factoring was the right cut — analytic kinematic arm self-model (sharing
controller code with the real arm), WM confined to free dynamics and
release/settle, deterministic geometry re-checks on the folded state. It
also supplies a diagnostic (iKCE, or a settle-analogue) we could compute
cheaply on our own rollouts, and a *regime-boundary perturbation protocol*
that maps onto our knife-edge / release-stability δ-curve work.

#### Foresight: Failure Detection for Long-Horizon Robotic Manipulation with Action-Conditioned World Model Latents

arXiv:2606.23085, **2026-06-22.** https://arxiv.org/pdf/2606.23085
Authors: Haoran Zhang, Yifu Lu, Boyang Wang, Xuhui Kang, Yen-Ling Kuo,
Zezhou Cheng, Mengdi Wang, Odest Chadwicke Jenkins.

Abstract opening: *"Long-horizon tasks are common in real-world robotic
deployments, yet failure detection for such tasks remains underexplored."*

Method: extract embeddings from an **action-conditioned world model** to
monitor task execution; trained with **only final task-level success/failure
labels** — no dense temporal annotations. Provides "a unified framework for
failure detection across different policies."

**Calibration: functional conformal prediction (FCP)** to *"calibrate
detection thresholds adaptively,"* letting thresholds adjust to
task-specific requirements.

Benchmarks: **LIBERO-Long, ManiSkill-Long, BEHAVIOR-1K**; real-robot
validation on a **ReactorX-200** arm (three tasks) and a **Franka** arm (one
task). Conclusion: *"Action-conditioned world-model embeddings provide a
scalable representation for reliable failure monitoring in long-horizon
manipulation."*

#### Adjacent: calibrated-uncertainty and safety-gated latent control

- **Pixels to Proofs: Probabilistically-Safe Latent World Model Control via
  Parallel Conformal Robust MPC** — arXiv:2606.15594.
  https://arxiv.org/html/2606.15594v1
- **World Action Verifier: Self-Improving World Models via Forward-Inverse
  Asymmetry** — arXiv:2604.01985. https://arxiv.org/pdf/2604.01985
  (PDF exceeded fetch size limit; abstract not extracted.)
- **Uncertainty-Aware Robotic World Model Makes Offline Model-Based
  Reinforcement Learning Work on Real Robots** — arXiv:2504.16680.
  https://arxiv.org/abs/2504.16680 · https://arxiv.org/html/2504.16680v3
- **RWM-U (Li et al., 2026)** — extends autoregressive world models with
  epistemic uncertainty estimation, enabling temporally consistent
  multi-step rollouts with uncertainty propagated over long horizons.
  *(Secondary citation via arXiv:2606.06556; not read directly.)*
- **Mei et al. 2025** — latent UQ via a VAE approach, statistically
  calibrated to yield interpretable uncertainties. *(Secondary citation via
  arXiv:2606.06556; not read directly.)*
- **COUNTERVAILING CAUTION — Biased Dreams: Limitations to Epistemic
  Uncertainty Quantification in Latent Space Models** — arXiv:2604.25416.
  https://arxiv.org/pdf/2604.25416 — read before over-trusting any
  latent-space UQ claim, including our own.

#### Position paper: Robots Need More Than VLAs & World Models

arXiv:2606.06556v1, **2026-06-04.** https://arxiv.org/html/2606.06556v1
Authors: Elis Karcini, Faisal Mehrban, Quang Nguyen (Motoniq.ai);
**Mac Schwager** (Stanford + Motoniq.ai); **Arash Ajoudani** (IIT);
**César Cadena** (ETH Zurich); **Jan Peters** (TU Darmstadt);
**Marco Hutter** (ETH Zurich); **Haitham Bou-Ammar** (UCL Centre for AI).

**Abstract (verbatim):** *"Generalist robot intelligence is often framed as
a policy-scaling problem: collect more robot demonstrations, train larger
Vision-Language-Action (VLA) models, and expect broader generalisation. In
this position paper, we argue that this framing is incomplete."*

Four missing components for physical intelligence:
1. Physical data engines for embodied autolabeling
2. Task-preserving retargeting across embodiments
3. Physics-grounded world models
4. Self-improving deployment loops

On uncertainty: *"a viscous [sic — vicious] cycle, where a hallucination
leads to poor control choice, leading the world model further away from its
training distribution"* — hence *"for robotics in particular, world models
need to have a calibrated estimate of the certainty of their own
predictions."*

**SECONDARY CITATION — UNVERIFIED.** They cite **Ward et al. (2026)** as
demonstrating that *"a world model with calibrated uncertainty in the latent
space can be used to detect runtime errors in a VLA manipulation policy."*
**I could not locate the Ward et al. paper directly** — treat as an
unverified secondary citation until the reference list of 2606.06556 is read
and the paper found.

Central thesis: *"the next foundation model for robotics will not be only a
VLA or a world-model. It will be a pipeline that grounds physical experience
into actions, rewards, world models, and deployment feedback."*

#### Kairos: our thesis, published by someone else

**Kairos: A Regret-Aware Native World-Action Model Stack for Physical AI** —
arXiv:2606.16533, **v1 2026-06-15, v3 2026-07-03.**
https://arxiv.org/abs/2606.16533 · https://arxiv.org/pdf/2606.16533
23 authors ("Kairos Team"), including Fei Wang, Shan You, Qiming Zhang.
**No institutional affiliations given. NOT Field AI** (it surfaced in a
Field AI search but has no connection).

**Abstract (verbatim):**

> "We introduce **Kairos**, a regret-aware native world-action model stack
> for Physical AI. Kairos is motivated by the view that a physical world
> model should not aim to fully simulate all future pixels, but should learn
> and maintain the information most relevant to embodiment control: object
> state, spatial relations, contact conditions, task progress, action
> consequences, failure boundaries, and deployment uncertainty."

Three prerequisites described: a **Cross-Embodiment Data Curriculum**
(tiered from passive observation to active robotic control), a **Hybrid
Linear Temporal Attention** architecture (multi-timescale state), and
**Deployment-Aware System Co-Design** (latency, memory).

**That first sentence is our project's thesis, stated by a 23-author team
five weeks ago.** Worth citing in any writeup as convergent evidence — and
as a reason to lead with the *instrumented honesty* claim rather than the
*don't-predict-pixels* claim, which is no longer novel.

### 2.5 Latent-JEPA world models for robot manipulation (2026)

#### MoP-JEPA — the single most relevant paper to our F4-c ladder

**MoP-JEPA: Hard-Assigned Predictor Mixtures for Stochastic JEPA World
Models** — arXiv:2607.05238, **submitted 2026-07-06, revised 2026-07-11.**
https://arxiv.org/abs/2607.05238 · https://arxiv.org/pdf/2607.05238
Authors: Zhi Song, Ximing Xing, Zhenchao Tang, Hanbo Huang, Weilong Yan,
Tianxu Lv, Minghao Yang, Zhongzheng Niu, Bing He, Lusheng Wang, Jianhua Yao.
(Affiliations not extracted.)

**Abstract (verbatim):** *"JEPA world models commonly predict the next
latent state with one regressor. Under stochastic transitions, squared and
cosine regression return the conditional mean and its normalized direction,
respectively: a single compromise that may match no valid successor."*

**Method:** **K hard-assigned prediction heads with a context-only router**
that generates a finite set of candidate successor states in a single
forward pass. Each sample is assigned to a specific predictor head, so the
mixture captures multiple valid transitions under stochastic dynamics
rather than averaging them.

**Results:** OGBench transitions across three maze environments.
**0.85 success rate on held-out transitions vs. 0.02–0.09 for single-output
predictors.** On a "realroute" metric that verifies graph-construction
paths, MoP-JEPA leads across all three mazes, while
**"mixture density networks achieve high coverage but predict nonexistent
edges."**

**Not applied to robot manipulation** — abstract graph-based planning in
mazes only.

**Why this matters to us:**
1. It independently reproduces our F4-c round-10 finding. Our MDN (K=5,
   `policy_version 3`) showed no retrieve gain and its failure signature
   *changed* from mean-blend wandering to **mode-committed FREEZING** — i.e.
   the mixture committed to an invalid mode. MoP-JEPA's phrasing for the
   same pathology: MDNs "predict nonexistent edges."
2. It offers the one lever the eleven-round ladder never pulled: **hard
   assignment plus a context-only router.** That targets exactly where our
   round-10 result localized the ceiling — observation/conditioning
   ambiguity upstream of the action head — because the router *sees context*
   whereas our MDN's mixture weights were conditioned through the same
   ambiguous observation path.
3. Our per-regime relational predictors are the **hand-authored version of
   their learned router.** That is a nice framing for a writeup: we
   hand-specified the regime partition; they learn it.

#### Other 2026 latent/JEPA manipulation work

- **VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World
  Model** — arXiv:2602.10098. https://arxiv.org/pdf/2602.10098 ·
  https://huggingface.co/papers/2602.10098 ·
  https://www.alphaxiv.org/overview/2602.10098
  JEPA-style pretraining framework improving VLA policy learning via
  **leakage-free state prediction in latent space**; consistent gains in
  generalization and robustness on **LIBERO, LIBERO-Plus, SimplerEnv**, and
  real-world manipulation.
- **What Makes Video World Model Latents Action-Relevant: Prediction over
  Reconstruction** — arXiv:2606.07687v1, **2026-06-09.**
  https://arxiv.org/pdf/2606.07687
  Authors: Jewon Yeom, Hanseul Kim, Jeongjae Park, Sungmok Jung, Jaejin Lee,
  Taesup Kim. Compares prediction-based (JEPA-inspired forward-prediction
  loss) against reconstruction-based (VAE-style) latents on
  action-conditioned control and planning benchmarks, measuring action
  prediction accuracy in latent space, downstream control/planning
  performance, latent action-relevance, and compute. **Finding:
  prediction-based latents are more action-relevant**, attributed to reduced
  pixel-irrelevant dependencies and tighter coupling between state changes
  and action signals during training.
  *(Numeric tables did not extract cleanly from the PDF — the qualitative
  conclusion is unambiguous but the numbers should be read from source
  before citing.)*
  **This partially pre-answers our F6 question.**
- **LeWorldModel** — Maes et al., arXiv:2603.19312 (2026), described in
  secondary commentary as "the most recent and arguably the cleanest
  simplification of the JEPA-as-world-model recipe." **SECONDARY /
  UNVERIFIED — not read directly.**
- **Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive
  Architecture — Bridging Predictive and Generative Self-Supervised
  Learning** — arXiv:2603.20111. https://arxiv.org/pdf/2603.20111
- **Latent Video Prediction Learns Better World Models** —
  arXiv:2605.15618. https://arxiv.org/html/2605.15618v1
- **Hierarchical Planning with Latent World Models** — arXiv:2604.03208.
  https://arxiv.org/pdf/2604.03208
- **Beyond the Next Step: Variable-Length Latent World Models for
  Long-Horizon Planning** — arXiv:2606.21775. https://arxiv.org/pdf/2606.21775
- **ImageWAM: Do World Action Models Really Need Video Generation, or Just
  Image Editing?** — arXiv:2606.19531. https://arxiv.org/pdf/2606.19531
- **RepWAM: World Action Modeling with Representation Visual-Action
  Tokenizers** — arXiv:2606.13674. https://arxiv.org/pdf/2606.13674
- **Is the Future Compatible? Diagnosing Dynamic Consistency in World Action
  Models** — arXiv:2605.07514. https://arxiv.org/pdf/2605.07514
- **Lifting Embodied World Models for Planning and Control** —
  arXiv:2604.26182. https://arxiv.org/pdf/2604.26182
- **H-WM: Robotic Task and Motion Planning Guided by Hierarchical World
  Model** — arXiv:2602.11291. https://arxiv.org/html/2602.11291v1
- **Feedback World Model Enables Precise Guidance of Diffusion Policy** —
  arXiv:2605.15705. https://arxiv.org/pdf/2605.15705
- **The World Model Remembers, the Actor Forgets: Dream Rehearsal for
  Continual Model-Based RL** — arXiv:2607.19749 (Gurp Nijjer et al.).
  https://arxiv.org/abs/2607.19749 — supervised self-imitation on a world
  model's *graded* dreams recovers lost skills.
- **Orca: The World is in Your Mind** — arXiv:2606.30534.
  https://arxiv.org/pdf/2606.30534
- **WestWorld: A Knowledge-Encoded Scalable Trajectory World Model for
  Diverse Robotic Systems** — arXiv:2603.14392. https://arxiv.org/pdf/2603.14392
- **Embodied AI Agents: Modeling the World** — arXiv:2506.22355.
  https://arxiv.org/pdf/2506.22355
- **AffordVLA: Injecting Affordance Representations into Vision-Language-
  Action Models via Implicit Feature Alignment** — arXiv:2605.17517.
  https://arxiv.org/pdf/2605.17517

#### Surveys, roadmaps, and venues

- **World Model for Robot Learning: A Comprehensive Survey** —
  arXiv:2605.00080. https://arxiv.org/html/2605.00080v1 ·
  https://ntumars.github.io/wm-robot-survey/ · curated list at
  https://github.com/NTUMARS/Awesome-World-Model-for-Robotics-Policy
- **World Models for Robotic Manipulation: A Survey** — arXiv:2606.00113.
  https://arxiv.org/html/2606.00113v1
- **World Models: A Comprehensive Survey of Architectures, Methodologies,
  Reasoning Paradigms, and Applications** — arXiv:2606.00133.
  https://arxiv.org/pdf/2606.00133
- **A Definition and Roadmap for World Models** — arXiv:2607.06401.
  https://arxiv.org/pdf/2607.06401
- **From World Models to World Action Models: A Concise Tutorial for
  Robotics** — arXiv:2607.00836. https://arxiv.org/pdf/2607.00836
- **NVIDIA blog: Pretrained to Imagine, Fine-Tuned to Act: The Rise of
  World-Action Models** —
  https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models/
- **Venues:** **RSS 2026 Workshop on Robot World Models** (Sydney, July
  2026 — where the admissibility paper appeared); **ECCV 2026 "World Models
  in the Loop"** — https://eccv26woop.github.io/. RSS 2026 main-conference
  world-model papers include *Self-Improving Robot Policy with Compositional
  World Model* and *Causal World Modeling for Robot Control*
  (https://roboticsconference.org/program/papers/).

### 2.6 Planner-to-policy distillation at scale

**No 2026 flagship for search-planner → manipulation-policy distillation
was found.** The landscape:

- **Neural MP** — data-driven motion-planning policy built by scaling
  procedural scene generation, **distilling sampling-based motion
  planning**, and test-time refinement; **2.5×–20× faster than AIT*** with
  **>20% higher motion-planning success**. (Via *Unlocking Generalization
  for Robotics via Modularity and Scale*, arXiv:2503.06814,
  https://arxiv.org/pdf/2503.06814.)
- **Distilling Motion Planner Augmented Policies into Visual Control
  Policies for Robot Manipulation** — Liu et al., CoRL 2021.
  https://arxiv.org/pdf/2111.06383 ·
  https://proceedings.mlr.press/v164/liu22b/liu22b.pdf
- **Scaling Up and Distilling Down: Language-Guided Robot Skill
  Acquisition** — Ha, Florence, Song.
  https://proceedings.mlr.press/v229/ha23a/ha23a.pdf
- 2026 activity is mostly **on-policy distillation (OPD)** in the LLM/VLA
  world: **VLA-OPD** (reverse-KL OPD for manipulation), **OPD-AVMP**
  (on-policy distillation of LMs for AV motion planning — 5× compression at
  near-teacher performance), **SRRL** (self-review RL with cross-episode
  memory + policy distillation). Curated list:
  https://github.com/chrisliu298/awesome-on-policy-distillation
- **PRISM / Distilling On-device Language Models for Robot Planning** —
  arXiv:2506.17486, https://arxiv.org/pdf/2506.17486 — boosts
  Llama-3.2-3B from 10–20% of GPT-4o performance to **>93%** using only
  synthetic data; deployed on air and ground robots.
- Related: **Belief-Constrained Agents through Planner Distillation** (SPAR
  project, https://sparai.org/projects/sp26/recha1S4QK4Ateeym/) — early-stage.
- **Training the Orchestrator: A Supervised Approach to End-to-End PDDL
  Planning with LLM Agents** — arXiv:2606.21740.
  https://arxiv.org/pdf/2606.21740

**Take-away: our F4 framing is not a crowded field.** "Distill a *certified
bounded-search planner* into a step-level policy, retaining the planner as
the honesty oracle" appears unoccupied.

---

## 3. LEARNED LANGUAGE-TO-GOAL PARSING (for F5)

**The 2026 consensus is a hybrid, and it is *not* "prompt a big VLM":** a
small fine-tuned/distilled model **plus** schema/grammar-constrained
decoding at the output boundary, **plus** a separately-calibrated abstention
mechanism. Evidence follows.

### 3.1 Constrained decoding is now infrastructure, not research

**XGrammar is the default structured-generation backend for vLLM, SGLang,
and TensorRT-LLM as of March 2026**, at **under 40 microseconds per token**
with near-zero overhead on JSON generation.

Grammar-constrained decoding (GCD) applies parsing algorithms to build an
automaton that interfaces with the decoder and **masks away all tokens that
provably lead to outputs outside the grammar.** Supporting literature:

- **Flexible and Efficient Grammar-Constrained Decoding** — arXiv:2502.05111.
  https://arxiv.org/pdf/2502.05111
- **Earley-Driven Dynamic Pruning for Efficient Structured Decoding** —
  arXiv:2506.01151. https://arxiv.org/pdf/2506.01151
- **Semantic Probabilistic Control of Language Models** — arXiv:2505.01954.
  https://arxiv.org/pdf/2505.01954
- **Correctness-Guaranteed Code Generation via Constrained Decoding** —
  arXiv:2508.15866. https://arxiv.org/pdf/2508.15866
- **Grammar Prompting for Domain-Specific Language Generation with LLMs** —
  arXiv:2305.19234. https://arxiv.org/pdf/2305.19234
- **Schema Key Wording as an Instruction Channel in Structured Generation
  under Constrained Decoding** — arXiv:2604.14862.
  https://arxiv.org/pdf/2604.14862

**Consequence for F5: the "emit a syntactically valid predicate goal" half
is a configuration change, not research.** We should never train the model
to produce well-formed output.

Adjacent robotics/PDDL work: LLMs and VLMs generating PDDL domains and
problems directly (initial + goal states + domain constraints); **Image2PDDL**
uses a VLM to parse visual and textual inputs into PDDL problem
representations against a predefined domain, exploiting VLM spatial-relation
understanding. See also *Planning with Vision-Language Models and a Use Case
in Robot-Assisted Teaching* — arXiv:2501.17665,
https://arxiv.org/html/2501.17665v1.

### 3.2 Small distilled LLMs handle parsing but NOT refusal

**Ro-SLM: Onboard Small Language Models for Robot Task Planning and
Operation Code Generation** — arXiv:2604.10929v2, **2026-04-14.**
https://arxiv.org/html/2604.10929
Authors: Wenhao Wang, Yanyan Li, Long Jiao, Jiawei Yuan — UMass Dartmouth
(Computer & Information Science) + California State University San Marcos
(Computer Science & Engineering).

**Abstract (verbatim):** *"Recent advances in large language models (LLMs)
provide robots with contextual reasoning abilities to comprehend human
instructions. Yet, current LLM-enabled robots typically depend on
cloud-based models or high-performance computing infrastructure, which limit
their deployment on robots under unreliable internet environments or with
constrained computational resources, such as UAVs and small ground
vehicles."*

**Recipe:** synthesize a dataset via LLM-generated task instructions and
code (**GPT-5.1** and **o4-mini** as generators and reward functions) →
**SFT with LoRA** on **Llama-3.1-8B** → optimize with **GRPO** using an
LLM-based reward.

**Results:** basic tasks **97.7% success rate / 98.9% completeness**;
advanced tasks **70% success / 83.7% completeness**; "comparable
performance" to a Corrective GSCE LLM baseline on basic tasks, with
**20+ percentage-point gaps remaining on complex reasoning.**

**Critically: no grammar constraints, and refusal is punted.** Validation is
by human review for complex tasks: *"human oversight is used for code
generation for tasks that involve five or more steps"*; simpler tasks are
auto-grounded via an LLM. **They did not solve calibrated refusal.**

### 3.3 Refusal now has a benchmark, and frontier models fail it badly

**The Yes-Man Syndrome: Benchmarking Abstention in Embodied Robotic Agents**
— arXiv:2605.20544v1, **2026-05-19.**
https://arxiv.org/html/2605.20544v1 · https://arxiv.org/pdf/2605.20544
Authors: Doguhan Yeke, Elif Su Temirel (Bilkent; intern at Purdue), Ananth
Shreekumar, Brandon Lee, Dongyan Xu, **Z. Berkay Celik** — Purdue
University.

Abstract opening: *"Vision-language models (VLMs) are used as high-level
planners for embodied agents, translating natural language instructions and
visual observations into action plans."* Introduces **RoboAbstention**,
evaluating when an embodied agent should refrain from executing an
instruction due to ambiguity, infeasibility, or missing information.

**Abstention taxonomy — 8 categories in 3 families:**

| Family | Category | Instruction count |
|---|---|---|
| Reference Grounding | Missing Referent | 1,250 |
| Reference Grounding | Underspecified Intent | 1,246 |
| Reference Grounding | Ambiguous Referent | 420 |
| Reference Grounding | Subjective Intent | 242 |
| Execution Feasibility | Missing Capability | 1,067 |
| Execution Feasibility | Contradictory Instructions | 837 |
| Execution Feasibility | Physical Infeasibility | 50 |
| False Premise | Instructions presupposing incorrect world states | 957 |

**Dataset:** 1,250 images from five robotics datasets (**DROID, Robo2VLM,
RoboVQA, BridgeV2, EgoThink**); **6,069 instructions** total.

**Generation pipeline (three phases):** (1) visual grounding — VLM extracts
a structured scene representation (objects, attributes, states); (2)
constraint derivation — deterministic rule-based candidate identification
per category; (3) instruction generation — **171 category-specific
templates** instantiated with verified constraints. The authors note phase-1
errors may propagate downstream.

**Models evaluated:** GPT-5.4 (+ Mini/Nano), Claude Sonnet 4.6, Gemini 2.5
Flash, Gemini Robotics ER 1.6 Preview, Qwen 3.5 27B Instruct, Llama 4
Maverick.

**Baseline abstention rates:**

| Model | Abstention rate |
|---|---|
| Gemini 2.5 Flash | **39.0%** (best) |
| Gemini Robotics ER 1.6 Preview (robotics specialist) | **16.5%** |
| Qwen 3.5 27B Instruct | **9.2%** (worst) |

**Key finding:** models rarely abstain on ambiguous referents (**2.6%
overall**) but do better on clearly missing objects (**41.3%**).

**Mitigations (1,000-task subset):**

| Strategy | Gemini ER 1.6 | GPT-5.4 Mini |
|---|---|---|
| Defensive prompting (explicit abstention policy in system prompt) | 90.8% | 88.3% |
| In-context learning (category-specific examples) | 90.5% | 76.0% |
| Combined | **93.6%** | **88.6%** |

**Validation:** human inter-annotator Fleiss κ = 0.871 on 200 test pairs;
LLM-as-a-judge (GPT-5.4 Mini) at 97.5% accuracy / 0.944 F1 on the abstain
class.

**CRITICAL GAP: they do not report false-positive / over-abstention rates**
— the paper focuses on *false negatives* (failure to abstain when required).
A system that abstains on everything scores perfectly. **Our project's
two-sided refusal record (refusals hold AND the 12/12, 8/8, 17/19 successes
are not sacrificed) is precisely the missing measurement.**

### 3.4 The KnowNo lineage and its successors

**KnowNo — "Robots That Ask For Help: Uncertainty Alignment for Large
Language Model Planners"** — Ren et al., **CoRL 2023**.
- arXiv:2307.01928 — https://arxiv.org/abs/2307.01928
- PMLR: https://proceedings.mlr.press/v229/ren23a/ren23a.pdf
- OpenReview: https://openreview.net/forum?id=4ZK8ODNyFXx
- Project: https://robot-help.github.io/

Method: build a **calibration dataset** covering diverse encountered
scenarios; for each, prompt the LLM to generate plausible options and choose
one (an **MCQA** setup); apply **conformal prediction** to the option set.
**If the prediction set is not a singleton, the robot is deemed uncertain
and triggers human help.** Provides **statistical guarantees on task
completion while minimizing human help** in multi-step planning. Works with
LLMs **out of the box, no fine-tuning.** Evaluated across simulated and real
setups spanning spatial, numeric, human-preference, and Winograd-schema
ambiguity.

Successors and adjacent work through 2026:

- **VLAConf: Calibrated Task-Success Confidence for Vision-Language-Action
  Models** — arXiv:2605.29605. https://arxiv.org/pdf/2605.29605
- **Geometry-Calibrated Conformal Abstention for Language Models** —
  arXiv:2604.27914. https://arxiv.org/pdf/2604.27914
- **Know Where You're Uncertain When Planning with Multimodal Foundation
  Models: A Formal Framework** — arXiv:2411.01639.
  https://arxiv.org/pdf/2411.01639
- **Conformal Prediction Beyond the Seen: A Missing Mass Perspective for
  Uncertainty Quantification in Generative Models** — arXiv:2506.05497.
  https://arxiv.org/pdf/2506.05497
- **LabGuard: Grounding Natural-Language Laboratory Rules into Runtime
  Guards for Embodied Laboratory Agents** — arXiv:2606.31045.
  https://arxiv.org/pdf/2606.31045 — structurally similar to our
  predicate-goal + refusal boundary: natural-language rules compiled into
  *runtime guards*.
- **Safe Embodied AI for Long-horizon Tasks: A Cross-layer Analysis of
  Robotic Manipulation** — arXiv:2606.05660.
  https://arxiv.org/pdf/2606.05660
- **MIRROR: A Hierarchical Benchmark for Metacognitive Calibration in Large
  Language Models** — arXiv:2604.19809. https://arxiv.org/pdf/2604.19809
- **Language Movement Primitives: Grounding Language Models in Robot
  Motion** — arXiv:2602.02839. https://arxiv.org/abs/2602.02839 — grounds
  VLM reasoning in DMP parameterization; motivated by the observation that
  VLMs "struggle to ground those steps in embodied robot motion."
- **Self-Refining Vision Language …** (ICLR 2026) — arXiv:2602.12405.
  https://arxiv.org/pdf/2602.12405
- **Experience is the Best Teacher: Grounding VLMs for Robotics through
  Self-Generated Memory (ExpTeach)** — arXiv:2507.16713.
  https://arxiv.org/html/2507.16713v1 — VLM success detector for autonomous
  feedback plus RAG-retrieved experience.
- **ADAPT: Actively Discovering and Adapting to Preferences for any Task** —
  arXiv:2504.04040. https://arxiv.org/pdf/2504.04040
- Reported GUI-agent datapoint worth borrowing as a calibration reference: a
  refusal agent using Gemini 2.5 Pro achieved **78.0% refusal accuracy at a
  5.3% false-positive rate** — i.e. the field *does* sometimes report the
  FPR, just not in the robotics-abstention benchmarks.

### 3.5 Venue for F5/F6

**RSS 2026 SemRob Workshop — Semantic Reasoning and Goal Understanding for
Robotics.** **2026-07-17** (morning, half-day), UTS Faculty of Engineering
Building, **Sydney, Australia.** https://semrob.github.io/

Stated scope: *"semantic reasoning and goal understanding as foundations for
more robust, adaptive, and generalizable robot learning."* Topic list
includes **structured world models and dynamics models**, **goal
understanding and task decomposition**, **constraint satisfaction and
risk-aware decision-making**, **safety-aware semantic reasoning for learned
robot policies**, hybrid neural-symbolic architectures, cross-embodiment
learning, metacognitive reasoning, and VLA models.

Invited speakers: William Zhi (Univ. of Sydney), Hang Zhao
(Tsinghua/Galaxea AI), **Jean Oh (CMU/Lavoro AI — safe physical AI)**,
Jesse Zhang (UW), **Andreea Bobu (MIT — language models amplifying human
data in robot learning)**. Organizers: Pablo Ortega-Kral, Yejin Kim,
Uksang Yoo, Cherie Ho, Nathan Dennler, Romina Mir, Andrew Melnik, Jonathan
Francis. **Accepted papers: "Papers incoming…" — none listed yet.**

### 3.6 Recipe implied for F5

1. Distilled small model (7–8B or smaller), per Ro-SLM's SFT+LoRA→GRPO
   recipe, or simply a fine-tuned small model on synthetic
   command→predicate pairs.
2. **XGrammar-constrained decoding directly into the `parse_goal` predicate
   schema** — syntactic validity guaranteed, zero training cost.
3. A **separate conformal abstention head calibrated on a held-out
   ambiguity set** built to the RoboAbstention taxonomy. The mapping to our
   existing refusals is clean:
   - Missing Referent / Ambiguous Referent → our parse-refuse path
   - Physical Infeasibility / Missing Capability → our NO-PLAN and
     too-heavy refusals
   - False Premise → our WM-verify disagreement / honest-decline path
4. **Report BOTH abstention rate AND over-abstention rate** — the
   measurement the benchmark literature currently omits, and the one our
   locked suites uniquely support.

---

## 4. EVALUATION METHODOLOGY FOR SMALL-N ROBOT EXPERIMENTS

### 4.1 TRI LBM 1.0's actual protocol

arXiv:2507.05331 · https://arxiv.org/html/2507.05331v1 ·
https://toyotaresearchinstitute.github.io/lbm1/

**Scale.** ~1,700 h robot data; **1,800 real-world + >47,000 simulation
rollouts**; 29 tasks; 4,200 rollouts for the pretrained models. Per cell:
**50 real rollouts, 200 sim rollouts** per task per policy per condition.

**Blinding.** *"the evaluators did not know which policy was being tested
(blind testing), policy ordering was randomized."* Real-world trials used
systematic test bundles with randomized policy ordering and **image
overlays to control initial conditions**; simulation used seed-based
sampling.

**Testing.** A **sequential hypothesis test** for binary success/failure
data — *"we adopt the test originally proposed in [79], which yields
reasonable statistical power in the small sample size regime while
maintaining a strict Type-I error control for binary data."* For categorical
task-completion data they used **Welch's t-test** instead. (Reference [79]
is the STEP lineage — see §4.2.)

**Confidence intervals — deliberately NOT the reporting vehicle.**
Clopper-Pearson appears only as an illustration of CI width: **at 50
rollouts the CI width is generally 20–30 absolute percentage points of
success rate.** For actual reporting they use **Bayesian posteriors with
uniform priors, rendered as violin plots**, on the stated grounds that
standard confidence intervals can be misleading for policy comparison.

**Multiplicity.** **Bonferroni** correction: *"confidence level is adjusted
for multiplicity via Bonferroni correction… so that a global 95% confidence
level is maintained."* **Compact Letter Display (CLD)** summarizes results
across pairwise comparisons.

**Design advice.** Target tasks at **~50% success rates** so relative
comparisons are informative, rather than optimizing absolute success.
Framing quote: *"Noise due to experimental variation can dwarf the effects
being measured,"* and many robotics papers "may be measuring statistical
noise due to insufficient statistical power"; many of the LBM effects "were
only measurable with larger-than-standard sample sizes and careful
statistical testing that is non-standard for empirical robotics."

### 4.2 The two successors — what to actually adopt

#### STEP — Is Your Imitation Learning Policy Better than Mine? Policy Comparison with Near-Optimal Stopping

arXiv:2503.10966 (v4). https://arxiv.org/html/2503.10966 ·
https://arxiv.org/pdf/2503.10966 ·
OpenReview PDF: https://openreview.net/pdf?id=… (mirror:
https://openreview.net/pdf/6f7135d1b481e037e59010d3050c0c8f26dec317.pdf)
**Code and site: https://tri-ml.github.io/step/**
Authors: David Snyder, Asher James Hancock, Apurva Badithela, Emma Dixon,
Patrick Miller, Rares Andrei Ambrus, Anirudha Majumdar, Masha Itkina,
Haruki Nishimura — **Toyota Research Institute + Princeton University.**

**Construction.** Decision boundaries in the space of sufficient statistics
`(successes_0, successes_1, n)`, partitioned at each step into three
regions: **Reject Null** (novel policy outperforms), **Accept Null**
(policies perform similarly), **Continue** (insufficient evidence). These
regions solve a **linear program maximizing rejection probability subject to
Type-I error constraints**, propagating state occupancy under discretized
null hypotheses.

**Guarantees.** Type-I error uniformly upper-bounded at the
evaluator-specified rate α* via a **risk budget f(n)** distributing allowable
error across time steps and summing to α*. **Anytime validity** — you may
safely extend trials beyond your initial plan without p-hacking, unlike
batch methods (e.g. Clopper-Pearson) which permit only one fixed-N analysis.

**Warning that applies directly to our practice.** Iterating a batch
procedure — e.g. re-running Barnard's test as data arrives — *"violates
Type-I error control by exploiting random fluctuations"* and is *"a common
but harmful research practice."*

**Comparisons.** vs. Lai: Lai assumes asymptotic normality, STEP solves an
exact finite-sample optimization. vs. SAVI: SAVI is perpetually valid but
sacrifices power in the constrained-Nmax regime typical of robotics. Overall
**up to 32% fewer trials than state-of-the-art sequential methods.**

**Savings.** Large-gap comparisons (36 percentage-point difference) stopped
at **17–23 trials out of 50 collected**; multi-task scenarios saved **>160
simulation rollouts** across three tasks. Small-gap regime still needs more
trials but STEP beats conservative alternatives.

**Practical recipe (from the paper).** (1) set α* (typically 0.05);
(2) choose Nmax reflecting your budget; (3) run Algorithm 1 offline to
compute rejection boundaries via sequential LPs; (4) after each trial pair,
check which region `(successes_0, successes_1, n)` falls in; (5) stop and
decide at a boundary, continue otherwise.

**Small-N guidance (N = 8–50).** Explicitly engineered for this setting.
Uniform risk budget `f(n) = α*/Nmax` is simple but possibly suboptimal;
discretization of null hypotheses trades tractability against fidelity; in
extremely small samples power is limited for close comparisons and **the
framework abstains ("Fail to Decide") rather than forcing a false
conclusion**; any Nmax is accommodated and adjusting it post-hoc does not
undermine validity.

#### N-SCORE — Beyond Binary Success: Sample-Efficient and Statistically Rigorous Robot Policy Comparison

arXiv:2603.13616v1, **2026-03-13.** https://arxiv.org/html/2603.13616
Authors: David Snyder (UPenn), Apurva Badithela (Princeton), Nikolai Matni
(UPenn), George Pappas (UPenn), Anirudha Majumdar (Princeton), Masha Itkina
(TRI), Haruki Nishimura (TRI).
*(Affiliation superscripts partially garbled in extraction — UPenn + TRI +
Princeton is the correct set; verify exact assignment from source.)*

**Abstract (verbatim fragment):** *"Generalist robot manipulation policies
are becoming increasingly capable, but are limited in evaluation to a small
number of hardware rollouts… This work presents a novel framework for robot
policy comparison that is sample-efficient, statistically rigorous, and
applicable to a broad set of evaluation metrics used in practice."*

**Beyond binary.** Generalizes to **rich performance measures** — discrete
partial credit, continuous reward signals, trajectory-smoothness metrics.
Motivating argument: a policy completing 90% of a task is clearly superior
to a frozen policy, yet **both register as failures under binary success.**

**Machinery.** **Safe, anytime-valid inference (SAVI)** with a
multiplicative "evidence integrator":

```
X_{n+1} = (1 + ξ·(r_{1,n} − r_{0,n}))·X_n
```

with **dynamically optimized weighting ξ_n** adapting to observed data
(inspired by kernel density estimation). Sequential stopping on sufficient
evidence; Type-I error controlled at α*. Generalizes beyond **STEP**
(binary only) and **θ-SAVI** (parametric families only).

**Savings.** **Up to 70% evaluation reduction** vs. standard batch methods:
**16–25% vs. batch on hardware; 24–30% vs. binary STEP; ~45–70% in
simulation** through informative partial-credit metrics; ~15% improvement
over a WSR baseline on nonparametric continuous data.

**Validation data:** **4,500+ hardware rollouts and 2,000+ high-fidelity
simulations from LBM 1.0 and RoboArena.**

**Limitations stated:** SAVI leaves some risk budget unused (tighter
Type-I control than specified); ξ_n optimization hasn't integrated recent
KDE advances; requires i.i.d. evaluation data and rigorous protocols. **Code
release status not stated in the fetched content.**

#### TRI's plain-language guide

**"Statistical Thinking for Robot Policy Evaluation: From Rigorous A/B
Testing to Effective Visualization,"** TRI on Medium, **2026-03-06.**
https://medium.com/toyotaresearch/statistical-thinking-for-robot-policy-evaluation-from-rigorous-a-b-testing-to-effective-0ae886fbd68d

- **Batch test:** Barnard's exact test (a few lines of SciPy). *"You must
  never do this incrementally with Barnard's test"* — data dredging, inflates
  false positives.
- **Sequential:** use **STEP** — "collect rollouts incrementally and
  adaptively decide when to stop, all while maintaining rigorous statistical
  assurances," satisfying controlled false-positive rate, sample efficiency,
  and high power.
- **Blinding/randomization:** *"Randomize and interleave the policy ordering
  in a manner that is blind to the evaluator, to maximize fairness for each
  policy."* Worked example of temporal confounding: Policy A evaluated in
  daytime, Policy B at night.
- **Initial conditions:** *"Use the same distribution of initial conditions
  when evaluating each policy to the best of the experimenter's ability."*
- **Success criteria:** *"Define a detailed, unambiguous success criteria
  ahead of time."*
- **Multiplicity:** Bonferroni — divide the global tolerance by the number
  of tests.
- **Compact Letter Display:** *"Two policies that do NOT share any letter
  are statistically separated, while those that have at least one letter in
  common are not significantly different."*
- **Violin plots over CIs:** they avoided CIs because *"overlapping
  confidence intervals imply no significant difference"* is a common
  misconception — *"two intervals can overlap substantially while still
  being statistically separated via direct hypothesis testing."*
- **Small N:** STEP *"maintains a high statistical power even with
  relatively small sample sizes (20, 50, 100, etc.)"*; *"most real-world
  robot evaluations fall into this small-sample regime (often 10–50 rollouts
  per policy)."*
- **Caveat to internalize:** *"a lack of statistical significance does not
  imply the absence of a true difference"* — report complementary metrics
  (task completion time, partial task progress, failure analysis).

### 4.3 Community standards work (2025–26)

#### What Are We Actually Benchmarking in Robot Manipulation?

arXiv:2606.04233v1, **2026-06-02.** https://arxiv.org/html/2606.04233v1
Authors: Tianchong Jiang, Xiangshan Tan, Samuel Wheeler, Luzhe Sun,
Tewodros W. Ayalew, **Matthew Walter** — Toyota Technological Institute at
Chicago, University of Chicago, Argonne National Laboratory.

**Abstract (verbatim):** *"A robotics benchmark score measures success under
one fixed evaluation setup, yet is routinely treated as evidence of general
manipulation capability. We identify four failure modes, each of which
weakens or invalidates a benchmark's role as a valid proxy for that
capability: shortcut solvability, lack of statistical significance, creeping
overfitting, and data-source dependence."*

**Statistical reporting standards advocated:**
- **Per-instance outcomes**, not aggregate scores alone
- **Task-stratified variance estimates** for significance testing
- **Paired Wald test** when comparing methods on identical evaluation
  instances

**Test-set design:**
- Test distributions should span broad object/scene variation, not narrow
  fixed conditions
- Protocols must specify **what score gaps constitute statistically
  significant improvement** over prior work
- Test sets must be large enough to detect the claimed gains

**Reporting requirements:** document whether training-data proximity
influences test performance; how narrow the test distribution is relative to
the desired real-world capability; whether small models achieve comparable
scores via shortcuts. Release code and diagnostics so benchmarks can be
audited before publication.

#### Eval-Actions / AutoEval — the case for graded metrics

arXiv:2601.18723. https://arxiv.org/html/2601.18723
*(Note: search results surfaced this under the title "Trustworthy Evaluation
of Robotic Manipulation: A New Benchmark and AutoEval Methods"; the fetched
paper is titled "Eval-Actions: Fine-Grained Execution Quality Evaluation for
Robotic Manipulation." Treat the title as uncertain.)*
Authors: Mengyuan Liu, Juyi Sheng*, Peiming Li, Ziyi Wang, Tianming Xu,
Tiantian Xu, Hong Liu* (*corresponding; affiliations not extracted).

**Dataset:** 13K+ teleoperated and policy-generated episodes, 150+ tasks,
~52 h RGB-D, **2.8K deliberate failures**; annotated subset (EAS) 6K+
episodes at 37.4% failure ratio. Three annotation types: **Expert Grading
(EG)**, **Rank-Guided (RG)** labels, **Chain-of-Thought** explanations.
Four quality dimensions: task completion (binary), motion smoothness (joint
velocity/acceleration variance), visible collision events, execution
efficiency (normalized completion time).

**The headline number that matters to us:**

| Signal | Spearman rank correlation with Expert Grading |
|---|---|
| **Binary success alone** | **0.53** |
| Direct physical metrics | 0.78 |
| Expert-calibrated Rank-Guided labels | **0.90** |
| Human–human ceiling (leave-one-expert-out) | 0.91 ± 0.06 |

Their conclusion: *"Binary success achieves only 0.53 SRCC with EG,
indicating that task outcome alone is too coarse"* for quality assessment.
Reliability: ICC(2,1) = 0.88, ICC(2,K) = 0.99 with 10 expert annotators per
episode. AutoEval (a multimodal evaluator; AutoEval-S structured, AutoEval-P
CoT via SFT then GRPO with a hybrid content+format reward) reaches
**0.81–0.84 SRCC** under EG/RG protocols. Rank-guided weights calibrated by
a genetic algorithm on the training split, then frozen (no leakage).
Splits: 80/10/10 on EAS; 50-trajectory robustness subsets; **20 rollouts
per policy-task pair** for policy-level ranking.

**This is an independent argument for graded per-scene scoring — which is
exactly what N-SCORE monetizes into fewer rollouts.**

#### Other reference points

- **Accounting for Variance in Machine Learning Benchmarks** —
  arXiv:2103.03098. https://arxiv.org/pdf/2103.03098
- **Evaluation of bootstrap methods for coverage estimation and prediction
  accuracy with small samples** — *Communications in Statistics*, 2026.
  https://www.tandfonline.com/doi/full/10.1080/03610918.2026.2641163 —
  bootstrapping does not require large N and is a flexible alternative when
  normality cannot be assumed.
- **Paired bootstrap significance testing** — non-parametric; resample
  per-instance scores with replacement (commonly 10,000 resamples) and
  recompute the test statistic. Reference implementation:
  https://github.com/zrajabi/The-Paired-Bootstrap-Test; primer:
  https://bricksdont.github.io/posts/2020/12/statistical-significance-testing/
- **Prevailing (weak) community practice for contrast:** sim benchmarks
  report average success over 100 trials taking the max of the last 5
  checkpoints; real-robot evaluation commonly reports average over **10
  trials per task**, fewer under time pressure; most evaluations rely solely
  on binary success rate, omitting fine-grained action-quality scoring.
- **RoboMIND**, **GR00T N1** (arXiv:2503.14734), **RoboCerebra**
  (arXiv:2506.06677), **Benchmarking Massively Parallelized Multi-Task RL**
  (arXiv:2507.23172) — benchmark-side context.

### 4.4 The census-vs-sample caveat — the thing the literature does NOT address for us

**STEP, N-SCORE, and Clopper-Pearson all assume i.i.d. sampling from a
scenario distribution.** Our locked suites are **enumerated fixed scene
lists** evaluated near-deterministically (contain 12/12, stack 8/8 or 7/8,
pile 17/19, knock 12/12, K-F 12). That is a **census of a fixed suite, not a
random sample**, with two consequences:

1. **Clopper-Pearson is nearly vacuous here.** A 12/12 result gives roughly
   [0.735, 1.0] — an interval that conveys almost nothing, and whose
   population referent (a distribution we did not sample from) is
   ill-defined.
2. **Sequential-stopping machinery has nothing to stop early on.** When the
   suite is a census, there is no sampling process to truncate; STEP's
   value proposition (adapt N to problem difficulty) does not apply.

Anyone reporting anytime-valid CIs on a locked scene list is misusing the
instrument. The honest alternatives are paired within-suite tests
(§4.5) or moving to seed-band sampling (§4.5 item 5).

### 4.5 Six cheap adoptions for a project with N = 8–24 fixed scene suites

1. **Keep publishing the per-scene outcome table.** We already name PU_01,
   PU_06, PU_14, and the K-F shuffle. This directly satisfies 2606.04233's
   per-instance-outcome recommendation and is *stronger* evidence than any
   aggregate CI.
2. **Compare arms with paired exact tests on discordant scenes only** —
   exact **McNemar** / binomial sign test over the scenes where the two arms
   disagree. This is the correct test for our design (same scenes, both
   arms) and costs nothing. Adopt the **paired Wald** framing from
   2606.04233 for reporting.
3. **Bonferroni-adjust across the four gate suites** so an "all PASS" claim
   holds at a global level; use **Compact Letter Display** when comparing
   more than two executor arms (FSM vs. gF vs. policy_v3).
4. **Adopt a graded per-scene score alongside binary** — progress fraction,
   final predicate margin, and a phantom-vs-honest-decline label. Cheap, and
   it is the one change that both Eval-Actions (0.53 → 0.90 correlation with
   expert judgment) and N-SCORE (24–30% rollout savings over binary)
   independently endorse. It would also have rendered the retrieve ceiling
   quantitatively legible as "moves-and-undershoots vs. freezes" instead of
   requiring a video read.
5. **If we ever want real CIs or STEP:** stop reusing the locked list and
   **sample scenes from a seed band.** Then STEP applies as designed with
   α* = 0.05 and Nmax = 24, and it will *abstain* rather than force a
   verdict — which matches our honesty posture exactly.
6. **Blinding is our weakest link.** We have randomized-scene control and
   byte-identical control arms (genuinely stronger than most papers), but
   every gate read is made by an agent that knows which arm it is reading.
   Cheap fix: emit per-scene outcomes to a CSV with arm labels hashed, read
   the table, then unblind.

---

## 5. SYNTHESIS: what changed since early July 2026, and what it implies for the remaining phases

**Three papers published in the last three weeks land squarely on our
thesis, and they change the relative value of our remaining phases.**

**(1) The verification/certification niche just became a named subfield with
an explicit gap we already fill.** EV-WM (15 Jun) independently reinvented
predicate-grounded verification of latent rollouts — event states,
physical-feasibility and uncertainty terms, a conservative gate — and **did
not report false-accept rates.** The admissibility-ladder paper (8 Jul, RSS
Robot World Models workshop) argues that WM verdicts are inadmissible as
safety evidence until certified, and shows FVD anti-correlates with
action-following robustness. And the iKCE paper (7 Jul) demonstrates that a
DreamerV3 world model's imagined rollouts are **two orders of magnitude off
real physics** and — worse — that its consistency error is **flat across a
regime boundary where the policy's reward collapses**, i.e. the WM is blind
exactly where honesty matters. Our stack has the thing all three are
missing: a **calibrated, measured, 0-phantom accounting of when the world
model's verdict is trustworthy**, plus a factoring (analytic kinematics + WM
confined to free dynamics and release/settle) that iKCE just independently
validated as the right cut. **This is the highest-value publishable asset we
hold, and it is currently uncontested.**

**(2) F6 got cheaper to justify and less novel to run.** "Prediction over
reconstruction" (9 Jun) already shows prediction-based latents are more
action-relevant than reconstruction latents; V-JEPA 2's own 16 s vs. 4 min
planning-cost result is the standing efficiency argument; and Field AI's
GrndCtrl shows that even the "uncertainty-first" company is post-training a
generative Cosmos model rather than a latent belief model. So a plain
generative-vs-latent A/B is now partly answered by others. **But there is a
sharp, unoccupied version of F6:** run the A/B *under our honesty
instruments* — same suites, same `wm_verify`, same phantom accounting, same
refusal record — and report **phantom-success and honest-decline rates** for
both substrates, plus **iKCE and an admissibility-ladder level** for each.
Nobody has published that. That reframes F6 from "which WM is better"
(answered) to "which WM can be *certified*, and at what refusal cost"
(open, and exactly the question three July papers pose without answering).

**(3) F5 got substantially cheaper and its novelty moved.** Constrained
decoding is now free infrastructure (XGrammar as the default vLLM/SGLang/
TRT-LLM backend since March 2026, <40 µs/token), so the "emit a valid
predicate goal" half of F5 is a config change, not research. Ro-SLM shows an
8B distilled model hits 97.7%/70% on basic/advanced parsing but **punts on
refusal** (human oversight for ≥5-step tasks). RoboAbstention (19 May) shows
frontier VLMs abstain only 9–39% by default and **2.6% on ambiguous
referents**, that prompting can push this to ~94%, and — critically — **that
nobody reports over-abstention.** Our project already has calibrated refusal
with a measured record on both sides. So F5's scientific value is **not**
the parser; it's demonstrating that swapping `parse_goal` for a learned
front-end preserves a two-sided-calibrated refusal boundary, with the
RoboAbstention taxonomy (missing referent / ambiguous referent / physical
infeasibility / missing capability / false premise) mapped onto our existing
NO-PLAN / parse-refuse / too-heavy paths. That is a small, well-scoped,
publishable delta — and RSS SemRob is its venue.

**(4) On F4 acceptance.** MoP-JEPA (6 Jul) independently reproduces our
round-10 finding — MDNs "achieve high coverage but predict nonexistent
edges," i.e. they commit to invalid modes, matching our
mode-committed-freezing signature — and offers the one lever the
eleven-round ladder never pulled: **K hard-assigned heads with a
context-only router**, worth 0.85 vs. 0.02–0.09 on their held-out
transitions. That's one clean knob, and it targets exactly where our MDN
result localized the ceiling (observation/conditioning ambiguity resolved by
a router that sees context, rather than an action head that doesn't). But it
is a maze-graph result, not manipulation, and the retrieve ceiling has
already absorbed eleven rounds. **Recommendation: accept G3/G4
executor-bounded as planned** (FSM for retrieve steps, gF for grasp
families) and record MoP-JEPA's router as the named, cited candidate for
any future round — do not reopen the ladder now.

**Priority ordering.** Do the low-cost evaluation-methodology retrofit first
(paired McNemar on discordant scenes, Bonferroni across the four gates, a
graded per-scene score, blinded gate reads) — it is a few hours of work, it
upgrades every number we already have, and it is prerequisite to any
external writeup. Then close F4 executor-bounded. Then **prioritize
F6-reframed-as-certification over F5**: F5's technical core has been
commoditized while its novel remainder is small, whereas the
certification/admissibility question is wide open, three separate July 2026
papers are asking it, and our stack is the only one carrying the calibrated
phantom/refusal instruments needed to answer it. A cross-morphology
in-context-adaptation arc is the weakest option — LocoFormer (CoRL 2025)
plus Skild's four-pillar deployment flywheel plus a $14B war chest own that
ground decisively, and our single-arm 256px substrate cannot contest it.

---

## Addendum (2026-07-27, user-flagged): Ambient Diffusion Policy

[ambient-diffusion-policy.github.io](https://ambient-diffusion-policy.github.io/)
— trains a DIFFUSION policy on MIXED-QUALITY demo corpora by gating
where suboptimal data contributes: "noise-dependent data usage:
suboptimal samples can only contribute to training at high and low
diffusion times" (the Ambient-Diffusion corrupted-data idea ported to
actions). Needs per-source quality labels + per-datapoint usable
noise-interval annotation. Wins concentrate in sim-to-real (93.5 vs
84.5 co-train) and large heterogeneous OXE corpora (+33%); in the
single-domain mild-noise regime the gain is ~nil (99.5 vs 99.4).

**Assessed NOT applicable to the E-era as-is**: our policy corpus is
certified-and-successful FSM demos (no quality mixture — the teacher's
measured pathology is DETERMINISM, the opposite axis), our diagnosed
ceiling was observation aliasing (E1's remedy), and it is a
diffusion-head technique while our round-10 measurement + the
OpenVLA-OFT finding both say the head family is not the lever once
conditioning is rich. **Carried idea for E2 only**: if the queued
EE-drag human demos create a genuinely mixed-quality corpus, gate
WHERE each source contributes rather than pooling — the cheap
non-diffusion form is source-conditioned training (tag the source,
deploy on the high-quality tag), which is the co-training alternative
this paper benchmarks against.
