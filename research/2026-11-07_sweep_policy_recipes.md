# Policy-learning recipes sweep, window 2026-08-07 -> 2026-11-07

Scope: RL fine-tuning of VLAs/BC policies, self-improvement loops, specialist->generalist consolidation, multimodality heads, learned execution scaffolds, teacher-free data collection.

## Method and honesty caveats (read first)

- Tools: WebSearch (extended) plus WebFetch of arXiv abs pages. **Every CONFIRMED item below was confirmed from its arXiv abstract page only** (id, date, authors, abstract-level numbers). I did NOT read full texts. "Key numbers" are abstract-level and unreplicated.
- arXiv abs pages mostly did not list affiliations. "Lab" is given only when the page or author list identifies it. Otherwise "lab not listed".
- **The in-window evidence is thin and mostly low-prestige.** Many items are single-author, workshop-level, position papers, or have no quantitative abstract. No Physical Intelligence, DeepMind or Skild arXiv paper in the window surfaced. The only PI-adjacent item is a trade-press piece (see UNCONFIRMED).
- **No in-window paper directly explains negatives (1) or (3).** The closest explanatory items are quoted in the "Explains" section. One is out of window (June) and from LLMs, so treat it as analogy.
- Items outside the window are flagged "OUT OF WINDOW" and included only where they bear on a negative.
- Already-covered files were not re-read. I did not skim them. Check overlap yourself. The first-pass hits that predate the window (pi*0.6 / RECAP 2511.14759, SimpleVLA-RL ICLR 2026, pi-RL 2510.25889, WoVR 2602.13977, VLA-OPD 2603.26666, Learning While Deploying 2605.00416) are not summarized.

---

## A. Self-improvement loops and RL on frozen/BC policies

### A1. Beyond Imitation: Self-Improving Robot Policies via Off-Policy Q-Planning
- arXiv:2608.21204, 2026-08-21, Giridhar, Khandelwal, Collins, Georgiev, Garg (lab not listed). **CONFIRMED (abstract).**
- Method: keep a large BC visuomotor policy FROZEN. Train a small off-policy Q-function on the demos, then continue training it on the policy's own deployment rollouts, successes AND failures. At inference, sample several actions from the BC policy and take a single-step Q-weighted average. No auxiliary actor, no BC weight updates.
- Numbers: LIBERO-10 93->99% after 10 iterations. RoboTwin bimanual 83.8->91.4%. Real stack-cups 40->90% in 5 iterations. Real insert-wallet 25->80%. The key control: "SFT on successful rollouts alone" stalls at 55% (stack-cups) and 30% (insert-wallet). Compared against best-of-N, filtered SFT, IBRL, DSRL, DAWR. Authors claim it is the only one that improves stably from failures without an auxiliary actor.
- Relevance: the closest in-window analogue of the toy project's setting. Direct evidence for (1): filtered-SFT-on-own-successes is the baseline that stalls, and the fix leaves BC weights untouched. For (3): value-guided selection among the frozen policy's samples cannot swap basins, because the proposal distribution is fixed. For (4): it sidesteps averaging by selecting, not regressing. Mapping to the toy project: the "frozen population + learned selector over their samples" is already the deployed router. This paper suggests making the selector per-STEP (Q over action candidates) and training it on failures.

### A2. Reinforcement Learning for Real-Time VLA Policies (Real-Time EXPO-FT)
- arXiv:2609.18207, 2026-09-16, Dong, Hung, Sadigh, Finn (Stanford per author names, not listed on page). **CONFIRMED (abstract).**
- Method: a large VLA proposes action chunks. A lightweight edit policy, conditioned on the latest observation, makes fast reactive edits to the chunk. RL fine-tunes the edit policy (builds on EXPO-FT, 2605.25477, not fetched).
- Numbers: Kinetix best in 10/10 environments. Four real dynamic tasks, 10 min of online data, average 42->97%, no human intervention.
- Relevance: (3): the base chunk generator is not RL-updated, only a small residual head, so strategy basins are preserved by construction. For (5): the split "slow chunk proposal / fast reactive edit" is structurally close to the toy project's chunked policy plus a reactive correction. Scale caveat: tasks are dynamic, short, 4 real tasks.

### A3. What Does It Take For A Generalist Robot Policy To Adapt Using Minimal Data? (MiDAS)
- arXiv:2608.11363, v1 2026-08-11 (v3 2026-10-21), Kowshik, Venkataraman, Wang, Pant, Simchowitz, Kumar (Kumar's group per names, not listed). **CONFIRMED (abstract).**
- Method: offline-to-online RL from as little as ONE demo. BC from few demos plus value-based residual learning over frozen VLA representations. Three stated principles: (a) pretrained VLA representations support sample-efficient value learning, (b) residual policy learning learns corrective behavior, (c) "careful data balancing prevents exploration collapse."
- Numbers: abstract gives none for LIBERO/RoboCasa. Real bimanual YAM improves after about 6 h of online interaction.
- Relevance: principle (c) is the one to note for (1). It names "exploration collapse" under unbalanced data and prescribes data balancing, which resonates with the 8%-admixture poisoning. Abstract does not say what is balanced against what. Read the full text before using.

### A4. EXIMO: VLM Guided Exploration of VLA Policies
- arXiv:2608.19891, 2026-08-20, Sukhija, Groth, Shridhar, Hertweck, Bloesch, Wulfmeier, Abdolmaleki, Riedmiller (author list reads as Google DeepMind; affiliation not on page, inferred). **CONFIRMED (abstract), affiliation UNCONFIRMED.**
- Method: Explore (VLM planner splits the task into subtasks and the VLM+VLA collect an orchestrated dataset), Imitate (finetune VLA on that data), Optimize (residual off-policy RL). No numbers in abstract.
- Relevance: (5) and teacher replacement: a VLM-orchestrated subtask scaffold takes the place of a scripted teacher for data generation, then RL cleans up. Fits the finding that the hierarchy's value is as an execution scaffold. Unquantified.

### A5. Skill-Space Shooting for Autonomous Robot Policy Improvement
- arXiv:2609.38178, 2026-09-29, Rui, Wang, Huang, Gao (lab not listed). **CONFIRMED (abstract).**
- Method: a foundation model guides exploration of corrective behaviors composed from reusable short skills, and successful trials become training signal. No numbers in the abstract.
- Relevance: (1)/(5): corrections as short recurring skills is a candidate for a non-poisoning source of self data (short corrective segments rather than whole successful traces). Unquantified. Weak evidence.

### A6. ACCRUE: Continual Off-Policy RL for Robot Foundation Models
- arXiv:2610.18596, 2026-10-13, Kim, Lee, Narang, Guo (Narang is NVIDIA per earlier search note, page lists none). **CONFIRMED (abstract).**
- Method: carries lightweight actor and critic across tasks. The critic adapts only on current-task transitions. The actor is distilled toward cached targets using a few retained episodes from earlier tasks. Fixed visual features keep replay compatible with base-policy updates.
- Numbers: real-robot training time reduced 31.0-68.5%. Forgetting "near-zero" (no figure).
- Relevance: (3) and consolidation: a retained-episode distillation term is the explicit anti-basin-swap device, i.e. "keep old behavior pinned while adapting." Directly transferable as a consolidation regulariser. Scale caveat: contact-rich assembly sequences, small.

### A7. Robot self-improvement via human-video dynamics models
- arXiv:2606.21406, June 2026. **OUT OF WINDOW** (abstract seen in search only, not fetched). Success 40->81% over 7 real tasks and multiple backbones. Mentioned only for completeness. Not verified.

---

## B. World-model-as-simulator RL post-training (relevant to the toy project's WM)

### B1. WoVR+
- arXiv:2610.17922, 2026-10-13, Zhou, Jiang, Ma, ... Zhao (12 authors; lab not listed). **CONFIRMED (abstract).**
- Method: extends WoVR (2602.13977) with an interface-aligned multi-view world model, chunk-wise exploration noise, and stage-local imagined training (resets at stage entry, stage-specific rewards, local horizons). Clipped GRPO over groups of imagined rollouts.
- Numbers: +21.09% over SFT on RoboTwin. +16.7% across 6 real tasks. Phone packaging 30->75%.
- Relevance: (3): stage-local resets plus stage rewards is the closest published recipe to what the toy project's WM could do for policy RL. Hallucination-driven reward hacking is the named hazard, and the toy project's measured scorer-transfer negative (G3-a) is the same hazard.

### B2. MERL: Trust-Calibrated VLA Policy Post-Training with Evolving Imagination
- arXiv:2610.16517, 2026-10-12, Li, Qin, Zhou, Wang, Guo, Zhang (lab not listed). **CONFIRMED (abstract).**
- Method: online-updated simulator (world model plus reward proxy head). Simulator reliability sets the imagined-data ratio and horizon. Per-chunk trust weights replay and optimization.
- Numbers: 79.7% average on perturbed LIBERO-PRO. 10.9% faster than matched model-free control. 3 seeds. 80.0% on two real tasks from 50 demos each.
- Relevance: (3): per-chunk trust weighting is a ready-made hook for the project's finding that the WM judge is trustworthy for some units and not others (G3-a family-inverted dissociation). Scale caveat: modest gains over model-free.

### B3. WISE: world-model-guided imagination scheduling
- arXiv:2609.03681, 2026-09-03, Zhang, Zhao, Cheng, Pan, Zeng (lab not listed). **CONFIRMED (abstract).**
- Method: invoke imagination only at interaction-relevant states, with bounded short rollouts, score imagined futures by progress and completion signals, refine actions by relative outcome of candidates. pi0 and pi0.5 backbones. About 80% GPU saving vs full imagination. No success numbers on the page.
- Relevance: (3)/(2): candidate ranking by imagined outcomes is a DAgger-free relabeling signal. Low-value for the project unless the WM judge is rehabilitated.

---

## C. Reward / progress / failure signals and learned scaffolds

### C1. Backtrack: Lightweight Recovery for Frozen VLAs
- arXiv:2610.32941, 2026-10-23, Landeg, Tambe (lab not listed). **CONFIRMED (abstract).**
- Method: a small failure-prediction head (0.48-0.88% added params) trained only on outcome-labeled rollouts of the frozen policy, reading its internal representations. When failure probability exceeds a threshold, a controller pauses and retraces the arm's recent motion, then returns control to the unchanged policy to retry.
- Numbers: LIBERO-Long failure-rate reduction 19-48% across three VLAs, up to +7.4 points success. Short suites already 85-99%. All 12 SmolVLA MetaWorld configs improve.
- Relevance: (5): a learned execution scaffold (retry via learned failure head) that needs no teacher, no policy update. Uses the policy's own outcome-labeled rollouts, including failures, without touching the weights, which avoids the poisoning of (1). Matches the project's own E4 monitor lineage. Gains are small in absolute terms.

### C2. Do VLAs Know They Will Fail?
- arXiv:2610.32208, 2026-10-23, Rogers, Lin, Brown (lab not listed). CoRL 2026 workshop, non-archival. **CONFIRMED (abstract).** SAE features of OpenVLA activations predict task outcome before unrecoverable states. No numbers on page. Relevance (5): supports outcome-readable internal state, weak evidence.

### C3. ARS: Agentic Reward System
- arXiv:2609.34484, 2026-09-28, Hu, Lu, Zeng, ... Xu (8 authors; code under a "midea-ai" GitHub org, so Midea AI is an inference). **CONFIRMED (abstract), affiliation UNCONFIRMED.**
- Method: training-free progress estimator from a 27B VLM on offline trajectories: a subagent proposes an event timeline, a primary agent verifies and revises, then per-frame progress. Reports baselines assign spurious progress to wrong-object manipulation. No numbers on page.
- Relevance: progress estimator without a trained reward model, also usable to audit other reward models. For the toy project the sim already provides truth, so the value is the audit idea only.

### C4. Intrinsic Robot Rewarding (IRR)
- arXiv:2609.17115, 2026-09-15, Schaffer et al. (lab not listed). Position paper, TRL 4, no results. **CONFIRMED (abstract).** Reward = feature distance of outcome to a bank of successful-demo endpoints in the frozen VLA encoder space. Low relevance (no evidence).

### C5. Explicit Language Memory for Long-Horizon Planning in VLAs
- arXiv:2608.04765. **CONFIRMED but WITHDRAWN** (author states it was uploaded without co-author knowledge). Do not cite. Listed only so nobody later re-finds it.

---

## D. Consolidation, distillation, routing

### D1. Distillation for Efficient Multitask Manipulation Policies via CFM
- arXiv:2609.28107, 2026-09-23, Deshmukh, Mahdi, Heppert, Valada (Freiburg per author name, not listed). **CONFIRMED (abstract).**
- Method: distill single-task conditional-flow-matching experts into one multitask CFM policy by transferring velocity fields, combined with the original CFM demo objective. Fixed student size. RLBench. No numbers on the page. The search snippet quoted the paper as saying expert-generated trajectories further improve the multitask baseline but that "noise introduced by the expert policies still limits the final performance" (snippet, not verified on the abs page).
- Relevance: (4) and the toy project's consolidation target. The recipe is exactly specialist->generalist with a flow head plus an anchor on the original objective. It is the cleanest in-window match to "distill the population" but unquantified, and trained on demos-defined experts, not RL experts.

### D2. FastOPD: On-Policy Distillation for Lightweight VLA Deployment
- arXiv:2610.02832, 2026-10-02, Oh, Kim, ..., Ye (Jong Chul Ye's group per name, not listed). **CONFIRMED (abstract).**
- Method: distill a large VLA into a compact student on-policy, with a flow map for single-state teacher supervision plus a self-consistency objective.
- Numbers: LIBERO 84% of pi0.5 at 2 inference steps, latency -78.1%. RoboTwin 2.0 single-step +15.9 points over base student. Real-robot student distilled from MolmoAct2.
- Relevance: (2): on-policy distillation (student states, teacher labels) works here for generalist->compact. Does not address many-teacher consolidation. Compression use-case, not capability union.

### D3. Mixture-of-experts VLAs
- No in-window paper found. The nearest, "Emergent Compositional Skills in MoE VLAs" (arXiv:2607.20771, July 2026), is **OUT OF WINDOW** and was seen only in search snippets (LoRA-delta experts, one expert per forward pass on pi0/SmolVLA, LIBERO-10). **UNCONFIRMED beyond the snippet.**

### D4. SymVD (2608.29828, 2026-08-30)
- Teacher-student VLA distillation with equivariant actor-critic. Abstract only, no numbers, eess.SY. **CONFIRMED (abstract).** Low relevance.

### D5. Model merging of robot policies
- Searched explicitly. **Found nothing in window.** Only LLM multi-teacher OPD merging was mentioned in a curated list (not verified).

---

## E. Multimodality / action heads

### E1. ElevateHead: Decide Once, Then Commit
- arXiv:2610.34031, 2026-10-25, Tsung-Lung Yang (single author, lab not listed). **CONFIRMED (abstract).**
- Method: choose one strategy at a learned decision point, commit for the whole episode, expose the choice as an input. Premise (quoted): "A policy that re-decides at every step can waver between these ways mid-task."
- Numbers: controlled two-way task, sampling heads beat an averaging head by +0.72 success. Franka Kitchen (all four subtasks) 45.2% vs BeT 29.3%. Forced mode followed in 95% of successful episodes. Held-out block stacking: comparable to BeT, not better. First four design versions each fell below BeT on at least one held-out task. Author states the controlled-task trend "was not reproduced on the other tasks we ran." No real robot.
- Relevance: (4) and (5): a latched mode variable is the direct mechanism for the project's mode-blending and stream-oscillation (G2 r2 33x thrash) findings. Evidence is weak: single author, small benchmarks, mixed generalization. Treat as a design hypothesis only.

### E2. MARS Policy (2605.29766), Source-Lifted Flow Matching (2607.10206)
- Both OUT OF WINDOW (May, July). Only seen in snippets. Not summarized.

---

## F. Other items

- **Anatomy of a Closed-Loop Collapse** (arXiv:2609.23048, 2026-09-19, Fengze Jia, Ohio State; IROS ScaleInfra workshop poster). **CONFIRMED (abstract).** A distilled 8-layer Octo-Base student passes offline checks (teacher-ratio 0.996/1.000) but scores 0/72 closed loop vs 40/72 teacher. Failure is concentrated in transport (0% in every variant). Four standard fixes (continued training, in-domain offline data, command-level compensation, clamping the symptom) all stayed at floor. Replacing half the training stream with deployment-distribution teacher rollouts gave 18/36 vs 17/36 on held-out trials. Author claims existence, not universality; one case, simulated. Relevance: (2) and (1): offline metrics improve while closed loop does not (the same dissociation as the project's action metrics improving while closed-loop rates collapse in the earlier self-imitation arc), and only on-distribution rollouts repaired it. Note this is the opposite sign to the project's on-policy relabeling result (stable-but-worse), so it is a case where on-policy data helped.
- **Self-Evolving AI for Humanoids** (arXiv:2609.13236, 2026-09-02, Nguyen et al.). **CONFIRMED (abstract).** 30-page survey, four mechanisms (self-learning, self-adaptation, self-optimization, self-generation), proposes admissible self-evolution gated by a world-model verification gate. No numbers. Useful as vocabulary only.
- **UNCONFIRMED trade-press item:** AI Magazine, 2026-11-03, says pi0.6 uses RL to improve from experience, a warehouse partner ran a shift at 96.4% autonomy, and adding Weave's data to pre-training cut missed grasps 42% and interventions 50%. Seen in a search snippet only, not fetched, secondary source. Do not rely on it.
- **Not found in window (searched):** SimpleVLA-RL / RLinf successors with 2608-2610 ids, RECAP/pi*0.6 successors, reset-free autonomous learning with a progress estimator, FAST-tokenizer successors, MoE-routing VLA papers, policy-merging papers. This is a negative result of limited search depth (5 extended searches in these areas), not proof of absence.

---

## Explains negative (1) or (3)? Candidate passages

No in-window paper does so directly. Candidates, with their caveats:

1. arXiv:2608.21204 (in window). Evidence on (1), not an explanation: filtered SFT on successful rollouts alone "stalls at 55%" and "30%" on the two real tasks while Q-Planning reaches 90% and 80%. The paper's framing is that the failure data carries the signal and the BC weights should stay frozen. No mechanism tested for why SFT-on-successes stalls.
2. arXiv:2606.21090 (June 2026, OUT OF WINDOW, LLM code-gen REINFORCE, single author). Quoted from the abstract: collapse is "not cross-task catastrophic forgetting, but within-task policy over-optimization on a fixed distribution," and KL- and EWC-style constraints "do not prevent the collapse"; GRPO "raises the floor but does not remove the cliff." Pass@1 rises, peaks in tens of steps, then can drop near zero. Plausible analogy to (1): a rise-then-collapse trajectory under a self-generated, fixed distribution, mitigated by early stopping at the peak checkpoint. Transfer to BC-on-traces is untested. Note the toy project's seven excluded mechanisms plus the measured "stable-but-worse" DAgger result are compatible with a peak-and-decay dynamic that a single end-of-training evaluation would miss. Worth a cheap check: evaluate intermediate checkpoints of the 8%-admixture run, if saved.
3. arXiv:2609.23048 (in window). Offline action metrics improve while closed loop fails and only deployment-distribution data repairs it. Supports the "action metrics improve while closed-loop collapses" part of (1). It is a different setting (compression), so it does not explain admixture poisoning.
4. For (3) (RL swaps basins): nothing explains it. ACCRUE (2610.18596) and Real-Time EXPO-FT (2609.18207) are designs that avoid it (cached-target distillation anchor; RL only on a small residual head), which is indirect support.

---

## 1. The post-imitation learning signal, Nov 2026

What recipes demonstrably get a policy past its demonstrator, in this window's evidence:

1. **Value or critic over a FROZEN base policy's samples** (Q-Planning 2608.21204; EXPO-FT line 2609.18207; MiDAS 2608.11363 residual plus value on frozen features). Evidence: LIBERO 93->99, RoboTwin 83.8->91.4, real 40->90 / 25->80 (Q-Planning); real dynamic tasks 42->97 in 10 min (RT EXPO-FT). Scale: small models and tasks, 2-4 real tasks each, abstract-level, no independent replication, some from first-time authors. Direction is consistent across three groups, which is the strongest in-window signal.
2. **World-model-simulated RL with trust controls** (WoVR+ 2610.17922, MERL 2610.16517, WISE 2609.03681). Gains over SFT of +17-21 points, long-horizon 30->75. Caveats: gains are over SFT, not over a demonstrator; reward hacking by hallucinated success is the named risk; MERL's win over model-free is only 10.9% faster.
3. **Learned failure detection plus retry** (Backtrack 2610.32941): small, safe, up to +7.4 points. Does not exceed a demonstrator, it recovers failures.
4. **Foundation-model-orchestrated exploration then RL** (EXIMO 2608.19891, Skill-Space Shooting 2609.38178): promising but unquantified in the abstracts.

What does NOT show up as getting past the demonstrator: filtered SFT / self-imitation on own successes (the stalled baseline in 2608.21204), and whole-policy RL without an anchor (the anchored variants are the ones being published). Scale caveat across everything: LIBERO-class tasks or a handful of real tasks, abstract-level numbers, most authors unverified, several single-author or workshop papers. Nothing in the window is a frontier-scale replication of RECAP.

## 2. See "Explains negative (1) or (3)?" above.

## 3. Top 5 items most likely to change the toy project's approach (ranked)

1. **Q-Planning (2608.21204).** Frozen BC population plus a small Q trained on successes AND failures, action selection by Q-weighted averaging over sampled candidates. Maps onto the existing router (replace per-scene routing with per-step candidate scoring across population members), uses failure data, never updates BC weights (sidesteps negatives 1 and 3), and its SFT-on-successes baseline reproduces the project's negative (1) at real-robot scale. Read the full text first, especially how Q is trained under mode-blended proposals and whether the Q-weighted average itself blends modes.
2. **Real-Time EXPO-FT (2609.18207) plus the EXPO-FT line.** RL only on a small reactive edit head over a frozen chunk generator. Gives a basin-preserving RL form and matches the chunked-policy architecture.
3. **ACCRUE (2610.18596).** Actor and critic carried across tasks with a cached-target distillation anchor on retained episodes. Directly usable as the anti-basin-swap regulariser if the project returns to RL or sequential consolidation. Abstract only.
4. **Backtrack (2610.32941).** A learned failure head on the frozen policy's own outcome-labeled rollouts (including failures) driving retry. A teacher-free scaffold that uses self-experience without touching weights, consistent with the finding that scaffolding is where the value sits.
5. **Distillation of CFM experts into one multitask CFM policy (2609.28107)**, with ElevateHead (2610.34031) as a secondary design hypothesis. The first is the nearest published template for "distill the population" using a flow head with an anchor on the original objective (relevant to negative 4); the second offers a latched mode variable for the oscillation and blending problems. Both are weak evidence (no numbers on the abs page; single author, mixed generalization). Rank 5 is a hedge: cheap to test, low confidence.

Honorable mention, not ranked: the idea from 2606.21090 (out of window, LLM) to check for peak-then-collapse by evaluating intermediate checkpoints on the self-imitation runs.
