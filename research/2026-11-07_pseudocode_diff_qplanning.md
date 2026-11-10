# Pseudo-code diff: Q-Planning (arXiv 2608.21204) vs our R5-recipe policy

**Date:** 2026-11-07 (R6 design input; SPEC §7 names this paper as one
of the candidate R6 forms). This is a fidelity contract, not a
recommendation. Sibling docs cover the other two candidate RL forms
(EXPO-FT, ACCRUE), and the R6 design of record chooses between them.
This doc describes **one** method faithfully and maps it onto our code.
**Method:** the standing paper-pseudo-code diff protocol (format per
`2026-08-20_pseudocode_diff_r1_methods.md`). Paper claims carry their
section, equation or algorithm number and a short verbatim quote.
Anything not stated in the text is marked **[INFERRED]**. Arithmetic
I derived from stated values is marked **[DERIVED]**.

---

## 1. Sources

| Item | Value |
|---|---|
| Paper | "Beyond Imitation: Self-Improving Robot Policies via Off-Policy Q-Planning". Giridhar, Khandelwal, Collins, Georgiev, Garg (Georgia Tech). |
| ID / version | arXiv:2608.21204**v1** [cs.RO], 21 Aug 2026. `https://arxiv.org/html/2608.21204` and `…/2608.21204v1` returned the same bytes (HTTP 200, 264,621 B). `…v2` returned 404, so v1 is the only version. |
| Read | 2026-11-07. Full text read: abstract, §1–6, Tables 1–4, Figure captions, Appendices A–F. Fetched with curl and converted HTML→text with a stdlib parser (`python3 -I`). WebFetch was not used for the body. |
| Not read | Project page `varungiridhar.github.io/qplanning` and any code release (none is cited in the text). Figure 2/3/4 **plots** are images: only caption and body-text numbers are available, so per-iteration curves are not extractable. |
| Cited dependencies (not read here) | Q-chunking [45] Li, Zhou, Levine (NeurIPS 38); HL-Gauss [44] Farebrother et al. arXiv 2403.03950; FastWAM [5] arXiv 2603.16666; V-GPS [29]; DSRL [33]; IBRL [41]; DAWR = DPPO paper's AWR baseline [42]; concurrent BC-to-Q [43] arXiv 2605.05172. |

---

## 2. Reference pseudo-code (verbatim-anchored)

### 2.1 Problem setting (§3.1). VERIFIED

- Sparse terminal reward: "sparse terminal reward $r_t\in\{0,1\}$ that is
  1 only on the timestep at which the task is completed successfully".
- BC outputs chunks: "outputs an action chunk $a_{t:t+H}$ … of length H
  at each planning step".
- Data: "a dataset $\mathcal{D}_{BC}$ of successful demonstrations used
  to train $\pi^{BC}$".
- Constraint: "we never re-collect demonstrations and never update
  $\pi^{BC}$".

### 2.2 Q-function (§3.2, Eq. 1, App. A, App. B)

```
# VERIFIED
z_vis = E_vis_phi(o_t)        # "uses DinoV2"   (own encoder, pretrained)
z_txt = E_txt_phi(lang)       # "uses T5"
# "parameter-disjoint from the BC policy" (§3.2); "its own DinoV2 [20] and T5 [21] encoders" (§1)
logits = Decoder_phi(queries = embed(a_{t:t+H}),        # "candidate action chunk as a
                     memory  = [z_vis ; z_txt])         #  sequence of query tokens"
                                                        # "transformer decoder that cross-attends"
Q = sum_b v_b * softmax(logits)_b                       # Eq. 1; B = 101 bins on [0,1] (App. B)
# scores a WHOLE CHUNK: "treat the length-H action chunk as a single super-action" (§3.2)
# sizes (App. B): "DinoV2 ~300M, T5 ~220M, transformer decoder ~500M", total "approximately 1B"
# HL-Gauss "kernel width matched to bin spacing" (App. B)
```

- **VERIFIED:** the Q inputs are images, language and the action chunk.
  Real robot: "RGB images from three cameras … shared by the BC policy
  and the Q-function" (App. F).
- **[INFERRED] / unstated:** whether proprioception enters Q (it is never
  mentioned). How decoder outputs over H query tokens are pooled to B
  logits (CLS token, mean, or last token). Decoder depth and width.
  Whether the DinoV2/T5 encoders are fine-tuned or frozen during Q
  training. "Own encoders" plus "only Q is updated" suggests the full
  ~1B is trainable, but the text never says so.

### 2.3 TD target and loss (§3.2, Eq. 2, App. B, App. C)

```
# VERIFIED
sample (o_t, a_{t:t+H}, r_{t:t+H}, o_{t+H}, a_{t+H:t+2H}) from buffer D
# D initialised to D_BC; later "expanded with online rollouts" (§3.2)
y = sum_{t'=0}^{H-1} gamma^{t'} r_{t+t'} + gamma^H * Q_target(o_{t+H}, lang, a_{t+H:t+2H})
# bootstrap action = NEXT BUFFER CHUNK, not a planner/BC query:
#   "we do not query pi_BC for a bootstrap action: we use the next chunk
#    a_{t+H:t+2H} directly from the buffer" (§3.2)  -> SARSA-style policy evaluation, no max
# loss: Eq. 2 is written as squared error, but "In practice we do not minimise this squared
#   error directly: … we project the scalar target onto the bin grid and minimise the
#   cross-entropy" (§3.2)  -> CE(logits, HLGauss(y))
# failures: "A failed rollout is simply an all-zero-reward trajectory whose terminal chunk
#   does not bootstrap, pinning its target to zero." (§3.2)
# target net: EMA  phi_bar <- eta*phi + (1-eta)*phi_bar,  eta = 0.005 (Alg. 1, App. B)
# opt: "AdamW with learning rate 3e-4" (App. B); gamma = 0.99 (App. B)
# App. C: planner-selected bootstrap "tried … and observed no gain"
```

- **VERIFIED claim, my caveat:** "the target remains an unbiased estimate
  of $Q^{\pi^{BC}}$" holds only while the buffer is demo-only, so that
  the next buffer chunk comes from the same distribution π_BC imitates.
  After online data is mixed in, the target estimates the value of the
  **mixture of behaviours that produced the buffer** (demos plus planner
  rollouts from every past iteration). App. C acknowledges this drift
  and calls it a feature: "the shifted target effectively bootstraps
  from planner-selected actions".
- **Unstated:** batch size. Whether chunks are cut at every timestep or
  only at replan boundaries. How a 32-step chunk is cut from a rollout
  whose planner executed only 10 or 24 steps of each planned chunk (see
  §9). Whether timeouts count as terminal. The text implies they do:
  "failed rollout … terminal chunk does not bootstrap".

### 2.4 Inference: Q-weighted average (§3.3, Eq. 3, App. B, App. E)

```
# VERIFIED
every replan:
  a^(n) ~ pi_BC(o_t, lang),  n = 1..N        # "truncated 3-step flow-matching pass"
                                              # (App. B: "3 flow-matching denoising steps
                                              #  (rather than the default 10)")
  q^(n) = Q_phi(o_t, lang, a^(n))             # one batched pass; encoders run once per step
  w^(n) = softmax_n(q^(n) / lambda)           # Eq. 3; lambda = 1 (App. B)
  a_bar = sum_n w^(n) a^(n)                   # AVERAGE, not selection
  execute a_bar[0:k]; replan                  # k = 10 of H=32 (LIBERO), 24 of 32 (RoboTwin),
                                              # full H=30 open-loop on the real robot (App. B, F)
N = 64 (LIBERO), 32 (RoboTwin)                # App. B
```

- **[DERIVED] (load-bearing for §4.5):** Q lies in [0,1] (bins on [0,1]),
  and λ = 1. So the logit spread across candidates is at most 1, and
  any two weights differ by at most a factor of **e ≈ 2.72**. With
  N=64, no single candidate can carry more than e/(e+63) ≈ **4.1%** of
  the weight; uniform weighting gives 1.6%. Figure 3 reports executed-chunk
  Q in roughly 0.26–0.63 and shows candidates scattered at each step.
  Within-step spreads are therefore likely ≤0.3, which gives weight
  ratios ≤1.35. **As configured, the executed chunk is a mildly
  Q-tilted mean of the BC draws.** The paper never states this, never
  sweeps λ, and never ablates "uniform mean of N draws, no Q". The
  offline and self-improved gains therefore cannot be split into
  "ensemble-mean of BC samples" versus "Q tilt".
- **Mode handling, VERIFIED:** the paper describes multimodality as a
  benefit: "flow-matching draws are multi-modal, so the N candidates
  cover distinct action modes" and "any behaviour the BC head can
  produce with non-negligible probability is a candidate the planner
  can select and the loop can amplify" (§3.3). **It does not discuss
  what averaging across modes produces.** No text addresses mode
  blending.
- **Argmax variant exists as a baseline:** "Best-of-N (same
  self-improvement loop, argmax selection instead of the weighted
  average)" "plateaus at 95%" against 99% for the average on LIBERO-10
  (§4.3 Q3). This is one seed and one suite, with n = 200 episodes per
  point [DERIVED: 10 tasks × 20].

### 2.5 Self-improvement loop (§3.4, Algorithm 1, App. B)

```
# VERIFIED (Algorithm 1)
D <- D_BC
pretrain Q on D_BC: 12k steps (LIBERO) / 45k (RoboTwin), 4x H200,
   "until per-task Q-values converge" (§4.1)
for iteration i = 1..I:                  # I = 10 sim, 5 real
  for task k, episode j = 1..M:          # M = 100/task sim, 20/task real
    run planner (Eq. 3) to episode end; append FULL episode (success or failure) to D
  for s = 1..S:                          # S = 200
    minibatch: "half from the original demonstrations and half from the accumulated
                online rollouts" (App. B)
    update phi by Eq. 2 (HL-Gauss CE); EMA target update
# BC frozen "for all S steps and across all iterations" (App. B)
```

- **[DERIVED] budgets:** online Q gradient steps total S·I = 200×10 =
  **2,000** (sim), against 12k–45k pretraining steps. Per LIBERO suite,
  rollouts total M·tasks·I = 100×10×10 = **10,000 episodes**. RoboTwin:
  100×47×10 = **47,000**. Real: 20×5 = **100 rollouts per task** on top
  of 100 demos.

### 2.6 What "SFT on successful rollouts alone" is (App. F; §4.3). VERIFIED

- Real robot: "The SFT comparison in Fig. 4 **fully fine-tunes the
  policy on the successful rollouts collected under the same episode
  budget, discarding failures**" (App. F).
- Sim ("Filtered SFT"): "re-imitating only successful rollouts" (§4.3).
- **Unstated:** which policy collects the SFT rollouts (the SFT policy
  itself, iteratively, or the planner). Whether the original demos are
  mixed into the SFT set. SFT learning rate, epochs and starting
  checkpoint (presumably the frozen-BC weights).

---

## 3. Our current pseudo-code (from the code)

```
# --- trunk (toy_wm/train/trunk.py) ---
frames o_t, o_{t-1}: 64x64x3 /255                    dataset.py:23-26 (norm_pixels)
proprio (eff_x, eff_z, grip_prev, latched), coords/32-1   dataset.py:29-34
conv 3x[3x3 s2, GroupNorm, ReLU] -> 64ch@8x8          trunk.py:55-59
SpatialSoftmax-32 -> keypoints [K,2] per frame        trunk.py:14-36, 60
cond = MLP([kp_t, kp_tm1, proprio_mlp(p)]) -> 128-d   trunk.py:61, 65-67, 81-89
  (+ task/stage/channel embeddings concatenated)      model.py:186-206
aux head (ssm_aux): cond -> 8 attribute targets,
  L1+BCE, weight AUX_W=0.1, train-only                model.py:33, 96-98, 229-238
params [measured today]: trunk 0.134M; dp head 1.54M (total 1.68M); l1 head 0.36M (total 0.50M)

# --- DP head (toy_wm/train/heads/dp.py) ---
1D FiLM U-Net over [B,3,16]                           dp.py:50-79
train: DDPM-100, squaredcos, eps-pred MSE, NO mask    dp.py:99-111
sample: FULL DDPM-100 ancestral, fixed_small variance,
  fresh noise every step, x0 clamp [-1,1]             dp.py:114-131
  (DDIM-10 exists ONLY in the web twin:               web/lib/policy.ts:122-145;
   the Python lab sampler has no DDIM path — the memo's "DDIM-10 deploy" is the web default)

# --- deploy (toy_wm/train/policy.py) ---
load EMA weights                                      policy.py:93-94
every exec_horizon = horizon//2 = 8 steps:            policy.py:95, 142-143
  gen seeded from seed_from_path("sample/{seed_path}/{replan_count}")   policy.py:122-124
  chunk = model.sample_chunk(...)  (ONE sample, B=1)  policy.py:133-135; model.py:241-249
  buffer = chunk[0, 0:8]                              policy.py:137
per step: grip binarized at >0.5                      policy.py:146
rollout clips dx,dz to [-1,1]                         rollout.py:97-98

# --- episode / truth (toy_wm/data/rollout.py, toy_wm/eval/truth.py) ---
t_max = 150 (single-stage) / 300 (two-stage)          rollout.py:65; constants.py:111-112
terminate on tracker.update(priv) -> "success_hold"   rollout.py:104-107
success = |x-goal|<=tol_success(3.0) AND speed<=v_settle(0.5)
          for hold_steps(10) consecutive steps        truth.py:32-40; constants.py:108-110
  conjunctive (all goals) / place (elevated) variants truth.py:64-78, 91-97; factory 100-126
recorded per episode: obs, proprio, EXECUTED actions (binarized grip), priv_state, success,
  termination, t_success                              rollout.py:28-44, 121-137

# --- data / training (toy_wm/train/dataset.py, train.py) ---
success-only filter at load (failures DROPPED)        dataset.py:142
chunks cut at EVERY t, H=16, repeat-last tail pad
  + valid mask                                        dataset.py:105-115
AdamW 1e-4 (0.95,0.999) wd 1e-6, cosine+warmup,
  batch 64, 60k steps, DP-EMA power 0.75              train.py:27-41, 150-158, 174-175
```

---

## 4. THE DIFF: what a port onto the R5 recipe requires

### 4.1 Q architecture and inputs relative to our trunk

| Option | What it is | Fidelity | Notes |
|---|---|---|---|
| **Q-A (faithful)** | Separate Q trunk: a fresh clone of `Trunk` (trunk.py:42-89), from scratch, parameter-disjoint from the policy. Plus an ACT-style transformer decoder: 16 action tokens (Linear(3→d)+pos-emb) as **queries** cross-attending to memory = [64 keypoint tokens (2 frames), proprio token, task/channel token]. The memory construction already exists in act.py:35-38, 54-59. Pool → Linear → B logits. | Matches §3.2 "own encoders" + "action chunk as query tokens". | DinoV2/T5 → scratch CNN + learned task embedding (forced by SPEC §3 "No pretrained models"). Size ≈ 0.134M trunk + ~0.3–0.5M decoder (d=128, 2 layers), giving a Q/policy ratio ≈ 0.3–0.4 against dp 1.68M. The paper's ratio is ~1B / "multi-billion". |
| Q-B (recorded alternative) | Frozen policy features (`cond`, 128-d, or the keypoint tokens) as Q memory; train only the decoder. | **Not in paper.** The paper argues disjointness for safety: "failures in one network cannot corrupt the other" (§3.2). A frozen shared trunk is not corrupted either, but this variant was never tested. | Cheaper and reuses the binding-aware trunk (R4.5 aux). Risk: the policy trunk was trained to serve action prediction, and value-relevant features such as settle state and velocity may be discarded. Probe the value signal before relying on it. |

Additional deltas:
- **Attribute binding (R5 §2.1) applies to the Q trunk too.** A scratch
  Q trunk trained only by TD gradients is in the same position as the R4
  policy trunk trained only by action gradients. That trunk never
  installed binding. **[INFERRED risk]** Q-A therefore likely needs the
  same `ssm_aux` reconstruction head (model.py:96-98, 229-238). On
  rollouts its labels come from the scene spec (dataset.py:177-199).
  This is train-only supervision, the same sanction as R4.5, but it
  is a new use on a critic and needs one line in the design of record.
- **Proprio in Q:** our proprio carries `latched` and `grip_prev`, which
  are not reliably visible at 64 px. The paper's Q has no stated proprio
  input. **Delta: include proprio** (observable, policy-side input, so A7
  is clean).
- **Value features need velocity:** success requires settle
  (speed ≤ 0.5 for 10 steps, truth.py:35-40). The 2-frame stack gives Q
  the same motion cue the policy has. No change is needed beyond keeping
  T_o=2.
- **Pooling to logits:** unstated in the paper. Pin one choice (a CLS query or a mean-pool of
  the 16 decoder outputs). Recorded as an ambiguity (§9).

### 4.2 Chunk-level Q vs our exec-8 receding horizon

The paper scores the **full planned chunk** (H=32) but executes 10 or 24
steps (App. B). Its training "chunk" is the next H **buffer** actions
(Eq. 2). For a rollout, the executed sequence is a concatenation of
prefixes from different planned chunks, so a training window rarely
equals any chunk Q will score at inference. The paper does not address
this mismatch. Two ports:

| Variant | Q input | TD step | Matches | Cost |
|---|---|---|---|---|
| **C16 (faithful)** | Planned 16×3 chunk at inference. Windows of 16 executed actions at train. | r_{t:t+16}, γ^16, bootstrap Q(o_{t+16}, a_{t+16:t+32}) | Eq. 2 with H=16 | Steps 9-16 of every candidate are scored but never executed. Q learns "value if these 16 run" and is queried for "value if 8 run, then replan". |
| C8 (recorded alternative) | Only the 8-step executed prefix of each candidate | r_{t:t+8}, γ^8, bootstrap Q(o_{t+8}, a_{t+8:t+16}) | What actually executes; aligns with replan boundaries | Not the paper's H. Halves the horizon shrink (Q-chunking's stated stabiliser, App. B "Training stability"). T≤150 → ≤19 bootstraps/episode vs ≤10 for C16. |

Episode-length arithmetic [DERIVED]: the paper's LIBERO-10 episodes run
about 224–274 steps with H=32, which is ~7–9 chunk-bootstraps per
episode. Ours: T≤150 at H=16 gives ≤10 (C16) and T≤300 two-stage gives ≤19.
The effective bootstrap depth is comparable under C16.

Window sampling: the paper does not say whether t ranges over every step.
Our dataset cuts at every t (dataset.py:110-115). **Pin:** every t for
demos (paper-agnostic, more data), and every t for rollouts too. Record
that rollout windows starting mid-chunk mix two planned chunks.

### 4.3 Sampling N chunks from our DP head

- `PolicyModel.sample_chunk` already accepts batched `cond`
  (model.py:241-249; dp.py:114-131). Port: compute the trunk once, then
  `cond.expand(N, -1)`. The paper does the same: "encoded once per
  planning step" (§3.3).
- **Seeds:** today one generator per replan (policy.py:122-124). Port:
  per-candidate seeding `seed_from_path(f"sample/{seed_path}/{replan}/{n}")`.
  This keeps candidate n reproducible regardless of N and keeps the
  rollouts deterministic (R5 §1 determinism).
- **Sampler choice (paper: truncated 3-step FM "preserves sample
  diversity").** Our lab sampler is **DDPM-100 ancestral**, which injects
  noise at every step (dp.py:125-128). That is the maximum-diversity
  setting, so it already plays the paper's "diverse draws" role, and the
  latency budget is irrelevant on our sim. A DDIM-k Python sampler does
  not exist (web only, web/lib/policy.ts:142-145). Porting one is
  needed only if latency or a "truncated" analogue is wanted.
  **Faithful translation = keep DDPM-100.** A few-step DDIM is a recorded
  knob, not a requirement.
- Cost [DERIVED, order-of-magnitude]: N=32 at B=32 × 100 U-Net steps ×
  ≤19 replans per 150-step episode ≈ 1.9k batched U-Net forwards per
  episode, plus the Q passes. This is CPU-feasible and parallel across
  episodes.
- **Diversity at our endgame is unmeasured.** Demos are from a
  deterministic teacher with noise 0.0 (R5 §1). The DP head's
  conditional spread at stop/hold states may be tiny. Everything in
  §8(a) depends on it. Measure it before funding (§9).

### 4.4 The weighting formula on 16×3 chunks

```
q   = Q(o_t, a^(n)) in [0,1]                 # HL-Gauss expectation, B bins on [0,1]
w   = softmax(q / lambda)                    # paper lambda = 1
a_bar[k, d] = sum_n w_n a^(n)[k, d]          # k=0..15, d in {dx, dz, grip}
execute a_bar[0:8]; grip binarized >0.5 (policy.py:146) -> a WEIGHTED MAJORITY VOTE on grip
```

- dx, dz: averaging stays in [-1,1] (a convex combination). The rollout clip at
  rollout.py:97-98 is unchanged.
- grip: candidates are continuous in [-1,1] (dp.py:131). The average is
  binarized at 0.5, which makes the grip decision a Q-weighted vote. Q's
  training actions are **executed** actions with binarized grip
  (rollout.py:93-99; policy.py:146). Q therefore scores continuous-grip
  candidates after training on {0,1} grip, a train/score distribution
  shift on one of 3 dims. **Pin one:** binarize the candidate grip
  before scoring (my proposal), or train Q on raw head outputs (which
  requires logging them).
- λ translation: the paper's λ=1 against Q∈[0,1] gives near-uniform
  weights (§2.4 [DERIVED]). A faithful port keeps λ=1, and the result
  is ≈ mean of N DDPM draws. Any λ change is a deliberate delta.

### 4.5 MODE BLENDING

**The issue.** Our demonstrators are multimodal at exactly the places
the DP head earns its keep. Examples: two-stage order (R2) and push vs
carry by geometry (R4/4.5, dp 63% vs l1 50%, R5 §1). Suppose the N draws
split between mode A (e.g. "push left object first") and mode B ("right
first"). Then Σ w a is a chunk that lies **between** the modes. It can
be off both modes and inside neither's training support. The paper
itself names that failure for MPPI: "chunks outside Q_φ's training
support, so the planner over-weights candidates with spuriously high
Q-values" (§4.2).

**[DERIVED] At λ=1 the weights are nearly uniform** (max ratio e).
The faithful port thus computes ≈ the **mean** of the DP head's draws.
**Prediction:** on multimodal families the faithful port moves the DP
policy toward the deterministic-mean head (l1) regime, which our ladder
measured as worse in exactly those regimes. On unimodal families
(R1, R3 where dp ≈ l1) averaging is benign and may act as an ensemble
denoiser.

**What the paper says:** it presents multimodality only as a benefit
(§3.3) and never discusses blending. Its benchmarks are teleop demos.
Whether LIBERO/RoboTwin states pose multimodal decisions of our kind is
not analysed. The only selection-style evidence is Best-of-N (argmax)
at 95% against 99% for the average (LIBERO-10, single seed, §4.3). That
favours soft over hard selection under the paper's conditions,
plausibly because argmax over N=64 exploits Q-error ("winner's curse").
That conclusion is my inference, not the paper's.

**Recorded alternatives (none are in the paper except argmax):**

| ID | Rule | Executed chunk on-support? | Paper evidence |
|---|---|---|---|
| M0 | Faithful: softmax(q/1) average | No (convex hull) | Main method |
| M1 | argmax_n q (Best-of-N) | Yes | Baseline, 95% vs 99% (§4.3) |
| M2 | Sample n ~ softmax(q/λ), execute a^(n) | Yes | None |
| M3 | Low λ (e.g. 0.02–0.05 for Q∈[0,1]) average | Approx. (→ argmax as λ→0) | None (no λ sweep) |
| M4 | Mode-aware: cluster draws (e.g. k-means on the 8-step prefix endpoint), pick the cluster by weighted Q, average within the cluster | Yes (within a mode) | None |

A port that wants the paper's method runs M0. The design of record
decides whether a second selector is pre-registered as a recorded arm.
This doc does not choose.

### 4.6 TD targets with our chunked actions and truth

```
windows from buffer episodes (demos + rollouts), H=16 (C16) [or 8 (C8)]:
  r_{t+k} = 1 iff t+k == t_success (rollout.py:104-107), else 0
  if window contains termination (success or timeout):
      y = sum_k gamma^k r_{t+k}                       # no bootstrap ("terminal chunk does not bootstrap")
  else:
      y = sum_k gamma^k r_{t+k} + gamma^H Q_bar(o_{t+H}, p_{t+H}, a_{t+H:t+2H})
  next-window actions past T: repeat-last pad (dataset.py:114) is IRRELEVANT once the
      no-bootstrap-at-terminal rule applies — but the next window must exist: require t+H < T
      or treat as terminal
loss = CE(logits(o_t,p_t,a_{t:t+H}), HLGauss(y; B bins on [0,1], sigma ~ bin width))
```

- **Timeouts:** the paper treats failures as terminal with zero value. Our
  episode clock (t_max 150/300, rollout.py:65) is **not** in the
  observation. A state near timeout and a fresh state look identical,
  so the zero-at-timeout target is non-Markov in Q's input. The
  faithful port follows the paper (terminal = 0). The alternative is to
  add a time feature to Q's input. That is a non-pixel input and needs
  an argument (§7).
- **Discount:** γ=0.99 per env step. Our success arrives at
  t_success ≤ 150 (or ≤ 300). Value at t=0 for a 150-step success is
  0.99^150 ≈ 0.22, and for 300 steps ≈ 0.05 [DERIVED]. On 101 bins over
  [0,1], two-stage early-episode values are compressed into ~5 bins.
  **Flag:** γ=0.99 is faithful. γ ≈ 0.995–0.997 would keep early values
  resolvable at T=300, but that is a delta.
- **Success semantics:** our reward step already includes the 10-step
  settle hold (truth.py:32-40). A chunk that overshoots or never settles
  earns 0. This is exactly the endgame residual's signal (§8a).
- **Loader:** dataset.py:142 drops failures. A Q loader must keep them,
  plus `termination` and `t_success` (rollout.py:37-39), and must
  not reuse the success-only filter.

### 4.7 Data / iteration loop on our machinery

```
D_demo = the R5-recipe corpus for the target family (the corpus the frozen policy was
         trained on — paper: "the same successful demonstrations")
pretrain Q on D_demo                         # paper: 12k/45k steps "until converge"
for i in 1..I:
  collect M episodes/family with policy "qplan:<policy_ckpt>,<q_ckpt>" (new PixelPolicy
     wrapping CheckpointPolicy: N draws -> Q -> Eq.3), seed namespace DISJOINT from suite/*
     and from demo namespaces (CLAUDE.md iron rule; SPEC §7 A7 "reward-generating scenes
     are never suite scenes")
  20+20 video protocol on the collected rollouts (CLAUDE.md "No videos -> no trust")
  S Q-steps, minibatch = 1/2 demo windows + 1/2 online windows (App. B), EMA target
eval: suite census with the same qplan policy (per-scene truth rows; paired McNemar vs
      the frozen-policy rows) — NOT the collection episodes (the paper's real-robot
      curves ARE collection episodes, App. F)
```

### 4.8 Hyperparameters: theirs → our translation

| Param | Paper (source) | Our faithful translation | Flag |
|---|---|---|---|
| H (Q chunk) | 32, inherited from BC (App. B); real 30 (App. F) | 16 (= our T_p, model.py:14) | scale-matched (same "inherit BC horizon" rule) |
| exec k | 10/32 LIBERO, 24/32 RoboTwin, 30/30 real (App. B, F) | 8/16 (model.py:15) | unchanged recipe |
| N | 64 LIBERO, 32 RoboTwin (App. B) | 32 (cheap; 64 also cheap) | the paper chose N for latency; we have no latency constraint |
| λ | 1 (App. B) | 1 | **see §4.5**: near-uniform weights |
| γ | 0.99 (App. B) | 0.99 | **flag** for T=300 compression (§4.6) |
| B, range | 101 bins on [0,1] (App. B) | 101 on [0,1] | — |
| HL-Gauss σ | "matched to bin spacing" (App. B) | σ = 0.01 | ambiguous: equal to spacing, or the HL-Gauss paper's 0.75× ratio? |
| Q opt | AdamW 3e-4 (App. B) | AdamW 3e-4 | batch unstated → 64 (our recipe) [INFERRED] |
| target EMA η | 0.005 (App. B) | 0.005 | — |
| Q pretrain steps | 12k / 45k, 4×H200 (§4.1) | ~12k at batch 64 (corpus ~10² demos/context) | scale [INFERRED]; "until converge" is unpinned |
| M | 100/task sim, 20/task real (App. B) | 100/family (or per task-context) | — |
| S | 200 (App. B) | 200 | at unknown batch; the online-step budget is tiny vs pretrain (§2.5) |
| I | 10 sim, 5 real (§4.3, §4.4) | 10 | — |
| minibatch mix | ½ demos, ½ online (App. B) | ½ / ½ | — |
| sampler | 3-step FM (vs default 10) (App. B) | DDPM-100 (dp.py:114-131) | §4.3 |
| Q size | ~1B (App. B) vs "multi-billion" BC | ~0.5M vs 1.68M | ratio-matched-ish |
| encoders | pretrained DinoV2 + T5 | scratch CNN + learned task emb | **forced** (SPEC §3) |

---

## 5. Compute / sample budgets and base-policy scale (exact sources)

| Item | Value | Source |
|---|---|---|
| Base policy | FastWAM, "publicly-released … weights, frozen throughout"; "multi-billion-parameter" (exact count not given) | §4.1, §5 |
| BC training data | "the same successful demonstrations that FastWAM was trained on (no additional data)" | §4.1 |
| Q size | ~1B (DinoV2 ~300M, T5 ~220M, decoder ~500M) | App. B |
| Q pretrain | 12k steps LIBERO, 45k RoboTwin, 4×H200 | §4.1, App. B |
| Online loop | M=100 eps/task/iter, S=200 Q steps/iter, 10 iters (sim) | §3.4, App. B, §4.3 |
| Online rollouts [DERIVED] | 10,000 per LIBERO suite; 47,000 RoboTwin; 100/task real | from above |
| Online Q steps [DERIVED] | 2,000 total (sim); 1,000 (real) | S × I |
| Eval | 20 episodes/task; LIBERO capped at 540 steps (vs FastWAM paper's 700) | §4.1 |
| Real robot | 2× 6-DoF YAM arms, 3 cameras, H=30 @30 Hz full-chunk open-loop, RTX 5090; 100 demos/task; 20 eps/iter × 5; human does resets + per-episode success label | App. F |
| Latency | N=64: 640 ms (LIBERO strict, L40S); N=32: 400 ms (RoboTwin); BC 10-step: 646/640 ms; encoders 23–27 ms; decoder ~2–3 ms/candidate | Table 4, App. E |
| Not given | GPU-hours for the loop, batch size, number of seeds (no seed count or CIs reported anywhere) | — |

Our side: rollouts are CPU-sim, policy 1.68M (dp), Q ≈ 0.5M. The
paper's budget **shape** is 10³–10⁴ rollouts per suite and ~2k online Q
steps. At our scale that is hours of CPU per family plus minutes of Q
training. The new envelope is named at the R6 launch gate (SPEC §7).

---

## 6. Ablations, negatives, limitations, failure modes

**Ablations that exist:**
- Action source (Table 2, LIBERO-10, N=64, same Q): FastWAM ref 90.0 /
  274 steps / 646 ms; vanilla MPPI **89.5** (below BC); MPPI+temporal
  smoothing 93.0 / 261 / 1114 ms; ours 93.0 / 261 / 640 ms. Vanilla
  MPPI loses because "jagged noise produces chunks outside Q_φ's
  training support, so the planner over-weights candidates with
  spuriously high Q-values" (§4.2). This is the paper's own
  off-support-exploitation failure mode, and it bears on §4.5.
- Bootstrap: planner-selected vs buffer-shifted, "no gain" (App. C, no numbers).
- Selection rule: argmax Best-of-N 95% vs average 99% (LIBERO-10, §4.3).

**Main results (Table 3; per-task-mean success / mean successful length):**

| Benchmark | FastWAM | QP offline | QP self-improved (10 iters) |
|---|---|---|---|
| LIBERO-Spatial | 90.5 / 106 | 91.5 / 115 | 98.5 / 107 |
| LIBERO-Object | 100.0 / 138 | **99.5** / 139 | 100.0 / 120 |
| LIBERO-Goal | 97.0 / 107 | 99.0 / 110 | 99.0 / 99 |
| LIBERO-10 | 90.0 / 274 | 93.0 / 261 | 99.0 / 224 |
| RoboTwin (47) | 83.2 / 220 | 83.8 / 231 | 91.4 / 232 |
| Mean | 92.1 | 93.4 | 97.6 |

- Headline-baseline mixing: the abstract's "LIBERO-10 93→99" and
  "RoboTwin 83.8→91.4" start from the **offline-QP** column, while the
  "mean 92.1→97.6" starts from **frozen BC**. Total over frozen BC is
  +9.0 (LIBERO-10) and +8.2 (RoboTwin) [DERIVED].
- Offline QP **lost** on LIBERO-Object (100→99.5) and lengthened
  Spatial episodes (106→115). Offline Q-guidance is not uniformly
  positive (+1.3 pp mean, "4 of 5").
- Near-ceiling suites: the loop "shortens successful episodes (139→120
  and 110→99 steps)" (§4.3).

**Online baselines (LIBERO-10, "identical rollout budget", Fig. 2a; text-only numbers):**
Best-of-N plateaus **95%**. Filtered SFT plateaus **93.5%**. IBRL
"collapses" (no number). DSRL "swings widely between 69% and 91%".
DAWR "hovers below the frozen BC" (no number). The baselines'
hyperparameters and the protocol beyond "same rollout budget" are not given.

**The "SFT on successful rollouts alone" stall (real robot, Fig. 4 caption, §4.4, App. F):**
- Definition: "fully fine-tunes the policy on the successful rollouts
  collected under the same episode budget, discarding failures" (App. F).
- stack-cups: BC 40 → QP 90 (5 iters). SFT **stalls at 55**.
- insert-wallet: BC 25 → QP 80. SFT **stalls at 30**.
- Head-start accounting [DERIVED from the caption "Q-weighted selection
  alone starts the curves at 65% and 40%"]: of the final 90-vs-55 gap
  on stack-cups, +25 pp is offline selection at iteration 0. The loop's
  own increments are QP +25 (65→90) vs SFT +15 (40→55). insert-wallet:
  QP +40 (40→80) vs SFT +5 (25→30).
- Statistical weight [DERIVED]: each real point is **n=20 collection
  episodes** ("per-iteration success rates in Fig. 4 are measured on
  these collection episodes", App. F), so the granularity is 5 pp and
  binomial SE is ≈ ±11 pp at 50%. One run per arm, with no held-out
  evaluation. The sim filtered SFT plateau is 93.5% on LIBERO-10.

**Stated limitations (§6), verbatim-anchored:**
1. "Q-Planning cannot bootstrap from scratch: any behaviour the BC head
   cannot produce with non-negligible probability is a behaviour the
   planner cannot select … tasks where the base BC generates no
   successful chunks at all remain out of reach. Gains therefore scale
   with BC quality and diversity."
2. The Q decoder scales linearly in N. "pushing N toward the hundreds to
   attack harder exploration" would make the decoder the bottleneck.
3. "Our loop assumes a per-episode success detector: the environment
   success bit in simulation and a human-provided per-episode label on
   the real robot."

**Unreported, which bears on interpretation:**
- No seeds or CIs anywhere.
- No λ sweep.
- No "uniform mean of N draws" control (§2.4).
- No per-failure-mode breakdown of what the loop fixed.
- No statement that eval init states are disjoint from rollout init
  states. LIBERO uses fixed per-task init-state sets, so the loop may
  train Q on the evaluation states. **[INFERRED risk]**
- Real-robot curves are collection-episode rates under the improving
  planner.
- BC on the real robot: "From 100 base demonstrations". How the frozen
  BC was obtained for these tasks (FastWAM fine-tuned?) is unstated.

---

## 7. A7 compatibility

| Question | Paper | Our A7 (SPEC §7) | Verdict |
|---|---|---|---|
| Reward form | "sparse terminal reward $r_t\in\{0,1\}$ … 1 only on the timestep at which the task is completed" (§3.1); sim = "environment success bit" (§6) | Truth predicate "evaluated at episode end as a sparse terminal reward" | **Compatible as-is.** Our rollout terminates at success (rollout.py:104-107), so "episode end" and "completion step" coincide. Failures end at t_max with 0. |
| Shaping | None (all-zero failures, §3.2) | Forbidden | Compatible |
| Privileged critic inputs | None: images + language + chunk (§3.2, App. A) | Only if a design-of-record argues it | Compatible. The faithful Q uses pixels + proprio + task token only. |
| priv_state as policy input | Never | Never | Compatible. Q is a selector on the control path, so Q is policy-side, and Q's inputs must therefore also exclude priv_state. They do. |
| Resets | Sim automatic; real "scene resets between episodes" by a human (App. F) | Sim resets free | Compatible |
| Human interventions | "never teleoperated during rollouts" (App. F) | None | Compatible |
| BC frozen | Yes | — | No A7 issue |

**What a design of record would have to argue (each is small, none is A7-breaking):**
1. **Timeout-as-terminal in a clock-free observation** (§4.6). Faithful = accept the non-Markov target. The alternative (a time input to Q) is a non-pixel critic input and needs an explicit argument.
2. **Aux attribute labels on the Q trunk** (§4.1). These are scene-spec-derived, train-only labels. Already sanctioned for the policy trunk (R4.5). Extending them to a critic should be stated.
3. **SPEC §3 "no hand-written runtime planner".** Q-Planning puts a learned scorer and a fixed one-line aggregation rule on the control path at every replan. It is not WM-based, so SPEC §3's WM clause is untouched, and not hand-written logic. It is still a runtime sample-and-score step, and the design should record why it is not a "planner" in §3's sense (or amend).
4. **Seed namespaces:** reward-generating scenes come from a new namespace (e.g. `rl/...`), collision-checked against `suite/...` and the demo namespaces (CLAUDE.md iron rule; A7's last sentence).

---

## 8. Fit to our two targets: what the paper's EVIDENCE does and does not support

### (a) Closing residuals of a BC-from-scripted-teacher policy

**Supports (weakly-to-moderately):**
- Self-improvement on top of a frozen BC lifts already-high success
  (90→99 LIBERO-10, 83→91 RoboTwin). On near-ceiling suites it
  **changes timing** (shorter successful episodes). That is the nearest
  evidence that Q-tilt can move *when/how* a policy finishes, which is
  the shape of our endgame stop-distribution residual (R5 §2.6).
- insert-wallet (25→80) is a precision-endgame task. Q absorbed
  failure signal where SFT on successes did not (+40 vs +5 loop
  increments). This parallels our finding that success-only data is
  insufficient: targeted recovery states gave +18/−11, p=0.26 (R5 §2.6).

**Does not support / open:**
- **Scripted, deterministic teachers.** The paper's BC is trained on
  teleop data (human, naturally diverse). Ours imitates a deterministic
  teacher with noise 0.0. If the DP head's draws at endgame states are
  near-identical, the convex hull of N draws is near a point and there
  is nothing to tilt toward. The paper's §6 limitation 1 then binds.
  Untested in the paper. Must be measured (§9 Q1).
- **Weak tilt by construction.** At λ=1 the executed chunk is ≈ the
  draw mean (§2.4). A "one more nudge" behaviour present in, say, 10% of
  draws can only be up-weighted ≤e×. Its share of the average then
  rises from 10% to ≤23%, so the executed chunk is still dominated by
  the majority "stop" draws [DERIVED]. Whether this suffices for a
  stop-distribution residual is unknown. The paper offers no
  per-failure-mode analysis.
- **Stage-boundary decision points (R2 order, R3 decision-point tax,
  R4 push-vs-carry).** These are exactly where our draws are
  multimodal. The faithful average blends modes (§4.5) and plausibly
  regresses toward the l1-regime performance our ladder measured as
  worse. The paper neither tests nor discusses this. Its only
  selection evidence (argmax 95 < average 99) comes from a regime with
  no analysed multimodal decision points.

### (b) Acquiring a NEW task family with no teacher, from sparse reward, on a multitask base

- **The paper's own text rules out the zero-success case:** "cannot
  bootstrap from scratch … tasks where the base BC generates no
  successful chunks at all remain out of reach" (§6).
- **The evidence floor is a 25% BC baseline** (insert-wallet). Every
  evaluated task had in-family demonstrations used both for BC and for
  Q pretraining (§4.1, App. F). There is **no** experiment with an empty
  D_BC for the target task, no new-task acquisition, and no transfer
  of Q across tasks.
- **Reachable set is narrower than "the BC support":** the selector
  executes Σ w a, so the reachable chunk set per step is the convex hull
  of the N draws, with weights bounded to a ratio ≤ e at λ=1. That set
  sits near the draw mean. It is *not* "anything the BC can produce".
  The Q-only loop never changes the proposal distribution: "the BC
  policy is never updated" (Fig. 1). So the support cannot grow across
  iterations. Only the tilt within it changes.
- For a teacher-free family, the multitask base must already succeed
  with non-negligible probability under whatever conditioning the new
  family receives (e.g. an untrained NULL token row or a novel
  goal-in-pixels cue), and the λ=1 mean must preserve that success. The
  paper provides **no** evidence for either. §5 of the paper points at
  the remedy direction ("any proposal distribution that produces diverse
  plausible action chunks … could stand in for the BC head") but does
  not test it.

---

## 9. Open ambiguities a port must resolve

1. **Proposal-support ceiling (measure first, method-specific
   precondition).** At residual states (endgame hold, stage boundaries),
   how diverse are our DDPM-100 draws, and does *any* of N draws lead to
   success? The sim is deterministic and replayable (`replay_obs`,
   rollout.py:140-147), so an eval-only branch-and-score oracle can
   measure the best-of-N ceiling per state. This is evaluation tooling,
   not policy input.
2. **λ.** The faithful λ=1 gives near-uniform weights on Q∈[0,1]. Is
   the port testing "Q-Planning as published" (λ=1) or "Q-weighted
   selection" (λ tuned)? This must be pre-registered. The paper
   provides no sweep.
3. **Mode handling:** M0 faithful average only, or pre-register an
   on-support selector (M1/M2/M4) as a recorded arm (§4.5)?
4. **Chunk semantics under partial execution:** C16 (faithful, scores
   unexecuted steps 9–16) vs C8 (scores what executes). The paper never
   addresses the 10/32 or 24/32 mismatch.
5. **Q trunk:** separate (faithful) vs frozen-shared. With a separate
   trunk, is the `ssm_aux` binding head included?
6. **Pooling of decoder outputs to logits, decoder size, Q batch size,
   HL-Gauss σ (spacing vs 0.75×spacing).** All unstated.
7. **Timeout handling** (terminal-zero, faithful, vs a clock feature) and
   **γ** for T=300 two-stage families.
8. **Grip dimension:** score binarized or raw candidates (train/score
   distribution mismatch, §4.4).
9. **Window sampling:** every t vs replan-aligned t, for demos and
   rollouts.
10. **Q pretraining stop rule:** the paper's "until per-task Q-values
    converge" is unpinned. We need a fixed step count (our D7 posture:
    no selection).
11. **Per-iteration evaluation:** the paper's real curves are
    collection episodes. Ours must be suite censuses, disjoint from
    reward scenes, paired against frozen-policy per-scene rows.
12. **Controls the paper omitted** that a faithful replication needs to
    be interpretable: "uniform mean of N draws (no Q)", to separate
    the ensembling effect from Q, and "offline Q, no loop" (the paper's
    offline column, which it does report).
13. **Filtered-SFT baseline definition**, if reproduced: whether
    rollouts are collected by the SFT policy itself, whether demos are
    mixed in, and the fine-tune schedule. All are unstated (App. F says
    only "fully fine-tunes … on the successful rollouts … discarding
    failures").

---

## 10. Provenance ledger

**Verbatim from the v1 full text (read 2026-11-07):**
- Method components: Eq. 1–3, Algorithm 1, the App. B hyperparameters (H, N, λ, γ, B, range, lr, η, M, S, minibatch mix, 3-step FM), App. A architecture, App. C bootstrap note.
- Results and limits: the Table 2 and Table 3 numbers, the §4.3 baseline plateaus, the Fig. 4 caption numbers, the App. F SFT definition and real-robot protocol, the §6 limitations.

**Derived here (arithmetic on stated values):**
- The λ=1 weight bound (≤ e ratio, ≤4.1% max weight at N=64).
- Online budgets: 2k Q steps; 10k/47k/100 rollouts.
- The real-robot head-start split and n=20 granularity.
- γ^T compression for our horizons.
- Total gains over frozen BC.

**Our code (file:line, read today):** trunk.py, heads/dp.py, heads/act.py, heads/l1.py, model.py, policy.py, train.py, dataset.py, data/rollout.py, eval/truth.py, world/constants.py, web/lib/policy.ts. Param counts were measured today by instantiating `PolicyModel` (no training).

**Inferred / not in text (flagged inline):**
- Proprio in Q, logit pooling, decoder dims, batch size, encoder trainability.
- How windows are cut from partially executed chunks, whether timeouts count as terminal.
- The SFT collection policy, LIBERO init-state overlap.
- The winner's-curse reading of argmax < average.
