# Pseudo-code diff: Real-Time EXPO-FT (and its EXPO-FT / EXPO parents) vs the R5-recipe policy

**Date:** 2026-11-07. This is an input to the R6 design of record (SPEC §7 rung map,
candidate form "RL on a lightweight edit / residual head", Real-Time EXPO-FT).
**Scope:** it describes ONE method faithfully and maps it onto our code. It does
not compare against the sibling candidates (ACCRUE, Q-weighted selector). Those
are read in separate docs and the choice belongs to the design of record.
**Method:** the standing paper-pseudo-code diff protocol, in the format of
`2026-08-20_pseudocode_diff_r1_methods.md`. Every load-bearing claim about the
paper carries a section, equation or table anchor and a short verbatim quote.
Claims are tagged **[V]** (verified in the full text read today) or **[I]**
(my inference, not stated in the text).

---

## 1. Sources

All three were read in full from the arXiv HTML on 2026-11-07, appendices
included. I fetched them with curl, converted them to text with a stdlib
`html.parser` script, and read the text directly (no summarizer).

| Tag | Paper | Version read | URL |
|---|---|---|---|
| **RT** | Dong, Hung, Sadigh, Finn, "Reinforcement Learning for Real-Time Vision-Language-Action Policies" (Real-Time EXPO-FT) | arXiv 2609.18207**v1** (16 Sep 2026; `/html/2609.18207v2` does not exist) | https://arxiv.org/html/2609.18207v1 |
| **FT** | Dong, Hung, Gao, Sadigh, Finn, "EXPO-FT: Sample-Efficient RL Finetuning for VLA Models" | arXiv 2605.25477**v2** (17 Aug 2026). v1 (25 May) was also read. v2 adds the App. B.2 ablations and renumbers the appendices (v1 C = v2 D). | https://arxiv.org/html/2605.25477v2 |
| **EXPO** | Dong, Li, Sadigh, Finn, "EXPO: Stable RL with Expressive Policies" (ICLR 2026). This is the base algorithm. I read it to pin down Alg. 1 and the edit-scale and dataset ablations. | arXiv 2507.07986**v3** (30 Apr 2026) | https://arxiv.org/html/2507.07986v3 |

Code: EXPO links `github.com/pd-perry/EXPO`, and FT says the codebase is
open-sourced. **I did not read any code.** Every claim below comes from the
paper text.

**Correction to prior research.** `2026-11-07_sweep_policy_recipes.md` §A2
was read from the abstract only. It says "the base chunk generator is not
RL-updated, only a small residual head". SPEC §7 also describes the method as
"over the frozen chunk generator". **The full text contradicts both: the base
IS fine-tuned by default** (RT §IV-B, App. VII-E2; FT §4.2, App. B.2; see §2.4
below). It is fine-tuned with a BC objective, never against Q. The
three-month review (§ at line 121) hedged this correctly.

---

## 2. Reference pseudo-code (verbatim-anchored)

### 2.1 EXPO core, the algorithm both FT papers inherit (EXPO Alg. 1, §4.1–4.4) [V]

```
init: base π_base (expressive; DDPM in EXPO §4.4), edit π_edit (tanh-Gaussian),
      Q-ensemble φ, target φ'; UTD G
OTF(s) = argmax_{a ∈ ∪_{i=1..N} {a_i, a_i + â_i}} Q(s, a),
         a_i ~ π_base(·|s),  â_i ~ π_edit(·|s, a_i),  â ∈ [-β, β]
loop over env steps:
    a* = OTF(s; φ'); step env; store (s, a*, r, s')
    for g in 1..G:                                     # UTD = 20
        (s,a,r,s') ~ D;  y = r + γ Q_φ'(s', OTF(s'))   # OTF used IN THE BACKUP
        update φ on (y - Q_φ(s,a))^2;  Polyak φ'
    update π_base on last minibatch with its supervised IL loss   # never Q
    update π_edit on last minibatch: max Q_φ(s, a+â) - α log π_edit(â|s,a)
```

Anchors:
- EXPO Alg. 1: "Update π_base using the last mini-batch with supervised
  learning objective L_IL(π_base)".
- EXPO §1: "The base policy is never trained to explicitly maximize value."
- EXPO §4.1 on β: "β can be small (e.g., 0.05) or large (e.g., 0.7) depending on
  how much exploration is needed".
- EXPO §4.2: the OTF policy is used "for both sampling and in the TD backup".
- EXPO §4.3 describes an optional **entropy-backup** variant. It uses a softmax
  sampling distribution over the 2N candidates with entropy inside the target,
  and is meant "for data-limited regimes".
- EXPO App. B Table 1 (state-based sims): batch 256, lr 3e-4, γ 0.99, τ 0.005,
  10-Q ensemble with min of 2, N=8, UTD 20, T=10 diffusion steps, edit MLP 3×256.

### 2.2 EXPO-FT: chunked EXPO on π0.5, with optional human interventions (FT §4.2–4.3, App. D) [V]

```
critic Q_φ(s_t, a_{t:t+C}), edit â_{t:t+C}: both act on the EXECUTED window C (FT Eq. 4–5)
L(π_edit) = -E[(s_t, a_{t:t+C})~D, â~π_edit] [ Q_φ(s_t, a_{t:t+C}+â) - α log π_edit(â|s_t, a_{t:t+C}) ]   (Eq. 4)
L(φ)      = E[(r_t + γ Q_φ'(s_{t+C}, ã*_{t+C:t+2C}) - Q_φ(s_t, a_{t:t+C}))^2]                          (Eq. 5)
base VLA: "updated using its original training objective, without modification" (§4.2)
OTF: 8 base chunks + 8 edited chunks = 16 candidates, deterministic top-Q (App. D.1)
pre-RL: SFT the VLA on demos "until it reaches a success rate around 40% or above" (§4.2)
optional: human SpaceMouse interventions overwrite steps in the chunk (§4.2)
```

App. D values: 10-Q REDQ, min of 2. Critic image encoder: "ResNet-50 … stage
depths (3, 4, 6, 3) and 64 filters", 512-d image embedding, 64-d proprio,
3×256 MLPs. Adam lr 3e-4, **α0 = 1.0**, **γ = 0.99**, τ_Q 5e-3, τ_π 1e-3,
batch 64, UTD 20. Edit scale is 0.05, 0.1 or 0.2 depending on task. Replan
C = 4 or 8. Updates per episode 1–6, chosen "approximately close to one update
per 40 environment steps" (D.2, Table 4).
Frozen: "Base-model image encoder weights are frozen during RL; critic image
features are still learned" (D.1).

### 2.3 Real-Time EXPO-FT: rollout (RT §IV-B, App. VII-E2) [V]

```
# a slow, asynchronous step every C control steps, started when d steps remain in the queue
for i in 1..N (N=32):  a^i_{t:t+H} = π_VLA(s_t, a^prev_{t:t+d}, ε^i)        # Eq. 4, RTC prefix inpaint
                        keep a^i_{t+d:t+d+C}                                # "retain only the subsequent C-step"
# a fast, synchronous step at execution time
for i: â^i ~ π_edit(· | s_{t+d}, a^i_{t+d:t+d+C});  ã^i = a^i + â^i         # Eq. 5, LATEST obs
execute argmax_{a ∈ ∪_i {a^i, ã^i}} min_{2 of 10} Q_φ'(s_{t+d}, a)          # Eq. 6; 64 candidates
```

Anchors:
- App. VII-E2 Action selection: "Each base chunk receives one sampled edit,
  producing 64 candidates in total … selected deterministically using the arg max
  of the minimum-over-two-subsampled target Q value. No softmax is applied over
  candidates."
- Every Q evaluation uses the **target** ensemble, rollout included (VII-E2 Value
  function: "including both the Bellman target and rollout-time action
  selection, samples two networks uniformly from the target ensemble").
- Denoising: 10 Euler steps (Table III).

### 2.4 Real-Time EXPO-FT: training (RT §IV-B Eq. 7–11, App. VII-E) [V]

```
# --- base VLA: BC only (never Q) ---
L_BC = || m_d ⊙ (v_VLA(A^τ, s_t, τ_d) - (ε - A_t)) ||^2                    # Eq. 7, prefix = clean, loss masked to postfix
data: REAL WORLD = "successful episodes, including demonstrations and successful online episodes" (VII-E2)
      SIM        = "not restricted to successful episodes … applied to all the rollout and demo data" (VII-C2)
1 base step per update call; AdamW 2.5e-5 const, clip 1.0, no EMA; Polyak copy τ_π=1e-3 kept "but is not used"
trainable: LoRA adapters + "all parameters outside the frozen non-LoRA language-model weights, including the SigLIP vision tower"

# --- edit policy (Eq. 8) ---
L(π_edit) = -E[(s_t, a_{t:t+C})~D, â~π_edit] [ Q_φ(s_t, a+â) - α log π_edit(â|s_t, a) ]
π_edit = tanh-Gaussian over flattened window D = C×7 (=56), output in [-1,1]^D × edit_scale,
         inputs = critic's image embedding + proprio embedding + base chunk; reuses critic encoder;
         3×256 hidden. α learned: α0 = 0.01, target entropy -D/2. "Entropy affects only the
         edit-policy objective and does not appear in the Bellman backup."

# --- critic: chunk-level TD (Eq. 9) ---
L(Q_φ) = E[(s_t, a_{t:t+C}, s_{t+C})~D] (r_t + γ Q_φ'(s_{t+C}, ã*_{t+C:t+2C}) - Q_φ(s_t, a_{t:t+C}))^2
"one transition spans the full execution horizon C"
REDQ 10 nets, min of 2 from the target ensemble, LayerNorm, 3×256; τ_Q = 5e-3
critic encoder: pre-activation ResNetV2, BASIC blocks, depths (3,4,6,3), GroupNorm(4),
                64→512 filters, channel-stacked views → 512-d (Dense+LN); proprio → 64-d

# --- backup target via a noise-space filter (Eq. 10–11, optional, FASTER-style) ---
ε* = argmax_{i∈[32]} Q_f(s_{t+C-d}, ε_i)            # ε in padded model action space H×32
a  = [π_VLA(s_{t+C-d}, a^prev, ε*)]_{d:d+C}           # ONE decode per backup
ã* = argmax_{a' ∈ {a, a+â}} Q_φ'(s_{t+C}, a'),  â ~ π_edit(·|s_{t+C}, a)
L(Q_f) = (Q_f(s, ε*) - sg[Q_φ'(s, ã*)])^2            # 2-net ensemble, no target net
"Backup noise seeds / survivors / edits: 32/1/1" (Table III)

# --- schedule (VII-E4) ---
one update call per K collected transitions (K = 20–30), flushed at episode end; start after 10 episodes
update call = 20 critic steps on disjoint minibatches of 64 → 1 base step → 1 edit step → 1 α step
augmentation (critic, filter, edit, AND base inputs): 95% random crop, ±5° rotation, color jitter ±0.1
```

**Reward and episode [V]:**
- RT §IV-A: "We adopt a sparse binary reward r∈[0,1] indicating successful task
  completion."
- App. VII-D1: "an automatic detector emits r=1 on the step at which it declares
  success and terminates the episode. A timeout terminates the episode with r=0
  and is treated as a failure."
- RT §IV-C: SFT "until it reaches a success rate of around 30% or higher. This
  data is then used to initialize the replay buffer." Demos come "via either
  human teleoperation or scripted policies" (§IV-A).
- Rollouts run "without human intervention" (§IV-C).

**Privileged extras [V]:**
- App. VII-D3: for Ball Balancing and Soccer Kicking, detector-measured
  quantities (ball position/velocity, keeper position/velocity) are written into
  proprio slots. They are "available to the critic, the noise-Q filter, and the
  edit policy". The base VLA's input is unchanged.
- For Ball Balancing they also remove proprio z from the critic because it
  "drifts monotonically with episode time".

### 2.5 What is inferred, not stated [I]

- **I1. The base distills the selected and edited behavior.** The replay stores
  the executed chunk, which is the argmax over base and edited candidates. Base
  BC on "successful online episodes" therefore regresses the base toward
  Q-selected, edited actions. The base moves, slowly, through filtered
  self-imitation. The text never says this, but it follows from what the replay
  stores plus the BC data rule.
- **I2. Discount is per control step, compounded over the chunk.** The RT
  appendix contrasts RLPD, whose "backup uses γ per environment step rather than
  γ^C". That implies the chunk methods use γ^C. RT never states γ for its own
  method. FT states γ = 0.99 with discounting "consistently with using 4 or 8
  executed steps per replan".
- **I3. Kinetix sim does not cleanly isolate RL at d = 0.** The base runs at
  d = 4 and the edit at d = 0. "BC delay=0" (90.7%) is reported, but no RL run at
  d = 0. The cleanest evidence for a no-latency setting like ours is therefore
  FT (real robot), not RT.

---

## 3. Our current pseudo-code (from the code)

```
# --- trunk (toy_wm/train/trunk.py) ---
obs   = frame_t, frame_{t-1}: 64×64×3 in [0,1]  (dataset.py:23-26); proprio(4) (dataset.py:29-34)
conv  = 3× [Conv s2 + GroupNorm + ReLU] 3→32→64→64 (trunk.py:55-59) → SpatialSoftmax-32 on 8×8 (trunk.py:60)
cond  = MLP([kp_t, kp_{t-1}, proprio_mlp]) → 128-d (trunk.py:65-67, 81-89)
aux   = ssm_aux: Linear(128→64→8) attribute reconstruction, weight 0.1, train-only (model.py:96-98, 229-238)
cond += task token (16-d) for multitask (model.py:189-194); stage/channel optional
# --- dp head (toy_wm/train/heads/dp.py) ---
1D FiLM U-Net over [B, 3, 16] (dp.py:139-168); DDPM-100, squaredcos, ε-pred (dp.py:171-200)
sample: FULL DDPM-100 ancestral, fixed_small variance, clip (dp.py:202-220)
        # NB: DDIM-10 exists ONLY in the web twin (web/lib/policy.ts:122-150, commit f2bdefd);
        # every Python lab eval (CheckpointPolicy → sample_chunk → DPHead.sample) ran DDPM-100.
# --- l1 head (heads/l1.py:10-31): MLP → 16×3, masked L1 ---
# --- train (toy_wm/train/train.py) ---
success-only filter, last-N val split (dataset.py:124-150); every t is a sample with a 16-chunk,
repeat-last padding (dataset.py:105-121); AdamW 1e-4 (0.95,0.999) wd 1e-6, cosine + warmup
(train.py:150-159); EMA for dp (train.py:27-41, 160); fixed length, final ckpt evaluated (train.py:220)
no image augmentation anywhere in the pipeline
# --- deploy (toy_wm/train/policy.py) ---
every 8 steps (exec = horizon//2, policy.py:95): ONE chunk from sample_chunk with a per-replan
seeded generator (policy.py:122-124, 133-137); EMA weights (policy.py:93)
grip binarized > 0.5 at execute (policy.py:146)
# --- env + truth (toy_wm/data/rollout.py, toy_wm/eval/truth.py) ---
synchronous: policy inference takes zero sim time (rollout.py:230-249) ⇒ d = 0
action noise optional (rollout.py:241-243); clip dx,dz to [-1,1] (rollout.py:244-245)
success = make_tracker (truth.py:100-126): object at goal ±tol 3.0, speed ≤ 0.5, held 10 steps
          (constants.py:108-110); conjunctive for two-stage (truth.py:43-78); PlaceTracker (81-97)
episode ends on success (rollout.py:251-254) or t_max = 150 single / 300 two-stage (constants.py:111-112)
params: dp arm 1.68M (trunk 0.13M, DP head 1.54M, aux 0.009M); l1 arm 0.50M   [counted today]
```

Two corrections to the task brief, both from the code. Python deploy is
**DDPM-100, not DDIM-10**. Two-stage episodes run **T ≤ 300**, not 150.

---

## 4. THE DIFF: what running this method on the R5-recipe policy requires

Rows tagged **[T]** are translations: the paper's value mapped to our scale.
They are proposals for the design of record, not paper facts.

### 4.1 Structural changes

| # | Paper | Ours today | Required change | Class |
|---|---|---|---|---|
| X1 | Async base inference with delay d = 3–5, RTC prefix inpainting (Eq. 4, 7), edit on the latest obs | Synchronous sim: d = 0 (rollout.py:230-249) | At d = 0, Eq. 4 has no prefix and the window is chunk[0:8]. Eq. 7 reduces to our plain DP loss. The "Real-Time" machinery drops out, leaving **EXPO-FT chunked + RT's noise filter + RT's hyperparameters**. Simulating latency would be a separate, unrequested design axis. | substrate |
| X2 | Draw N = 32 base chunks per replan (shared VLM prefix computed once) | 1 chunk per replan (policy.py:133-137) | Repeat `cond` N times and draw N noise seeds from the per-replan generator (policy.py:122). `DPHead.sample` is already batched (dp.py:203-206). | plumbing |
| X3 | 10 Euler denoising steps; a noise seed maps **deterministically** to a chunk (needed by Q_f, Eq. 10) | DDPM-100 ancestral sampling injects 99 fresh noises (dp.py:214-217), so ε_0 does not determine the chunk | Port **DDIM-10 with η = 0** to Python, crib from web/lib/policy.ts:122-150. Without it, (a) Q_f(s, ε) is ill-posed and (b) CPU cost blows up (see §5.3). **The base's behavior then changes vs the R5 anchors (which ran DDPM-100), so the SPEC §7 step-0 re-anchor must be run with DDIM-10.** | blocking |
| X4 | Edit policy: tanh-Gaussian, out D = C×7 = 56, 3×256, inputs = critic image embedding + proprio embedding + base chunk | none | New `EditHead`: out D = 8×3 = **24** [T]; in = critic-encoder embedding + proprio embedding (+ task token for multitask) + flattened base window (24). Scale β [T] (§4.3). | new |
| X5 | Edit applies before grip binarization? Not addressed (their grip is continuous velocity) | grip binarized > 0.5 (policy.py:146) | Decide: edit the continuous grip before binarizing (it can only flip when base grip is within β of 0.5), or mask the grip edit as RT masks rotation for Dynamic Pick (VII-E2). | open |
| X6 | Critic: **separate** encoder (ResNetV2 basic (3,4,6,3), 512-d) plus REDQ 10× MLP 3×256 with LayerNorm over [img 512, proprio 64, chunk] | none | New critic encoder: a second instance of our trunk architecture (conv + SSM-32, ~0.13M) with its own weights [T] (init open, §9). Ensemble 10 heads 3×256 LayerNorm over [enc 128, proprio-emb, task-emb, chunk 24] [T]. Inputs are pixels + proprio only (A7, §7). | new |
| X7 | Noise filter Q_f(s, ε), 2-net ensemble, ε ∈ H×32 = 512-d, regressed on sg[Q_φ'] | none | Q_f over ε ∈ 3×16 = **48-d** [T]. Optional per RT ("We instead (optionally) search in noise space"). The alternative is to decode all 32 in the backup, which App. VII-A shows is less compute-efficient (figure only, no numbers). | new, optional |
| X8 | Base fine-tuned with BC, 1 step per update call, lr 2.5e-5 const, no EMA; REAL data = successes only, SIM data = all | Base trained offline (train.py), EMA weights deployed (policy.py:93) | Reuse `PolicyModel.loss` (model.py:217-239), aux included, on demos + successful online episodes [T], lr 2.5e-5 const [T]. **EMA:** the paper uses "no EMA" for the online base, while R5 deploys EMA. Decide whether to keep EMA. **Frozen-base variant:** FT App. B.2 says it "does not reach 30/30 successes within the same interaction budget" but calls it "a reasonable lower-compute alternative". | open (frozen vs FT) |
| X9 | Replay: chunk transitions (s_t, a_{t:t+C}, r, s_{t+C}); demos seeded in buffer or 50% of each batch | Episode `.npz` corpora, success-only filter (dataset.py:136-147) | New chunk replay: (frames t, t-1, proprio, a_{t:t+8}, r, done, frames t+8, t+7, proprio t+8, base-cond inputs at t+8, task id). Demos converted to chunk transitions (start index stride open, §9). | new |
| X10 | Augment critic, filter, edit and base inputs (crop 95%, ±5°, jitter ±0.1) | No augmentation. R4 probe localizes to 0.15 u at 64 px. | Decide. A 95% crop at 64 px shifts ~3 px ≈ 1.5 u, which is half of tol_success = 3.0 (constants.py:108). Paper-faithful augmentation of base inputs changes the R5 BC objective. | open, risky |
| X11 | Rollout selection uses the target ensemble, min of 2 random nets of 10, deterministic argmax | n/a | Per-replan RNG for the subset draw, seeded through seed_from_path, to keep determinism (iron rule). | plumbing |
| X12 | Train loop: env-interleaved, an update call every K transitions, start after 10 episodes | Offline fixed-length trainer (train.py:173-218) | New online trainer. CPU rollouts plus GPU or CPU updates. Synchronous is the FT default ("We use synchronous communication as it is faster when GPU is limited", FT §4.3). | new |

### 4.2 Composition with the DP chunk sampler, step by step [T]

```
replan at t (every 8 steps, d = 0):
  c      = trunk(frame_t, frame_{t-1}, proprio_t) [+ task]          # base cond (frozen or FT'd)
  ε_1..N ~ N(0, I_{3×16}) from seed_from_path(f"sample/{sp}/{k}")    # N = 32 [T]
  A_i    = DDIM10_η0(c, ε_i)  → [16, 3];  w_i = A_i[0:8]            # X3; only the executed window matters
  e      = critic_enc(frame_t, frame_{t-1}, proprio_t)               # separate encoder (X6)
  â_i    ~ EditHead(e, proprio-emb, task, w_i) ∈ β·[-1,1]^{24}        # X4
  cands  = {w_i} ∪ {clip(w_i + â_i, -1, 1)}                          # 64 candidates
  a*     = argmax_cands min_{2 rand of 10} Q_φ'(e, proprio, task, cand)
  execute a*[0:8] (grip binarized per X5), store transition with the executed a*
```

Note the clip: our env clips dx and dz to [-1, 1] (rollout.py:244-245). The
critic should score the clipped chunk the env will actually execute [I].

### 4.3 Hyperparameters: theirs → proposed translation

| Item | RT value (anchor) | FT / EXPO value | Proposed for us [T] |
|---|---|---|---|
| Base candidates N / edits per candidate | 32 / 1 (Table III) | 8 (FT D.1), 8 (EXPO T1) | 32 is cheap at our scale (§5.3) if DDIM |
| Backup noise seeds / survivors / edits | 32/1/1 (Table III) | full OTF N=8 | same, with Q_f over 48-d ε |
| Chunk H / execute C | 16 / 8 (Tables III, IV) | C = 4 or 8 (FT T4) | **16 / 8, already ours**; FT B.2: C=16 "performs worse" |
| Edit scale β | 0.05–0.1 (Table IV) | 0.05–0.2 (FT T4); 0.05–0.7 (EXPO T1) | 0.05–0.1 of the [-1,1] action range (0.1 = 10% of max_step per step). EXPO: "important to tune this hyperparameter for each task" |
| Critic lr / optimizer | Adam 3e-4 | Adam 3e-4 | same |
| Base lr | AdamW 2.5e-5 const, clip 1.0 | "original training objective" | 2.5e-5 const (R5 trained at 1e-4 cosine) |
| γ | not stated (I2) | 0.99 (FT D.2) | 0.99 per step → 0.99^8 ≈ 0.923 per chunk transition |
| τ_Q / τ_π | 5e-3 / 1e-3 (unused) | same | 5e-3; drop τ_π |
| α0 / target entropy | 0.01 / −D/2 | **1.0** (FT D.2) | 0.01 (RT), with target −12 for D = 24 |
| Batch / UTD | 64 / 20 | 64 / 20 (FT); 256 / 20 (EXPO) | 64 / 20 |
| Update cadence | 1 call per K = 20–30 transitions, start after 10 episodes | ~1 update per 40 env steps (FT D.2) | K = 25 → ~2–6 calls per episode (our episodes end at success, ≤150/300) |
| Q ensemble | 10, min of 2, LN, 3×256 | same | same (MLPs are cheap) |
| Encoder | ResNetV2 (3,4,6,3) basic, 512-d | "ResNet-50" | our trunk architecture, 128-d (X6) |
| Prior data | seeded, or 50% of batch (Soccer) | seeded (FT §4.2) | our R5 corpora (scripted, A7-pure); fraction open |
| Pre-RL base quality | SFT to "around 30% or higher" (§IV-C) | "around 40% or above" (FT §4.2) | R5 bases already exceed this on F1–F3; teacher-free family: see §8b |

---

## 5. Their compute and sample budgets, and base-policy scale

### 5.1 Real-Time EXPO-FT [V]

- **Real robot:** each policy trains on "at most 10 minutes of online robot
  data" (Fig. 5) at 30 Hz. Table IV env steps: ~18k for Dynamic Picking, Soccer
  and Balancing; **~5k** for Object Passing. Delay d = 3 (Picking) or d = 5
  (others). Evaluation is 30 trials per task, human-verified (§V-C).
- **Gradient updates [I, arithmetic from VII-E4 and Table IV]:** 18k steps with
  one call per K ≈ 25 transitions gives ≈ 720 update calls. That is ≈ 14.4k
  critic steps (×20) at batch 64, and only ≈ 720 base, edit and α steps.
  Training starts after 10 episodes.
- **Training episodes:** not reported.
- **Seeds:** the number of training runs per real task is not stated. Results
  read as one run per method (n = 30 eval trials).
- **Sim (Kinetix, state-based):** the base is pretrained on "1M transitions",
  then fine-tuned for "100k environment steps", 4 seeds, 100 eval episodes per
  seed (App. VII-B, VII-C1). The base is a public per-level BC flow policy:
  channel 256, hidden 512, 4 layers, H = 8, 5 flow steps in training and 10
  Euler steps at rollout. The critic uses an MLP state encoder (256-d).
- **Wall-clock and hardware:** the per-run wall-clock is not reported. The
  latency model says "VLA policy has an inference latency of approximately 67 ms
  on our server".
- **Base scale:** π0.5, "gemma_2b_lora language backbone and a gemma_300m_lora
  action expert" (VII-E1), i.e. ~2.3B+ params with LoRA. 224×224 images, two
  views (Balance: three-frame stack).

### 5.2 EXPO-FT and EXPO [V]

- **FT:** "two NVIDIA H200 GPUs for 8k to 20k environment steps" (§5.1) at 10 Hz.
  Average online data **19.1 min** (range 14–35 min, Table 2). Table 4 "Training
  Steps" lists 8k–20k, which I read as env steps (matches §5.1). Demos: **10–40
  per task** (App. C.1). π0.5 LoRA SFT checkpoint as the base.
- **EXPO:** state-based D4RL, Robomimic and MimicGen. Up to **1M env steps**
  (Fig. 7 reads "at 1M environment steps"). Pretraining 20k–500k steps (App. B).

### 5.3 What that translates to here [T, single rough measurement]

- On this VM (4 torch threads, untuned, one measurement), `sample_chunk` with
  DDPM-100 took 0.41 s at batch 1 and **1.26 s at batch 32**.
- With N = 32 at ~19 replans per 150-step episode, that is ≈ 24 s of sampling
  per episode. DDIM-10 should cut it ~10×.
- The backup decodes one chunk per minibatch element per critic step (64 × 20
  per update call). That is ≈ 2.5 s × 20 ≈ 50 s per call under DDPM-100 vs
  ≈ 5 s under DDIM-10, extrapolated.
- Their ~18k real steps ≈ 120 timeout-length episodes of 150 steps.
- **Scale asymmetry:** their edit and critic stack (ResNet (3,4,6,3) + MLPs, tens
  of millions of params) is ~100× smaller than the 2.3B base. Our equivalent
  critic stack (~0.13M encoder + 10 × ~0.1M MLPs + ~0.1M edit) is the **same
  order as our 1.68M base**. The paper's "lightweight edit vs heavy base"
  motivations (latency, no backprop into the VLA) mostly vanish at our scale.
  The EXPO stability motivation remains: avoiding gradient flow through the
  denoising chain (EXPO abstract).

---

## 6. Ablations, negative results, limitations, failure modes (as reported)

**FT App. B.2.** Ablations run on Cube Pick and/or Egg Flip, 30 trials each,
figure-only. No numbers are given in the text except the base-VLA chunk
successes.

| Ablation | Reported outcome (verbatim gist) |
|---|---|
| No human interventions / 0.5× HIL | "Both ablations eventually converge to 30/30, but require substantially more online steps" |
| Chunk/replan 4, 8, 16 | base VLA 19, 18, 17/30. RL: "4 and 8 achieve comparable final performance, whereas replanning every 16 steps performs worse" |
| **Freeze base VLA** | "does not reach 30/30 successes within the same interaction budget … updating the VLA itself is important"; frozen is "a reasonable lower-compute alternative" |
| Edit-policy visual features: critic encoder vs VLA features vs separate encoder | all reach 30/30. "sharing the critic encoder leads to faster and more consistent convergence" |
| No pretrained-VLA initialization | "While the convergence is slower, EXPO-FT still reaches 30/30". Whether the task demos were still used is not stated. |
| n-step returns | "meaningful differences in learning speed and performance"; not tuned |

**EXPO §5.5 and App. A (state-based):**
- **OTF in the backup** is "crucial" (sampling-only OTF behaves SARSA-like).
- **Edits** are "crucial". With no edits (best-of-N base samples only), pen
  "convergence to a very suboptimal performance". Square needs them too.
- **Final performance tracks offline data quality.** Fine-tuned success
  correlates strongly with the IL policy's success on the same data, except
  with the entropy backup: "even an offline dataset with imitation learning
  performance less than 10% enabled EXPO to learn a near perfect policy" (Square).
- **Edit scale and N matter** and must be tuned per task (App. A.2).
- **Retained offline data is optional:** EXPO works without it if the
  pretrained policy collects warm-start rollouts (App. A.1).

**RT:**
- **Noise-level filter:** compute-efficiency win (Fig. 7, figure only).
- **Delay and speed sweeps:** RT stays stable as d grows; RTC degrades (Fig. 6,
  figure only).
- **Baseline asymmetry:** RLPD and DSRL get "substantially more gradient
  updates"; EXPO-FT-family methods update per episode.

**Limitations as stated:**
- RT §VI: human resets ("introduces operational burden"); task-specific success
  detectors; reward formulation "remains an open question".
- FT §6: human resets; billions-of-params compute.
- EXPO §6: backup sampling is expensive. "we assume a reasonable prior …
  applying our framework to a setting with a completely uninformed prior is an
  interesting direction for future work."

**Failure modes and caveats visible in the evidence [I]:**
- All real results are n = 30 with an apparent single training run.
- No real-world numbers for any ablation.
- Every task starts from a base at 30–40%+ success.
- The four RT tasks are short, reactive and single-stage.
- FT's multi-stage String Light task was trained and scored **per subtask**
  (Route I, Route II, Insert as separate tasks with separate detectors, FT
  App. C.1). No task required a stage-boundary decision under one terminal
  reward.

---

## 7. A7 compatibility

**Sparse terminal 0/1 reward, no shaping: yes, natively.**
- The paper's reward is exactly this shape. "r=1 on the step at which it
  declares success and terminates the episode", and timeout gives r=0
  (RT VII-D1).
- FT and EXPO use sparse binary rewards on every task.
- Our `make_tracker` (truth.py:100-126) already terminates on success
  (rollout.py:251-254). Emitting r = 1 at that step and 0 otherwise is the A7
  "score only" form, with priv_state touched only inside the truth predicate.
  This needs no new privileged surface.

**What it needs, item by item:**

| Requirement | Paper | Our situation / what to argue |
|---|---|---|
| Dense or shaped reward | No | none needed |
| Privileged state | **Yes, in 2 of 4 RT tasks:** detector quantities fed to the critic, the Q-filter **and the edit policy** (VII-D3). FT: none mentioned. | Feeding priv_state to the **edit policy** is a policy input: **forbidden by A7, full stop**. Their quantities were observation-derived (wrist-view detectors), so the faithful analogue is pixels only. A privileged **critic** (asymmetric critic) needs an explicit design-of-record argument (SPEC §7); the paper offers no ablation showing it is needed. Recommendation-neutral note: the two tasks that used it are the two most dynamic ones. |
| Resets | Human or automatic resets; human resets named as the main limitation | Free in sim: scenes from PCG32 namespaces. Reward scenes must use a non-"suite/" namespace (CLAUDE.md iron rule, SPEC §7). |
| Retained demos | Yes: seeded in the buffer, or 50% of the batch | Our R5 corpora are A7-pure scripted demos. EXPO App. A.1 suggests demos are optional given a competent base. **None exist for a teacher-free family** (§8b). |
| Human interventions | FT: optional, ablated, not necessary. RT: none. | none |
| Time leakage | They removed a proprio dim that drifts with episode time | Our proprio (eff x/z, grip-cmd, latched) carries no clock. Timeout is therefore unobservable to the critic, so treating timeout as terminal r = 0 vs truncation is an argued choice (§9). |
| Success detector accuracy | ">95% accuracy" (FT §5.1), human-verified eval | Ours is exact: the same predicate as eval. That is a different risk: reward hacking of the predicate (e.g. jitter at tol), which the 20+20 video protocol must catch. |

**What the design of record would have to argue:**
1. Whether to use any critic input beyond pixels + proprio + task token.
2. Timeout semantics.
3. Whether online episodes may feed base BC (paper default, real world: success
   episodes only). This is self-generated data entering the base: the base is no
   longer pure BC-from-teacher. That is SPEC §7 pattern item 2 by design, but it
   changes the "base" identity for later rungs.

---

## 8. Fit to our two targets: what the evidence does and does not support

### (a) Closing BC-from-scripted-teacher residuals

**Supported by evidence:**
- **Large lifts from a mid-competence base, with no shaping and no human
  intervention.** RT real: 12.5/30 → 29/30 average SFT vs RT (Table I). Kinetix:
  BC-at-delay 55.2% → 96.2% (Table II). FT: 20.5/30 → 30/30 SFT vs FT (Table 2).
  RT §IV-A explicitly allows scripted-policy demos.
- **Precision-limited tasks improve.** FT's gains include tight-tolerance
  insertion (Flower Insert, 14 → 30/30) and "precise speed control" (Pool Shot,
  23 → 30/30), with episode time falling over training (FT App. B.1). This is
  the closest analogue to our endgame stop-distribution residual
  (memo §2.6: "the student inherits the demonstrator's stop distribution").
- **Why the mechanism fits a stop-distribution residual [I].** It is a bounded
  local edit around base actions, chosen by Q. If the right endgame action
  (stop, back off, decelerate) lies within ±β of what the base proposes,
  edits can express it. Base BC on successful online episodes (I1) then
  distills the corrected stops back into the base.

**Not supported, or untested:**
- **Stage-boundary decisions within one episode under one terminal reward.** No
  task in either paper requires one. FT's three-stage task was split into three
  separately rewarded tasks. The candidate mechanism for a discrete
  "switch now / which object next" choice is OTF argmax over N base modes (EXPO
  §1: candidates "potentially from different modes"). Edits are local by
  design. Whether the critic learns stage-relevant values over our ~38-chunk
  two-stage horizon (T ≤ 300, C = 8) from a single terminal bit is not
  evidenced. The longest horizons in the papers are not reported in steps.
- **Breadth.** Every result is single-task, one policy per task. No multitask
  base is fine-tuned jointly, so the R3 breadth tax and multitask critic
  interference are unaddressed.
- **Residual attribution.** There is no ablation separating Q-selection,
  edits, and base BC-on-successes for the residual-closure question
  specifically. EXPO's "no edits" ablation shows edits matter on state-based
  tasks only.

### (b) Acquiring a NEW task family with no teacher, from sparse reward only

**What the evidence covers:**
- **Every reported run starts from a task-specific base already succeeding at
  30–40%+,** SFT'd on 10–40 task demos (RT §IV-C, FT §4.2, FT App. C.1).
- **EXPO §6 names an uninformed prior as future work.**
- **The edit is bounded:** β ≤ 0.2 in FT, ≤ 0.7 in EXPO, as a fraction of the
  normalized action range.
- **Two partial signals exist, and neither matches our case:**
  - FT B.2: no pretrained-VLA init still reaches 30/30. Task demos are
    presumably still present.
  - EXPO §5.5: the entropy-backup variant reaches near-perfect from data whose
    IL success is <10%. But that data still contains successful task demos.
- **The authors' DSRL critique is a claim, not a test.** FT says DSRL is "constrained to
  optimizing within the modes of the prior distribution, which heavily limits
  its ability to acquire new behavior". It implies EXPO-FT is not so
  constrained, but it is not tested on a task the base never solves.

**Mechanism reading [I]:** can an edit head reach behaviors the base never
produces?
- Only by (i) accumulating ±β edits over successive chunks, or (ii) the base
  drifting through BC on successful online episodes.
- Both need at least occasional terminal successes for the sparse reward to
  carry any signal. With a base at 0% on the new family, Q stays at zero
  everywhere, edits get no gradient beyond entropy, and base BC has no success
  data.
- **The paper's evidence therefore does not support (b) from a zero-success
  start.** It is consistent with (b) only if the multitask base already
  succeeds sometimes on the new family (zero-shot transfer under some token or
  geometry). A larger β or the EXPO §4.3 entropy backup are the paper-internal
  exploration levers.
- A port would need the base's zero-shot success on the target family measured
  as a gate before RL. Per SPEC §7 item 3, "needing a scripted bootstrap is
  itself a priced finding".

---

## 9. Open ambiguities a port must resolve

1. **γ and chunk discounting.** RT does not state γ (I2). FT says γ = 0.99,
   "applied consistently" with C. Choose 0.99^8 per transition vs 0.99, and
   whether the in-chunk reward is a discounted sum.
2. **Success mid-chunk.** When the tracker fires at step j < 8 inside a chunk,
   is the transition truncated to j steps, and is it discounted by γ^j? RT
   mentions special handling only for Kick/Balance ("reward windows containing
   terminal transitions, whose targets consist only of the observed reward").
3. **Timeout: terminal vs truncated.** RT treats it as a failure, r = 0, which
   implies terminal, but bootstrapping is not stated. Our critic cannot see time.
4. **Which base action the edit loss uses.** Eq. 8 samples (s_t, a_{t:t+C}) ~ D,
   i.e. the buffer's executed chunk, which may already be edited. That makes
   stacked edits possible. Alternatively the edit trains on fresh base samples
   at s_t. Not specified.
5. **Eval-time stochasticity.** Is the edit sampled or its mean at evaluation?
   The paper says only "final checkpoint … under the same latency condition"
   (VII-E5). Our suites need a deterministic, seeded protocol either way.
6. **Base update data.** Success-only (RT real) vs all data (RT sim) vs
   unspecified (FT). Also: with success-only, does demo-vs-online mixing follow
   the prior-data rule?
7. **What is frozen.** FT D.1: "Base-model image encoder weights are frozen
   during RL". RT VII-E2: the SigLIP vision tower is trainable. For us: freeze
   the trunk and fine-tune the head, or fine-tune all, or freeze all (FT B.2
   frozen ablation).
8. **Critic encoder identity and initialization.** The main text says
   "ResNet-50". The appendix describes basic blocks (3,4,6,3), which is the
   ResNet-34 layout. Initialization is not stated. Whether one encoder is shared
   by all 10 ensemble members is implied ("A single encoder") but not explicit.
   For us: fresh trunk vs a copy of the BC trunk.
9. **α0.** 0.01 (RT) vs 1.0 (FT). Target entropy −D/2 (RT).
10. **N.** 8 (FT) vs 32 (RT). RT says "a larger sampling number such as N=32
    is often required" for "high randomness of dynamic tasks". Our world is
    deterministic given the scene.
11. **Prior-data mixing.** Seeded vs a 50% batch fraction, chosen per task
    without stated criteria (Table IV).
12. **Demo → chunk transitions.** Every start index t, or stride C? What reward
    is assigned to demo chunks? Demos are success-only (dataset.py:142), so
    r = 1 only on the final chunk.
13. **Edit-scale units.** The paper scales in the VLA's normalized action space.
    Ours is native [-1, 1] with max_step. The grip dimension needs handling (X5).
14. **Update-cadence wording.** FT: "Updates per Episode" 1–6 and "one update
    per 40 environment steps" vs "UTD = 20". I read an "update" as one call of
    20 critic steps, consistent with RT VII-E4, but FT does not define it.
15. **Q_f details.** Ensemble of 2, no target, conditioning on the delayed obs.
    At d = 0 the delayed and current obs coincide. Whether Q_f's input includes
    the task token (multitask) is ours to decide.
16. **Determinism.** REDQ subset draws, edit sampling, N noise seeds and the
    augmentation RNG all need seed_from_path paths. Online RL makes bit-exact
    reruns depend on update ordering as well (iron rule: fully seeded).
17. **Applying a 64-candidate argmax to a multitask base.** The critic must be
    task-conditioned. Whether to use one critic across families or one per
    family is untested in the papers.
