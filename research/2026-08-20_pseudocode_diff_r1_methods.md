# Pseudo-code diff — R1 standing methods (Diffusion Policy / ACT / IBC) vs our planned r1-mini reimplementation

**Date:** 2026-08-20 (R1 opening; companion to
`2026-08-20_r1_design.md`). Written BEFORE the build: this doc is R1's
**reimplementation-fidelity contract** — every deliberate delta from the
reference recipes is named here with a rationale, so an R1 miss can be
audited against it (design §*failure routing*: instrument → fidelity →
substrate, never "the literature is wrong").
**Method:** the parent's standing paper-pseudo-code diff protocol
(`2026-08-12_pseudocode_diff_g1f.md` §method; format per
`2026-08-12_pseudocode_diff_chunked_exec.md`).
**Sources (verbatim-fetched today):** `tonyzhaozh/act` — `policy.py`,
`imitate_episodes.py`, `detr/models/detr_vae.py`, `README.md`;
`real-stanford/diffusion_policy` —
`config/train_diffusion_unet_hybrid_workspace.yaml`.
**Sources (orchestrator-verified quotes, prior sweeps):**
`2026-07-27_policy_observation_conditioning.md` (DP §3.2 receding
horizon, encoder findings, ACT TE §3.1, Octo/OFT head-regime line);
`2026-07-27_imitation_gap_and_privileged_teachers.md` (idle-poison,
IBC context). Recalled-unverified items are flagged inline.

---

## 1. Diffusion Policy (RSS 2023) — reference pseudo-code

Verbatim-verified from `train_diffusion_unet_hybrid_workspace.yaml`
unless marked otherwise.

```
# --- train ---
obs   = last n_obs_steps=2 frames (+ low-dim), encoder per camera view,
        ResNet-18 FROM SCRATCH, BatchNorm->GroupNorm, spatial-softmax
        32 keypoints                       [research doc §1.1, verified]
cond  = obs features as GLOBAL conditioning (obs_as_global_cond: True)
A0    = action sequence, horizon T_p=16, ABSOLUTE actions (task *_abs)
k     ~ U{0..99}; eps ~ N(0,I)             # DDPM num_train_timesteps=100
Ak    = sqrt(abar_k) A0 + sqrt(1-abar_k) eps   # squaredcos_cap_v2 schedule
loss  = MSE(eps_hat(Ak, k, cond), eps)     # prediction_type: epsilon
opt   = AdamW lr 1e-4 betas (0.95, 0.999) wd 1e-6, cosine + 500 warmup
EMA   = power 0.75, max 0.9999 (GroupNorm everywhere BECAUSE EMA+BN breaks
        — the yaml says so in a comment)
ckpt  = topk by test_mean_score (ROLLOUT score, rollout_every=50) —
        model selection is by rollout, NOT val loss  [yaml, verified;
        matches robomimic L3 "val loss is a poor guide"]
# --- deploy ---
every T_a=8 steps: sample A ~ denoise(N(0,I), 100 inference steps,
        cond=latest 2 obs); execute A[0:8]; replan
        # receding horizon; NO temporal ensembling  [research doc §3.2]
```

## 2. ACT (RSS 2023) — reference pseudo-code

Verbatim-verified from `policy.py` / `detr_vae.py` / `imitate_episodes.py`.

```
# --- train ---
z ~ CVAE encoder(qpos, action_seq)         # images EXCLUDED from encoder
a_hat = decoder(qpos, images, z)           # transformer, chunk k actions
loss  = masked L1(actions, a_hat) + kl_weight * KL(mu, logvar).sum(dims)
        # L1 not L2 (policy.py:30); KL summed over latent dims then
        # batch-meaned; latent_dim=32 HARDCODED (detr_vae.py:67)
# canonical scripted-sim invocation (README, verbatim — note it is the
# sim_transfer_cube_SCRIPTED task, i.e. a scripted teacher like ours):
#   kl_weight 10, chunk_size 100, hidden_dim 512, dim_feedforward 3200,
#   batch_size 8, lr 1e-5, num_epochs 2000; lr_backbone 1e-5
# images ImageNet-normalized; backbone ResNet-18 (ImageNet init
#   [recalled — verify in detr/backbone.py if it becomes load-bearing])
# --- deploy ---
z = ZEROS at inference (detr_vae.py:113) — NOT a prior sample; the
    "sample from prior" comment in policy.py is misleading. Verified.
without temporal_agg: query every k steps, execute the FULL chunk
    open-loop (imitate_episodes.py:248-261)
with temporal_agg: query every step, blend up to k overlapping
    predictions, w_i = exp(-0.01 i) favoring OLDEST  [chunked_exec diff
    §2, verified] — worth only +3.3pp and abandoned by the field
    (ALOHA Unleashed, LeRobot default, RTC's negative)  [research doc §3.1]
# chunking itself is the big term: k=1 ~1% -> k=100 ~44%  [verified quote]
```

## 3. IBC (CoRL 2021) — reference sketch and EXCLUSION

```
E(obs, a) energy model; train InfoNCE vs negative actions;
deploy argmin_a E via sampling/Langevin.
```

**Excluded as an R1 arm.** Grounds (all from the two 07-27 research
docs): DP beats IBC/LSTM-GMM by ~47% average on its benchmark suite;
IBC is documented "often gets stuck" on idle actions in real
experiments; the diffusion head is the field's successor on the same
task class (SPEC names diffusion and/or ACT as the R1 recipes; IBC is
their evidence ancestor). Cost of an EBM arm (negative sampling,
inference-time optimization, its own instability class) buys no new
answer to R1's question. Recorded, unscheduled; trigger: only if BOTH
funded expressive arms fail R1 *and* the failure audit points at the
head class rather than substrate/fidelity.

---

## 4. Our planned r1-mini (pseudo-code; the build contract)

Three arms share everything except the head. One trunk spec, one
execution protocol, one corpus.

```
# --- shared trunk ---
obs_t  = 2 most recent 64x64x3 frames (T_o=2, design R0 §4 pin)
enc    = per-frame SHARED small CNN (GroupNorm) -> spatial-softmax
         32 keypoints -> 64-d; concat 2 frames + proprio(4) MLP -> cond
         # from scratch, end-to-end (DP verified: e2e 94% vs frozen 58%)
actions: 3-dim (dx, dz, grip) already in [-1,1]; grip trained as
         continuous, binarized at >0.5 on execute
chunks : T_p=16 targets from every frame, tail-padded + valid mask
# --- heads ---
dp_mini : 1D temporal U-Net over the 16x3 action sequence, FiLM on cond;
          DDPM 100 train steps, squaredcos_cap_v2, epsilon-prediction,
          clip_sample; EMA weights for eval; inference = full 100-step
          DDPM (cheap at our scale; keeps the sim-faithful setting)
act_mini: transformer decoder, chunk 16 queries; CVAE latent 32,
          encoder sees (proprio, action_seq) — images excluded (faithful);
          masked L1 + 10 * KL; z=0 at inference (faithful to code)
l1_mini : deterministic MLP head -> 16x3 chunk, masked L1. The parent's
          head class under OUR chunking/exec — the B1 regime read
          (Octo diffusion-83/MSE-35 vs OFT L1~=diffusion when
          observation-rich; our goal lives in pixels, so this arm asks
          whether R1's task is already observation-rich enough)
# --- train (all arms) ---
AdamW lr 1e-4 (0.95, 0.999) wd 1e-6, cosine + 500 warmup, batch 64,
60k steps; val = held-out DEMO episodes, loss curves only — model
selection is NOT by val loss: fixed-length training, final checkpoint
(EMA for dp_mini) is THE evaluated artifact; dev-suite rollouts at
checkpoints are monitoring, not selection  [DP selects by rollout
score; we go one step stricter — no selection at all — to keep the
heldout read one-shot]
# --- deploy (all arms) ---
every T_a=8 steps: predict 16, execute 8, replan (receding horizon);
fresh obs every step for the 2-frame stack; no temporal ensembling
```

## 5. The delta table (fidelity contract)

| # | Reference | Ours | Class | Rationale |
|---|---|---|---|---|
| D1 | DP ResNet-18 per view, 2-6 cameras | one 64px view, small CNN + spatial softmax | scale | 64px toy world; structure kept (scratch, GroupNorm, spatial softmax, e2e) |
| D2 | ACT chunk k=100 @50Hz (~2s; ~4-5 chunks/episode) | k=16 @10Hz (1.6s; ~6 chunks/episode) | scale-matched | chunk-to-episode ratio preserved; also equalizes T_p across arms |
| D3 | ACT deploys full-chunk open-loop (no TE) | T_a=8 receding horizon, all arms | **controlled comparison** | head class is the ONLY arm difference; execution held fixed. **Pre-registered no-retrain fallback:** if act_mini misses the bar, re-run deploy full-chunk open-loop (exec-side only) before any diagnosis |
| D4 | ACT lr 1e-5, batch 8, hidden 512, ffn 3200 | lr 1e-4 shared, batch 64, smaller dims | scale | frontier-size transformer on 14-DoF bimanual vs 3-DoF toy; shared optimizer across arms beats per-arm folklore. If act_mini alone diverges in training, lr 1e-5 is the first pre-registered knob |
| D5 | ACT ImageNet-normalized, ImageNet-init backbone | [0,1] scaling, scratch | deliberate | no pretrained models (SPEC §3); DP's from-scratch line is the one we follow for all arms |
| D6 | DP trains ~3050 epochs / ACT 2000 | 60k steps (~200+ epochs at our corpus) | scale | fixed budget; loss/dev-rollout curves recorded so "undertrained" is auditable |
| D7 | DP evaluates topk-by-rollout checkpoints | final checkpoint only, no selection | stricter | keeps the heldout census one-shot; dev-suite curve still recorded |
| D8 | human/teleop demos (DP) | deterministic scripted teacher, noise 0.0 | substrate | ACT's canonical sim result is ALSO scripted-teacher (sim_transfer_cube_scripted) — precedent that the recipe works on scripted demos; noise-injection is a named diagnostic lever, unfunded |
| D9 | DP predicts absolute positions | delta actions (dx,dz) — the world's native action | substrate | our action space IS the delta; both papers' "position control" maps to what the env consumes. Recorded because action-space choice is a known DP sensitivity [recalled, unverified] |
| D10 | grip: none (DP push) / continuous joints (ACT) | continuous train, binarize >0.5 at execute | substrate | R1 never grips; head symmetry preserved for R2 |

## 6. Provenance ledger

**Verbatim (fetched 2026-08-20):** DP yaml (schedule, steps, EMA,
optimizer, horizons, GroupNorm, rollout-topk checkpointing); ACT loss
form (masked L1 + summed KL), latent_dim=32, z=0 inference, full-chunk
deploy, TE mechanism, README invocation (kl 10, chunk 100, hidden 512,
lr 1e-5, scripted-sim task).
**Research-doc-verified (07-27 sweeps):** DP T_o/T_p/T_a, encoder
findings incl. e2e-vs-frozen, idle-robustness quotes; ACT +43pp
chunking, +3.3pp TE, no-CVAE collapse 35.3→2%, TE abandonment; IBC
comparative numbers; Octo/OFT head-regime contrast.
**Recalled, unverified (flagged where used):** ACT backbone
ImageNet-init detail (D5 — moot, we go scratch); DP action-space
sensitivity folklore (D9); DP real-world DDIM usage (moot — we run
100-step DDPM).
