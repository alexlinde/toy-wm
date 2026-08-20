# Pseudo-code diffs — CORAL / MoRE / VLA-OPD vs our stack (G1-(f) design input)

**Date:** 2026-08-12
**Method (user-directed, standing):** write pseudo-code for each
relevant paper's mechanism from its full text, write the matching
pseudo-code for OUR implementation from the actual code, and diff —
reading the diff for (a) possible impact on our numbers and (b)
possible defects in our implementation or in our understanding.
**Sources:** arXiv HTML full-text extraction passes (2026-08-12) for
2603.09298 (CORAL), 2606.29201 (Behavior Uncloning / MoRE),
2603.26666 (VLA-OPD); our-side pseudo-code ground-truthed from
`scripts/train_policy_distill.py` and
`src/jepawm/models/policy_distill.py` (line refs from the 2026-08-12
recon).

**Headline result of the exercise:** the method paid for itself before
any design was written — TWO of the three papers turned out to work
mechanically differently from the 2026-08-11 sweep's snippet-level
summaries, and one sweep claim was simply wrong. Corrections in §5;
the sweep file's §3/§4 relevance notes should be read with them.

---

## 1. Our reference pseudo-code (what the papers diff against)

### 1a. The BC trainer of record (dense aux10 recipe)

```
# scripts/train_policy_distill.py — recipe of record (aux10 / e3b_spec)
segments = build_segments_obs(demo_dirs, token_dirs,
                              kinds={grasp_place, push},
                              families=ALL)          # <- never filtered before G1-(f)
train, val = split_by_seed_tail(segments, tail=10)   # per family
for epoch, batch in loader:
    x   = concat[kept_proprio_goal_dims,             # detector dims dropped (DENSE_KEEP_IDX)
                 token_readout(frozen_16x16x192_tokens, goal)]  # cross-attn pool
    h   = GRU(GELU(Linear(x)))
    L   = MSE(chunked_action_head(h), a_chunk)       # chunk_k=8
        + CE(grip_head(h), grip, class_w=[8,1,8])
        + BCE(done_head(h), done, pos_weight=_pos_weight(train_segments))
        + 10.0 * masked_MSE(aux_pos_head(h), subject_xy)   # NaN-masked; retrieve roles only
```

### 1b. The conditioning machinery (advantage surgery, reused by the (f) token arm)

```
# src/jepawm/models/policy_distill.py::_trunk_input (886–934)
emb = nn.Embedding(n_bins, emb_dim)(bin_ids)     # zero-init; (B,T) ids, constant at deploy
x   = concat[kept_obs, token_feat, emb]          # third slot of the trunk input
# deploy: bin is a per-scene CONSTANT (policy_exec.py)
```

### 1c. Deployment (the adopted routed population)

```
# one s0 selection pass, then a chunked reactive policy
arm = router_s1(frozen_scene_tokens, goal)       # learned, per family
run(arm, chunked_exec, replan=none)
```

---

## 2. CORAL (2603.09298) — pseudo-code and diff

### Their mechanism

```
# stage 1: train base θ on diverse tasks; FREEZE forever
# stage 2: per task k, train LoRA adapter θ_k (rank 16/64, attn layers
#          of BOTH the VLM encoder and the action head); 1–5 epochs each
# inference (Algorithm 1):
k = LOOKUP(instruction)          # deterministic string→task-id; NO learned gate
unmerge(previous_lora); merge(θ_k)   # ~100 ms swap; zero added FLOPs
a = base_with_merged_lora(obs)
```

No loss stated (backbone-inherited). No gradient-conflict metric —
"entangled gradients / negative transfer" is asserted, and avoided
purely architecturally (disjoint per-task parameters). Joint FULL
fine-tuning collapses to 24.5% avg SR where per-task experts hold
~98–99% with 100% retention.

### Diff vs us

| CORAL | ours |
|---|---|
| frozen base + per-task LoRA experts | independent full ckpts per arm (the population) |
| deterministic instruction→id lookup | LEARNED s0 scene router (theirs is trivial because task identity is given; ours must infer the winning ARM from scene content — a harder problem than family lookup) |
| one expert merged at a time, hard switch | one ckpt selected at s0, hard switch — same runtime shape |
| joint-FT interference datum: 24.5% | our (f) arm U vs S measures exactly this, at matched family content and census truth |

**(a) Impact.** CORAL does NOT measure multitask economics — it never
trains a joint multitask arm on matched data (its 24.5% comparator is
joint FULL fine-tuning across 8+ real tasks, uncontrolled for data).
So it does not pre-answer (f); it supplies the interference PRIOR and
a cheaper population form (LoRA experts ≈ 26 MB/task vs full ckpts) we
could adopt later if population storage ever matters (it doesn't at
toy scale).
**(b) Defects surfaced.** (i) The 2026-08-11 sweep called CORAL's
routing "inference-time dynamic routing" — it is a hard lookup on the
given instruction; nothing learned. Corrected. (ii) Our (f) design
initially framed the token arm as CORAL-adjacent; the diff shows
CORAL's experts are capacity-ISOLATED (disjoint params), so if T
(shared params + token) fails where S (disjoint params) succeeds,
that is exactly the CORAL-consistent "conflict/capacity" verdict —
this sharpened the pre-committed decision matrix's mechanism fork.

---

## 3. Behavior Uncloning / MoRE (2606.29201) — pseudo-code and diff

### Their mechanism

```
# 1. π_θ0 = standard BC on MIXED-mode data (modes unlabeled at train time)
# 2. label editing data by mode; train K-way classifier g_φ on CACHED
#    π_θ0 features r(x); FREEZE φ
# 3. edit θ (<500 grad steps):
L = E_{x∈D_des}[ L_BC(x,θ) ]                              # retain
  + γ · E_{x∈D_undes, gated}[ −log Σ_{i∈S} softmax(g_φ(r_θ(x)))_i ]   # redirect
#    gate: apply redirect ONLY where q_φ(source_mode | r_θ(x)) < τ=0.5
# 4. discard classifier; deploy edited π_θ* unchanged
```

Key numbers: mixed-mode originals 21–50% SR → 72–98% after editing;
≈ filtered-retrain reference. Ablation: retain-only 49% / redirect-only
27% / full 84% — both terms load-bearing. Gate off (τ=1.0) drops
80.7→72.7%.

### Diff vs us

| MoRE | ours (the (f) T arm) |
|---|---|
| NO conditioning input; post-hoc WEIGHT EDIT via gradients through a frozen external mode classifier | task token as an input embedding, present from step 0 of training |
| mode variable exists only in the editing loss | mode variable exists only in the input |
| fixes a policy that already latched onto wrong modes | prevents the ambiguity from arising |
| needs mode-labeled editing data after the fact | needs family labels (free — `s["family"]` is on every segment) |

**(a) Impact.** MoRE is the strongest published evidence that
mixed-corpus mode ambiguity is a real, large, FIXABLE pathology
(doubling SR with <500 edit steps). For (f): if U underperforms S and
T recovers it, our token result and MoRE's editing result become two
mechanisms confirming one diagnosis. If T does NOT recover it,
MoRE-style post-hoc editing is the recorded alternative lever
(unscheduled) — it attacks mode commitment at a different point
(after training) and its ablation shows the retain term prevents the
capability loss our fine-tuning rounds kept hitting.
**(b) Defects surfaced.** (i) The sweep called MoRE "mode identity as
an explicit training-time signal, the stronger form of our option (C)
skill token" — wrong at mechanism level: there is no token, no input
conditioning; it is gradient routing through a frozen classifier.
Corrected. (ii) Their τ-gate lesson transfers: redirect pressure
applied where the policy is already confidently right DEGRADES it
(τ=1.0 ablation). Our token arm has no analogous risk (input
conditioning, no editing loss), but any future MoRE-style lever must
carry the gate. (iii) Their "filtered-retrain reference" column IS our
specialist arm S — MoRE validates S as the correct upper-reference for
a mode-ambiguity mechanism, which is how the decision matrix uses it.

---

## 4. VLA-OPD (2603.26666) — pseudo-code and diff

### Their mechanism

```
# teacher π_tea: frozen RL-trained expert emitting TOKEN-LEVEL DISTRIBUTIONS
# student π_θ: SFT-initialized VLA
loop:
  τ_1..τ_G ~ rollout(π_θ)                       # ON-POLICY, G=8 (GRPO-style groups)
  for every timestep t of every τ:              # NO filtering of any kind
      r_t = −log[ π_θ(a_t|s_t) / π_tea(a_t|s_t) ]   # reverse-KL intrinsic reward
      # stop_gradient on the π_θ term INSIDE r_t
  θ += α · (1/G) Σ_i Σ_t ∇_θ log π_θ(a_t|s_t) · r_t
```

Reverse KL (mode-seeking) is the load-bearing choice: Forward-KL
collapses early (~<25%), Hard-CE (DAgger-style hard labels) plateaus
(~50%), Reverse-KL climbs (~75%) — curve-read, no numeric table.
Student recovers 71.1 vs teacher 74.0 avg on RoboTwin2.0 from a 45.2
SFT init.

### Diff vs our pre-registered option (D)

| VLA-OPD | our (D) as pre-registered |
|---|---|
| ONE teacher (RL expert) | population of per-scene-assigned teachers (MOPD-shaped) |
| teacher emits token DISTRIBUTIONS; reverse-KL well-defined | **our arms emit chunked point actions (MSE heads) + grip class logits — reverse-KL over actions is UNDEFINED against a point-estimate teacher** |
| no filtering; every student-visited token supervised | (D) as sketched had per-state "relabeling" — i.e. hard targets, exactly the Hard-CE shape their curves show plateauing |
| policy-gradient update (RL-style), not supervised regression | (D) sketched as supervised DAgger-style fitting |

**(a) Impact.** Directly re-shapes (D) if it ever runs: (i) hard-label
DAgger relabeling is the published WORST variant of on-policy
distillation — (D) should supervise with a distributional signal;
(ii) that requires our teachers (or at least the student) to carry an
action DISTRIBUTION — either an MDN/Gaussian head (σ from the
teacher's chunk residuals) or a fixed-σ Gaussian surrogate, under
which reverse-KL reduces to scaled MSE plus a student-entropy term —
the entropy term is the part plain BC lacks and the part that
prevents the collapse their curves show; (iii) grip/done heads are
already categorical — reverse-KL is directly computable there.
**(b) Defects surfaced.** (i) The 2026-08-11 sweep claimed VLA-OPD
uses "selective filtering for stability" — two extraction passes
confirm NO filtering exists in the paper. Sweep corrected. (ii) The
sweep's option-(D) pin said "soft reverse-KL, not hard relabeling" but
missed that our population teachers cannot currently EMIT the needed
distribution — the real (D) prerequisite is a distributional action
head, which is a design item no prior round recorded. Now recorded
here. (iii) Their stop_gradient placement (inside the reward, not the
log-prob factor) is the kind of one-line detail a naive
reimplementation gets wrong; pinned here for any future (D) build.

---

## 5. Corrections to `research/2026-08-11_physical_ai_sweep.md`

1. §4 (CORAL): "inference-time dynamic routing" → deterministic
   instruction→task-id lookup over one-at-a-time merged LoRA experts;
   no learned gate; no measured gradient-conflict statistic; the
   joint-training comparator is FULL fine-tuning, not joint LoRA.
2. §3 (Behavior Uncloning): not a token/conditioning mechanism —
   post-hoc weight editing via a frozen mode classifier (redirect +
   retain + confidence gate). "The stronger form of our option (C)
   skill token" is withdrawn; it is a *different lever class*
   (recorded as the alternative if the (f) T arm fails to recover an
   interference gap).
3. §3 (VLA-OPD): "selective filtering for stability" is NOT in the
   paper — no filtering of any kind; every student-visited token gets
   the reverse-KL reward.
4. Option-(D) pin extended: reverse-KL OPD requires a distributional
   action head (teacher-side or student-side); our current MSE-chunk
   heads cannot express it. Prerequisite recorded, unscheduled with
   the rest of (D).

## 6. Design consequences fed into G1-(f) (pinned in `scripts/g1_f_multitask.sh`)

- The decision matrix's mechanism fork is CORAL-anchored: S beats U =
  interference at matched family content; T then separates
  mode-ambiguity (token recovers, MoRE-consistent diagnosis) from
  conflict/capacity (token fails, CORAL-consistent — disjoint
  parameters were the fix, not a mode variable).
- S is MoRE's "filtered-retrain reference" — the correct upper
  reference for a mode-ambiguity mechanism.
- No (D)-shaped machinery enters this round; the (D) prerequisites
  above are recorded for whenever consolidation re-arms.
