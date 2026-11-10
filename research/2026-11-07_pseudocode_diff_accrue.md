# Pseudo-code diff: ACCRUE (arXiv 2610.18596) vs the R5-recipe policy

**Date:** 2026-11-07 (R6 design input, written before the R6 design of
record). This is one of three sibling reads (one per RL paper). It
describes ACCRUE as written and maps it onto our code. It does NOT
recommend between methods.
**Method:** the standing paper pseudo-code diff protocol (format per
`2026-08-20_pseudocode_diff_r1_methods.md`). Every load-bearing claim
about the paper carries a section/equation anchor and a short verbatim
quote. Claims are labelled **[V]** (verified in the full text) or
**[I]** (inferred, with the reasoning given).

> **Correction to SPEC §7 / three-month review wording.** SPEC §7 and
> `2026-11-07_three_month_review.md:194` describe ACCRUE as "full-policy
> RL with a distillation anchor". The full text says otherwise. The base
> policy is **frozen during RL**: "fine-tune the base policy at each
> stage on demonstrations observed so far and hold it fixed during RL"
> (§1). RL trains only a **lightweight actor and critic** that refine the
> base's reference chunk. The distillation anchor applies to that
> lightweight actor, not to the base. The base is changed only by
> supervised fine-tuning on accumulated demos between stages. ACCRUE's
> distinctive contributions are elsewhere: carrying the actor and critic
> across tasks, training the critic on current-task data only,
> distilling the actor toward cached targets, using a frozen external
> encoder, and conditioning the critic on the reference.

---

## 1. Sources

| Source | URL / version | Read |
|---|---|---|
| ACCRUE, Kim, Lee, Narang, Guo (NVIDIA/KAIST) | https://arxiv.org/html/2610.18596v1 (the unversioned `/html/2610.18596` is byte-identical; v2 returns 404). Abs page: "[Submitted on 13 Oct 2026]", v1 only | 2026-11-07, full text, HTML→text (stdlib parser) |
| same, PDF | https://arxiv.org/pdf/2610.18596v1, 15 pages: 12 of body, 3 of references. **No appendix exists.** | 2026-11-07, used only to extract Figure 4's in-plot labels |
| RL Token (RLT), Xu et al. (PI), ACCRUE ref. [36] | https://arxiv.org/html/2604.23073 (v2, 30 Apr 2026), §III–VI + App. B/C | 2026-11-07. This is ACCRUE's named base method for β, reference conditioning and reference dropout |
| FastTD3, Seo et al., ACCRUE ref. [29] | https://arxiv.org/html/2505.22642 (v3), §2 | 2026-11-07, design-choice sections only |
| FastSAC/FastTD3 sim-to-real recipe, Seo et al., ACCRUE ref. [28] | https://arxiv.org/html/2512.01996v1, §2.1 | 2026-11-07, hyperparameter sections only |

Downloads went to `scratchpad/papers/{accrue,rltoken,fasttd3,fastsac}/dl/` and were treated as untrusted data. Converters were run with `python3 -I` from a separate `tools/` directory.

**Important scope fact [V]:** the paper has **no appendix or
hyperparameter table**. Batch size, learning rate, UTD, network widths,
C51 support and atoms, reference-dropout p, warmup size, target-network
rate and λ for simulation are all **unstated**. Where a port needs one of
these, §4 marks it as a translation and the prior comes from FastTD3,
FastSAC or RLT.

---

## 2. Reference pseudo-code (verbatim-anchored)

### 2.1 Setting [V]

```
# §3.2: K tasks, one per stage; task-incremental; boundaries+identities known
#   "Reward function r_t is sparse and emitted upon task success."
#   "a small expert demonstration set D^k (1–50 trajectories in our
#    experiments) becomes available for T^k"
#   "The base policy is fine-tuned on all demonstrations observed up to
#    that stage, D^{1:k}"
#   RL data: "new interactions collected exclusively from the current task
#    T^k"; plus "a bounded prior-task replay buffer B^{<k}, which contains a
#    subset of online experience retained from earlier RL stages"
# §3.1: pi_base outputs an H-step chunk; "We use the same horizon H for
#   prediction and execution in all experiments." Accessed "only through
#   this input–output interface" (architecture-agnostic).
# Objective (§3.2 eq.): mean over tasks 1..k of discounted return of pi^k.
```

### 2.2 Inputs (§4.1) [V]

```
E      = "off-the-shelf visual encoder ... independent of the base policy
          and remains frozen across stages"       # DINOv3 (§5.2)
s_t    = (E(I_t), q_t)                            # q = proprioception
         # actor and critic each own a "lightweight trainable projector"
         # "The replay buffer B^k stores s_t rather than the outputs from
         #  these trainable projectors."
a~_t   ~ pi_base^k(I_t, q_t, l^k)                 # reference chunk, H x d
actor  : a_t ~ pi_theta(s_t, a~_t)
critic : Q_psi(s_t, a_t, a~_t)                    # critic ALSO sees a~
         # "Unlike RL Token (36), which conditions only the actor on a~, we
         #  condition the critic as well, because the action value is
         #  task-dependent and the reference provides task contexts."
         # s_t carries NO language/task id; task enters only through a~.
ref-dropout: "replacing a~ with zeros for a random fraction p of each
         batch for both networks"                 # p: UNSTATED
```

### 2.3 Current-task off-policy RL (§3.3, §4.2) [V]

```
init   : "Actor and critic network parameters are randomly initialized
          only at the first stage." Stage k>1: init from (theta^{k-1},
          psi^{k-1}).
warmup : B^k "seeded with warmup episodes collected by executing the base
          policy pi_base^k"                        # count: UNSTATED
actor  : L_cur(theta; B^k) = E_{(s,a~)~B^k, a~pi_theta(s,a~)}
             [ -Q_psi(s, a, a~) + beta * ||a - a~||_2^2 ]          (Eq. 1)
critic : Q_hat = R_t^(H) + gamma^H * Q_psi'(s_{t+H}, a_{t+H}, a~_{t+H}) (Eq. 2)
         R_t^(H) = sum_{h<H} gamma^h r_{t+h}; psi' = target critic;
         a_{t+H} sampled from the actor (stochastic learner) or "formed
         using the target-action rule for deterministic learners"
         "the critic predicts a categorical return distribution over a
          fixed support ... We train the critic with cross-entropy loss
          (1), which we found more stable under sparse reward."  # C51
transition stored: (s_t, a_t, a~_t, R_t^(H), s_{t+H}, a~_{t+H})  (Alg.1 l.7)
         # stored once per chunk: Alg.1 loop "for t = 0, H, 2H, ..."
learner: FastSAC (sim, §5.2) / FastTD3 (real, §5.3)
```

### 2.4 Continual operation (§4.3, Alg. 1) [V]

```
handoff after stage k-1: (theta^{k-1}, psi^{k-1}, B^{<k})
B^{<k}  = "the last N training episodes of each completed task in a pooled
           memory", giving (k-1)N episodes
         # each stored a~_j "is the action chunk generated by pi_base^i at
         #  collection time and is retained unchanged"
cache   (before stage k; Eq. 3):
         a^_j^{k-1} = pibar_{theta^{k-1}}(s_j, a~_j)  for j in B^{<k}
         # pibar = "deterministic evaluation output, obtained without action
         #  sampling or exploration noise"
         # "These targets remain fixed throughout stage k, and the teacher
         #  copy is discarded after caching." Targets are refreshed from the
         #  preceding-stage actor at EVERY stage (so older tasks' targets
         #  chain through each successive actor).
anchor  : L_prior(theta; B^{<k}) = E_{j~B^{<k}} || pi_theta(s_j,a~_j) - a^_j ||_2^2   (Eq. 4)
total   : L_pi(theta; k) = L_cur(theta; B^k) + lambda * L_prior(theta; B^{<k})      (Eq. 5)
batching: "each actor update uses a 1:1 ratio of current-task and prior-task
           samples, drawn in separate minibatches"
critic  : TD on B^k ONLY. "we apply critic TD and the actor RL objective only
           to B^k, while using B^{<k} only to match the current actor to the
           preceding-stage actor" / "we do not use prior-task replay for
           critic updates or for the actor objective in Eq. (1)."
base    : pi_base^k = SFT on D^{1:k}, held fixed during stage-k RL.
eval    : after each stage, base^k + actor^k evaluated on all tasks so far,
          with FRESH references from pi_base^k (§4.3 last para).

# Algorithm 1, one stage (verbatim structure)
1  init pi_theta, Q_psi from theta^{k-1}, psi^{k-1}
2  cache a^_j for j in B^{<k}                               (Eq. 3)
3  collect warmup rollouts from pi_base^k
4  for t = 0, H, 2H, ...:
5    s_t = (E(I_t), q_t);  a~_t ~ pi_base^k(.|I_t, q_t, l^k)
6    execute a_t ~ pi_theta(.|s_t, a~_t); observe R_t^(H), s_{t+H}
7    store (s_t, a_t, a~_t, R_t^(H), s_{t+H}, a~_{t+H}) in B^k
8    update psi on B^k                                       (Eq. 2)
9    update theta on B^k ∪ B^{<k}                            (Eq. 5)
11 return last N episodes of B^k, handoff (theta^k, psi^k)
```

### 2.5 Experimental settings [V unless marked]

```
SIM (§5.2): FORGE (3 tasks, 4 orderings) and AutoMate (four 5-stage
  sequences); Isaac Lab; 6-D EE-delta actions; 4 seeds each.
  "Each stage runs 64 parallel environments for a budget of 500K
   environment steps, is evaluated every 50K steps, and terminates an
   episode on success."
  reward: "we label the final three steps of a successful episode with a
   reward of 1 so that the terminal chunk carries a learning signal";
   gamma = 0.997
  base: GR00T N1.7, "fully fine-tuned at each stage on 1 demonstration for
   1000 gradient steps on AutoMate, and on 10, 20, and 50 demonstrations
   for gear meshing, nut threading, and peg insertion, respectively, for
   2000 steps on FORGE"
  RL: "FastSAC (29) over chunks of length H=16 on frozen DINOv3 features
   (30), with 50 (AutoMate) / 100 (FORGE) retained episodes per stage"
  low-dim input in sim INCLUDES object/task state, inferred from §5.3:
   "Unlike in simulation, the low-dimensional input contains only the
   robot's seven joint positions, without additional object- or
   task-state information."                       [V for real; I for sim]
REAL (§5.3): DROID; NIST board (3 stages), AutoMate (5 stages)
  base: pi_0.5, LoRA-fine-tuned on 10 (NIST) / 5 (AutoMate) SpaceMouse demos
  RL: FastTD3 ("explicit control of exploration noise avoids erratic contact
   behavior"), H=10, N=20 retained episodes per stage; asynchronous
   actor/learner "similar to (7)"
  reward: "sparse on episode success, labeled by an operator"
  stop rule: running success over 20 episodes reaches 95% (19/20)
HYPERPARAMETERS (§5.1, the ONLY ones given):
  lambda = 1.0 (real NIST, "more diverse"), 0.1 (real AutoMate, "more
   closely related"). Rule: "favoring stronger distillation when
   successive tasks share fewer behaviors". SIM lambda: UNSTATED.
  beta = 0.1 in simulation, 10.0 on hardware.
```

### 2.6 What the named prior methods pin (used only to fill gaps)

- **RLT [V, 2604.23073].** The actor is Gaussian. Eq. 4 there reads "N(μ_θ(x, ã), σ²I)" with "a small fixed standard deviation" (App. B). Actor and critic are MLPs, "two-layer MLP (hidden dimension 256)" or "three-layer MLP with hidden dimension 512" for the hardest task. The critic is a twin ensemble that takes the minimum. The reference "is masked out at 50% during training and always provided during inference" and goes **only to the actor** in RLT. The RL chunk is shorter than the base chunk: C=10 out of H=50 ("We choose C<H to give the policy the ability to be more reactive"). RLT also samples action chunks at stride 2 and uses "two critic updates for each actor update" with "update-to-data ratio of 5". ACCRUE does **not** say whether it inherits the stride, the UTD or the critic/actor update ratio.
- **FastTD3 [V, 2505.22642 §2.1].** C51 distributional critic with tunable v_min/v_max. Clipped double Q. Critic MLP 1024-512-256, actor 512-256-128. Batch "32,768". Mixed exploration noise with σ_max = 0.4. Low UTD.
- **FastSAC recipe [V, 2512.01996 §2.1].** C51 critic; mean of twin Qs beats the minimum when used with LayerNorm. Adam lr 3e-4, wd 0.001, β₂ 0.95. Max σ 1.0, initial α 0.001 with auto-tuning. γ 0.97–0.99. FastTD3 noise (0.01, 0.05).

---

## 3. Our current system (from the code)

```
# --- trunk (toy_wm/train/trunk.py) ---
obs     = frame_t, frame_{t-1}: uint8 64x64x3 -> /255 (dataset.py:23-26)
proprio = (eff_x, eff_z, grip_prev, latched); coords /32-1 (dataset.py:29-34)
conv    = 3x [Conv s2 + GroupNorm + ReLU] 3->32->64->64       (trunk.py:55-59)
kp      = SpatialSoftmax-32 on 8x8 -> [B,32,2]                 (trunk.py:60, 14-36)
cond    = MLP([kp_t, kp_{t-1}, proprio_mlp(q)]) -> 128-d        (trunk.py:65-67, 81-89)
          # proprio is ALREADY inside cond (trunk.py:86-87)
aux     = ssm_aux head on cond -> 8 targets/slot (present,x0,goal_x,shape),
          weight AUX_W=0.1, train-only                         (model.py:96-98, 229-238, 33)
task    = task-token embedding (16-d) appended AFTER the trunk  (model.py:189-194)
          # cond itself is task-agnostic; the head sees cond ++ task_emb
# --- heads ---
dp      = 1D FiLM U-Net (64,128,256) over [B,3,16]; DDPM-100, squaredcos,
          eps-pred, clip                                       (heads/dp.py:50-111)
          sample(): full 100-step DDPM ancestral, seeded gen    (heads/dp.py:113-131)
          # NOTE: "DDIM-10 deploy" (memo §1) exists only in web/lib/policy.ts;
          # every lab census used DDPM-100.
l1      = MLP 512-512 -> 16x3, masked L1                        (heads/l1.py:9-31)
params  = dp+ssm_aux+task: trunk 0.134M, head 1.540M, total 1.68M;
          l1 total 0.50M   (computed 2026-11-07 from config_for(...))
# --- train (toy_wm/train/train.py) ---
data    = success-only filter, last-N val split per corpus     (dataset.py:142-146)
chunks  = T_p=16 targets per frame, repeat-last pad + mask     (dataset.py:105-121)
opt     = AdamW lr 1e-4 (0.95,0.999) wd 1e-6, warmup+cosine   (train.py:150-159)
EMA     = DP-faithful power 0.75                               (train.py:27-41, 160)
loop    = uniform sample over all families' samples, 60k steps (train.py:173-185)
select  = none: the FINAL ckpt (EMA for dp) is the artifact    (train.py:1-4, 220)
# --- deploy (toy_wm/train/policy.py) ---
every T_a=8 steps: chunk = model.sample_chunk(obs_t, obs_tm1, q, gen,
          stage=None, task=task_id, chan)                      (policy.py:117-137)
          gen seeded from "sample/{seed_path}/{replan_count}"  (policy.py:122-124)
execute buffer[0:8]; grip binarized a[2] > 0.5                 (policy.py:139-147)
# --- env / truth ---
rollout : per step render -> policy.act_pixels -> clip dx,dz to [-1,1]
          -> world.step -> tracker.update(priv)               (rollout.py:76-107)
          oracle_stage(priv) is computed and passed to pixel policies
          (eval-only token rows; ignored when stage_mode="null") (rollout.py:83-85)
success : |x - goal| <= tol 3.0 AND speed <= v_settle 0.5 for
          hold_steps=10 consecutive steps; conjunctive for F2;
          pedestal-height check for F3                         (truth.py:32-40, 64-78, 91-97;
                                                                constants.py:108-112)
episode : terminates AT the success step; else timeout t_max=150
          (two-stage 300)                                      (rollout.py:65, 104-107; constants.py:113-114)
control : dt 1/120 x 8 substeps = 15 Hz                        (constants.py:64-65, 80-81)
```

---

## 4. THE DIFF: what running ACCRUE on the R5-recipe base requires

Classes: **faithful** (as written), **scale** (resized, structure kept),
**substrate** (forced by our world or our rules), **A7** (forced by the
iron rule), **off-paper** (the paper does not cover the case, so the port
must choose), **translation** (a paper number mapped to ours; flagged).

### 4.1 Pseudo-code of the port

```
# frozen
pi_base = R5 ckpt (dp|l1, ssm_aux trunk, task token), EMA weights,
          eval mode; no grads                                   [Δ1]
E(I_t, I_{t-1}, q) = frozen copy of pi_base.trunk -> cond (128)  [Δ2]
s_t = (cond_t, norm_proprio(q_t))                                [Δ2]
# new modules (new file, e.g. toy_wm/train/rl/accrue.py)
Actor  pi_theta(s, a~[0:8]) : proj(s) ++ flat(a~) -> MLP -> 8x3, tanh   [Δ3,Δ4]
Critic Q_psi(s, a, a~)      : proj(s) ++ flat(a) ++ flat(a~) -> MLP -> K atoms [Δ5]
target critic psi' (Polyak; rate unstated)                       [Δ5]
# per stage k (stage = one family's RL run)
B^k  <- warmup: pi_base rollouts on "rl/<fam>/..." scenes         [Δ7,Δ13]
for each chunk boundary t (every 8 env steps), 64 CPU envs:
    a~_t = pi_base.sample_chunk(...)[0:8]  (seeded, task token = fam)  [Δ12,Δ15]
    a_t  = pi_theta(s_t, a~_t) + exploration                     [Δ3]
    execute a_t (grip binarized at execution only)               [Δ3]
    r    = 1 on the success step(s) from SuccessTracker; never a policy input [Δ6]
    store (s_t, a_t, a~_t, R^(8), s_{t+8}, a~_{t+8}, done_success)       [Δ7]
    critic CE-TD on B^k only                                     [Δ5]
    actor: L_cur on a B^k minibatch + lambda * L_prior on a B^{<k} minibatch (1:1) [Δ9]
handoff: theta, psi, last N episodes of B^k -> B^{<k+1}; re-cache targets [Δ8]
deploy: ResidualActorPolicy = pi_base chunk -> E -> actor -> execute 8   [Δ14]
```

### 4.2 Delta table

| # | ACCRUE (as written) | Port onto R5 recipe | Class | Note |
|---|---|---|---|---|
| Δ1 | Base = GR00T N1.7 (sim, full FT) / π0.5 (real, LoRA). Re-fine-tuned at every stage on all demos so far, D^{1:k}, then frozen for RL (§3.2, §4.3) | Base = the R5 ckpt (1.68M dp / 0.50M l1), frozen. **Target (a):** no new demos, so the base is fixed for the whole program. That is a degenerate case of ACCRUE, never tested as such (Table 6 varies demo retention but always re-fine-tunes). **Target (b):** no teacher means no D^k, so the base cannot be fine-tuned on the new family | substrate / off-paper | ACCRUE always has 1–50 demos per new task (§3.2). The teacher-free family breaks its standing assumption |
| Δ2 | Frozen external encoder E (DINOv3), independent of the base, so that replayed s_t stay valid across base updates (§4.1). Ablation: stage-updated GR00T VLM features are worse, NBT 0.028→0.071 and FWT 0.854→0.814 (Table 4) | No pretrained models (SPEC §3). E = **frozen snapshot of the R5 trunk**: `Trunk.forward(...)["cond"]` (trunk.py:81-89) plus normalized proprio. Proprio is already inside cond, so passing q separately is redundant but faithful to s=(E(I),q). The aux-supervised cond carries attribute and goal binding (memo §1), which the critic needs. If the base is ever re-fine-tuned, E must stay the frozen snapshot, never the live trunk (the Table 4 hazard) | substrate | Risk the paper cannot speak to: DINOv3 is generic, while our E was trained on three families' visuals. Boundary 1 says an un-supervised trunk does not install new bindings, so a frozen E may not encode a new family's entities (target b) |
| Δ3 | Lightweight actor: Gaussian (FastSAC) or deterministic+noise (FastTD3) MLP over the H×d chunk, input (proj(s), ã). Sizes unstated (§4.1–4.2). **The actor's output is the executed chunk.** The base's head is untouched; the base only proposes ã | **New `ActorHead` (MLP). It does NOT replace the DP/L1 head.** The DP/L1 head becomes the reference generator. Output 8×3 in [-1,1]. Deployed action = actor output, with grip binarized >0.5 at execution as in policy.py:146. Replay must store the *continuous* actor output (the binarized value is not what the actor produced). Prior sizes: RLT 2×256 / 3×512; FastTD3 actor 512-256-128 | faithful (form) / translation (size) | No gradient ever flows through diffusion. Off-policy RL with a diffusion policy works here only because the diffusion model is frozen and acts as a proposal. The RL policy itself is a unimodal MLP whose modes come from the sampled ã (RLT §IV-B) |
| Δ4 | H_pred = H_exec (16 sim, 10 real), ã the same length as a (§3.1, §5.2–5.3) | We predict 16 and execute 8. The **RL chunk is C=8**, the executed span, and ã = base chunk[0:8]. Alternative: condition on the full 16-step ã and output 8 | off-paper (RLT-precedented) | RLT uses C<H (10 of 50). ACCRUE explicitly does not. Our 8 matches the measured reactivity optimum (memo §1, chunking) |
| Δ5 | Critic Q(s,a,ã), C51 categorical with CE loss, target critic, H-step backup (Eq. 2, §4.2). Atoms, support, twin/CDQ and τ unstated | MLP critic over [proj(s) ‖ a(24) ‖ ã(24)] with K atoms. Support [0, R_max]: R_max ≈ 3 with the 3-step label (Δ6) or 1 with a single terminal reward. Twin vs single, and min vs mean, are a port decision (FastTD3: min; FastSAC recipe: mean with LayerNorm) | faithful / translation | Critic inputs contain no priv_state (Δ17) |
| Δ6 | Sparse success reward; "final three steps" of a success labelled 1; γ=0.997; episodes end on success (§5.2). Real: operator label | r from `SuccessTracker.update` at t_success (rollout.py:104-107), which already requires 10 settled steps (truth.py:32-40). γ=0.997 at 15 Hz gives γ^8=0.976 and γ^150=0.64 (γ^300=0.41 for two-stage). Labelling the last 3 steps is optional: under an 8-step chunk backup a single terminal 1 lands in the final chunk's R^(8) anyway (§7) | A7 / translation | Timeout handling is unstated (§9). Port: done=1 on success only, and timeout = truncation that bootstraps |
| Δ7 | B^k = base warmup episodes + actor episodes, current task only. One transition per chunk (Alg. 1 l.4). Size unstated; "~3%" at N=100–200 implies a few thousand episodes per stage [I] | B^k per family stage, storing (s_t 132-d, a_t 24, ã_t 24, R^(8), s_{t+8}, ã_{t+8}, done). That is about 62.5K transitions per 500K env steps, small enough for CPU RAM. Store scene seed paths too, so that the 20+20 video protocol can replay any episode deterministically | faithful / substrate | Stride subsampling inside chunks (RLT stride 2) is not stated for ACCRUE (§9) |
| Δ8 | **Anchor set B^{<k} = the last N *RL training episodes* of each completed RL stage**, with collection-time ã kept. Targets â = previous-stage actor's deterministic output, re-cached every stage (Eq. 3) | **Our three BC families have never been RL'd, so ACCRUE defines no anchor for them.** At stage 1, B^{<1} is empty and a freshly initialized actor drives all families. Port options (all off-paper): **(i) "stage-0" pseudo-memory.** Per BC family, N base rollouts on rl-namespace scenes, storing (s, ã), with target â := ã. The "preceding deployed behaviour" of a never-RL'd family IS the base pass-through. This is the closest in spirit. **(ii)** Teacher-demo states from the retained corpora, ã sampled from the base at those states (seeded), â := ã. **(iii)** Teacher actions as targets. That is a BC anchor, not ACCRUE. **Mapping:** our retained BC corpora play ACCRUE's **D^{1:k}** role, the base fine-tune set that Table 6 shows matters for base and post-RL retention. They are *not* ACCRUE's anchor set | off-paper | This is the largest structural gap. The paper never applies a stage-k actor to a task that never had RL |
| Δ9 | L_prior = L2(π_θ(s_j,ã_j), â_j). λ = 1.0 for diverse, 0.1 for related (real). Sim λ unstated. 1:1 separate minibatches. N = 50/100 sim, 20 real. Ablation optimum N=100 ("~3% of the total replay buffer"), and N=200 is *worse* (Table 5) | λ = 1.0. Our families demand different methods (push vs carry, R3 §3), so the paper's own rule says "share fewer behaviors". N = 100 per family. 1:1 minibatches as written | translation | Whether reference dropout applies to the anchor minibatch is unstated (§9) |
| Δ10 | β = 0.1 sim, 10.0 real (§5.1). Table 4: β=0 leaves retention unchanged but cuts FWT 0.854→0.763 | β = 0.1 (sim value). Scale caveat: our actions are already in [-1,1] and Q ∈ [0, R_max]. Their action normalization is unstated and their own range spans 100× | translation | β is what makes the RL a *local* edit. This matters for the decision-point question (§8a) |
| Δ11 | Reference dropout on both networks, fraction p unstated (§4.1) | p = 0.5 (RLT's actor value), applied to actor and critic as ACCRUE specifies. Never applied at deploy (RLT App. B: "always provided during inference") | translation | Same mechanism as our R4 channel dropout (boundary 3: an always-present channel gets trusted) |
| Δ12 | ã sampled from the base at each chunk (Alg. 1 l.5) | ã = `PolicyModel.sample_chunk` with `stage=None`, the family's task token, and a seeded gen (policy.py:117-137). The lab sampler is **DDPM-100** (heads/dp.py:118). RL calls it once per 8 env steps. Choices: keep DDPM-100, which matches the censused base, or port the web's DDIM-10 for speed, which changes the ã distribution and requires re-censusing the base as the reference | substrate | For the L1 base, ã is deterministic, so the "mode information" argument (RLT) is moot. Dropout still applies |
| Δ13 | 64 parallel envs, 500K env steps per stage, eval every 50K (§5.2) | 64 CPU envs (2D sim), 500K control steps per family stage, which is at least 3.3K episodes at T=150 (more when successes end episodes early). Scenes come from a new namespace, e.g. `rl/<fam>/...`, disjoint from `suite/` and the demo namespaces (CLAUDE.md iron rule; SPEC §7) | translation | Wall-clock budget is not given in the paper, so none can be translated |
| Δ14 | Metrics select per stage: c_{i,i} = max_e and c_{i,j} at "the earliest maximizing checkpoint e*_i" (§5.1). It is unstated whether the handoff uses e* or the final ckpt | Our rule (R1 diff D7): **final checkpoint, no selection**. Per-family census + paired McNemar vs the base and vs the previous stage. NBT and F_final are recomputed as census deltas. The 50K dev-suite evals are monitoring only. New `ResidualActorPolicy(PixelPolicy)` beside `CheckpointPolicy`, plugged in as `ckpt:` / a new policy prefix for collect/evaluate | deliberate (stricter) | ACCRUE's NBT is measured from the *peak* of a training curve. Our final-ckpt census will read more pessimistically for the same behaviour |
| Δ15 | Actor and critic are task-agnostic. Task context arrives only through ã from the instruction-conditioned base (§4.1) | Same structure. The base gets the task token (model.py:189-194; policy.py:129-132) and cond is task-agnostic. **Target (b):** the base has no row for a new family (TASK_NULL=3), so ã carries no task information. The port must then either add a task/goal input to the actor and critic (off-paper) or rely on goal-in-pixels decodable from E (see Δ2 risk) | off-paper (b only) | — |
| Δ16 | Asynchronous actor/learner (real only) | Synchronous loop (sim) | scale | — |
| Δ17 | Sim s_t includes object/task state (inferred from the §5.3 contrast); real s_t = DINOv3 + 7 joint positions | s_t = frozen-trunk features from pixels + 4-d proprio only. **No priv_state anywhere in actor or critic inputs.** This is ACCRUE's *real-robot* configuration, not its sim one | A7 | The sim tables (1, 2, 4–7) were obtained with richer state than A7 allows (§7) |
| Δ18 | Each stage starts from (θ^{k-1}, ψ^{k-1}). The critic is never reset. Ablation: resetting the critic gives NBT 0.042 vs 0.028 and FWT 0.841 vs 0.854 (Table 4) | Same. Stage order across families must be pre-registered: their Fig. 3 uses 4 orderings because order matters (§5.2) | faithful | Order effects are a census cost: one ordering = one read |

### 4.3 What stays untouched

Trunk and head code, the trainer, corpora, suites, the truth predicate,
the constants and the rollout engine are all unchanged. RL only *adds* a
reward tap on `tracker.update` inside an RL-specific rollout wrapper. The
existing `rollout()` stays the census engine. Teachers are not involved.

---

## 5. Compute / sample budgets and base scale (exact sources)

| Item | Value | Source |
|---|---|---|
| Sim env steps per stage | 500K, with 64 parallel envs, eval every 50K | §5.2 [V] |
| Sim totals | FORGE 3 stages = 1.5M steps per sequence; AutoMate 5 stages = 2.5M. × 4 sequences × 4 seeds | §5.2 + Fig. 3 [V]; arithmetic [I] |
| Sim episodes | not stated. "N=100–200 ≈ 3% of the total replay buffer" implies ~3.3K–6.7K episodes per stage, i.e. ~75–150 steps per episode | §5.4 [V] + inference [I] |
| Gradient updates, UTD, batch, lr | **not stated** | — |
| Sim wall-clock / GPUs | **not stated** | — |
| Base fine-tune (sim) | GR00T N1.7 full FT: AutoMate 1 demo/task × 1000 steps; FORGE 10/20/50 demos × 2000 steps | §5.2 [V] |
| Base fine-tune (real) | π0.5 LoRA, 10 (NIST) / 5 (AutoMate) teleop demos per task | §5.3 [V] |
| Real RL time | 31.0%–68.5% reduction in time to 95% vs single-task RL. Per-panel labels (Fig. 4, PDF p.10): NIST s2 7.3 min/38.7%, s3 7.4 min/42.9%; AutoMate s2 11.7 min/35.1%, s3 8.4 min/68.5%, s4 3.8 min/61.0%, s5 10.8 min/31.0%. The text says the shaded span is "robot interaction time saved"; whether each minute label is the saving or ACCRUE's time to threshold cannot be resolved from text | abstract, §5.3, Fig. 4 [V numbers; semantics I] |
| Real retention eval | 20 trials per earlier task at the end of each later stage | §5.3, Table 3 [V] |
| Base scale | GR00T N1.7, π0.5, Fast-WAM (Table 7). **Parameter counts are not stated in the paper.** Actor and critic are described only as "lightweight" | §3.1, §5.2–5.4 [V absence] |
| Our base scale | 1.68M params (dp) / 0.50M (l1), trained from scratch | computed 2026-11-07 from model.py |

---

## 6. Ablations, negatives, limitations; how "near-zero forgetting" is quantified

**Metrics (§5.1) [V].**
- FWT = mean training success on the new task over the eval grid. This is a learning-curve area.
- NBT_k = mean over later stages of (c_{k,k} − c_{m,k}), measured from the per-stage peak.
- AUC combines the two.
- ACC_final = end-of-sequence mean success.
- F_final = mean over k<K of (c_{k,k} − c_{K,k}).

**"Near-zero forgetting" in numbers [V]:**
- Sim NBT 0.065 / F_final 0.068 on FORGE and 0.047 / 0.054 on AutoMate (Tables 1–2). That is a 5–7 point mean loss relative to peak, not zero.
- Real: every earlier task ≥18/20 and "19.4 on average" (Table 3). The intro rounds this to "approximately 97%".
- No variances, CIs or significance tests appear in any table.

**Main comparisons, read faithfully [V]:**
- ACCRUE is best on NBT and F_final *among the matched shared actor-critic methods* only. The external Simple Recipe (on-policy RL of the full VLA) forgets **less**: NBT 0.038/0.016 vs 0.065/0.047. It learns new tasks worse: FWT 0.586/0.730 vs 0.823/0.848.
- Isolated (one learner per task) matches ACCRUE's ACC_final: 0.919 vs 0.917 on FORGE, 0.879 vs 0.863 on AutoMate.
- On FORGE, ER beats ACCRUE's FWT (0.833 vs 0.823) and Sequential nearly matches it (0.819).
- ER, i.e. the RL objective on the retained memory, forgets *more* than plain Sequential on FORGE: NBT 0.518 vs 0.427. This is the paper's evidence that replay through an RL loss erodes prior behaviour.
- Base → ACCRUE ACC_final: 0.687→0.917 (FORGE) and 0.757→0.863 (AutoMate). This is the paper's "RL lifts a demo-fine-tuned base" number.

**Ablations, FORGE sequence S1 only (Table 4) [V]:**

| Variant | Effect |
|---|---|
| DINOv3 → stage-updated GR00T VLM features | NBT .028→.071, FWT .854→.814. Confounded: it also changes the encoder |
| Remove ã from the actor | NBT .035, FWT .807 |
| β = 0 | FWT .763, retention unchanged |
| Reset critic | NBT .042, FWT .841 |
| Critic also on B^{<k} | F_final .037→.067 |

All deltas are small and come from a single sequence with no error bars.

**Retained-episode budget N (Table 5) [V]:**
- N=10–20 is insufficient: F_final 0.19/0.17.
- N=100 is best: F_final 0.062.
- N=200 is worse: F_final 0.083. "Effective continual post-training does not follow directly from replaying more prior data."

**Base forgetting (Table 6) [V]:**
- Keeping 5% instead of 100% of prior demos for base SFT drops base SR from 0.71 to 0.58 and raises ACCRUE F_final from 0.037 to 0.113.
- ACCRUE is degraded in that case, but retains more than ER does.

**Base family (Table 7) [V]:**
- With a Fast-WAM base, ACCRUE gets NBT 0.035 and ACC 0.905. ER does much worse.
- "Base SR" is a single multirow cell shared by the ER and ACCRUE rows of each block: 0.710 for GR00T, 0.347 for Fast-WAM.

**Limitations as stated (§6) [V]:**
- "task sequences of up to five stages".
- Memory is "bounded per task", so it grows linearly. Future work: "longer task sequences under a fixed total memory budget".
- Untested on "less closely related tasks".
- No cross-embodiment test.

**Unreported [V absence]:**
- Failure-mode analysis, videos and qualitative failure taxonomy.
- Exploration or instability incidents.
- Any task where the base starts near 0% success.
- Any multi-stage or sequencing task: all tasks are single insertions or meshing.
- Real-world baselines beyond single-task RL: "a full baseline sweep is not feasible at this scale".

---

## 7. A7 compatibility

**Sparse terminal 0/1 reward with no shaping: yes, as the paper's own
form [V].** "Reward function r_t is sparse and emitted upon task success"
(§3.2). In sim the reward is the simulator's success check; on the robot
it is an operator label. Our `SuccessTracker` predicate evaluated at
episode end is exactly the "score only" shape SPEC §7 sanctions. Two
details must be argued in the design of record:

1. **The 3-step label.** "we label the final three steps of a successful episode with a reward of 1 so that the terminal chunk carries a learning signal" (§5.2). This is still a function only of the terminal success event: no distance terms, no privileged shaping. Under our 8-step chunk backup a single terminal 1 already falls inside the last chunk's R^(8). So the label is either dropped, keeping strict terminal reward, or argued as an A7-neutral re-indexing of the same terminal event. The likely reason they needed it (partial final chunks dropped, or stride subsampling) is unstated (§9).
2. **Termination semantics.** Our episodes end on success after the 10-step hold (rollout.py:104-107), which matches "terminates an episode on success". Timeouts must be truncations that bootstrap. The paper is silent on this.

**Privileged state: the sim results used it; the real results did not
[V/I].** "Unlike in simulation, the low-dimensional input contains only
the robot's seven joint positions, without additional object- or
task-state information" (§5.3). So Tables 1, 2 and 4–7 come from actor
and critic inputs that include object/task state. Under A7, priv_state
never enters a policy input, so the A7-compatible evidence is the
**real-robot** arm (Table 3, Fig. 4): DINOv3 features + joints, operator
reward, two sequences, comparison vs single-task only. ACCRUE has no
asymmetric critic. The critic uses the same s_t as the actor, so no
privileged-critic argument is needed if we copy the real-robot inputs.

**Resets [V].** Sim uses standard parallel-env resets, as does our sim.
On the robot each episode starts "with the target object held by an
object-specific 3D-printed gripper", which is operator setup. Nothing
here conflicts with our sim.

**Human interventions [V absence].** ACCRUE uses none. RLT allows
optional interventions; ACCRUE never mentions them. Warmup is
base-policy rollouts.

**Demos [V].** ACCRUE *requires* 1–50 demos per new task for base
fine-tuning (§3.2). That is A7-neutral, since the demos come from a
teacher that acts on observables. It does collide with SPEC §7 target 3
("a task family with NO scripted teacher"). Using ACCRUE as written for
target (b) means either supplying a scripted bootstrap, which SPEC
already says is "itself a priced finding", or running the off-paper
no-demo variant (Δ1, Δ15).

**What the design of record must argue:**
1. reward = the terminal success predicate only, with or without the 3-step re-indexing;
2. RL scene namespace disjoint from the suites;
3. E = frozen own-trunk, which needs no pretrained model;
4. no priv_state in s_t (state that the sim tables used richer inputs);
5. the stage-0 anchor construction (Δ8), which is a design choice and not an A7 issue.

---

## 8. Fit to our two targets: what the evidence does and does not support

### (a) Closing BC residuals (endgame stop distribution; stage-boundary decisions) without regressing other families

**Supported:**
- RL on a lightweight actor over a frozen demo-fine-tuned base lifts end-of-sequence success over that base: 0.687→0.917 (FORGE) and 0.757→0.863 (AutoMate). These are contact-rich precision endgames (insertion, threading, meshing), the same "last millimetre" class RLT targets.
- Our boundary 6 residual is behavioural, not perceptual: the student inherits the demonstrator's stop distribution. The reward is the hold/settle predicate itself, so a critic over (s, a, ã) gets a direct signal on stopping.
- β biases learning toward local edits of ã, which is the right shape for decelerating or stopping earlier near the goal.
- Freezing the base means the base's competence on other families cannot be damaged by RL. Regressions can only come through the shared actor. For RL'd tasks, the cached-target anchor holds the actor to F_final ≈ 0.04–0.07 (sim) or ≥18/20 (real).

**Not supported:**
1. **Decision points.** Every ACCRUE task is a single-skill insertion. Nothing tests a residual that needs a *different mode* than the one the base proposed (R3 push↔carry dispatch, F2 stage sequencing). β pulls toward ã. The actor sees one sampled ã, and RLT's argument is that sampling preserves *the base's* modes, not that the actor can switch modes. β=0 cut FWT. Whether the critic can drive a non-local switch is untested.
2. **"Without regressing other families"** for families that never had RL. ACCRUE's anchor exists only for completed RL stages. A port needs the off-paper stage-0 memory (Δ8). With â := ã it is the natural extension, but it is unevidenced.
3. Boundary 4 (breadth at fixed capacity costs points at decision points and endgames). ACCRUE adds a shared actor of unstated capacity. It reports no capacity accounting and nothing on interference between tasks inside the actor, beyond NBT. Isolated ≈ ACCRUE on ACC_final suggests the shared actor costs little at 3–5 related tasks. "Less closely related tasks" is explicitly untested.
4. Effect sizes are 1–7 points between variants with no CIs. Our census + McNemar discipline will need its own power budget; the paper provides none.

### (b) A new teacher-free family from sparse reward only, on top of the multitask base, without forgetting

**Supported:**
- Only the forgetting half, and only by analogy. Once a family has had an RL stage, the cached-target anchor plus current-task-only critic retains it, with the numbers above.
- Critic inheritance gives modest forward transfer between *related* tasks: FWT 0.823 vs single-task 0.741 (FORGE) and 0.848 vs 0.807 (AutoMate); reset-critic ablation.

**Not supported (each is outside the paper's evidence):**
1. **No demos.** Every stage has 1–50 demos and a base that is competent on the task, with base ACC 0.69–0.76. The method is built as "local refinement of the base policy's action distribution rather than exhaustive search over Hd-dimensional action spaces" (§4.2). A base with no competence on the new family yields warmup episodes with no reward, so sparse-reward learning has no bootstrap. FastSAC/FastTD3 exploration from zero is not exercised.
2. **No task signal.** Actor and critic get task context only via ã (§4.1). A base never trained on the family gives task-uninformative ã. Adding a task or goal input is off-paper (Δ15).
3. **Frozen E.** DINOv3 is generic. Our frozen trunk was trained on the existing families. Boundary 1 says binding is installed only by supervision, so new-family entities may be invisible to s_t, and ACCRUE has no mechanism to update E.
4. **β prior.** With a useless ã, the β-penalty anchors toward a wrong proposal. β=0 is the paper's own FWT-losing ablation.

Read as written, ACCRUE's evidence covers target (b) only in its
*with-bootstrap* form, i.e. a scripted bootstrap or demos. SPEC §7
pre-prices that variant as a finding.

---

## 9. Open ambiguities a port must resolve

**Unstated in the paper:**
1. λ in simulation (only the real-world values 1.0/0.1 are given).
2. Reference-dropout fraction p. Whether it applies to the anchor minibatch, to target computation, or at eval.
3. Actor and critic widths, projector design, C51 atoms/support, twin vs single critic, min vs mean, τ, lr, batch, UTD, critic-to-actor update ratio, warmup episode count, exploration noise or SAC temperature.
4. Eq. 4 uses π_θ(s_j, ã_j) for the student. For a stochastic actor, is that a sample or the mean? The teacher is explicitly the deterministic π̄.
5. Whether the handoff and the cached-teacher actor are the final checkpoint or the earliest-maximizing e* used in metrics.
6. Partial final chunks at success, timeout bootstrapping, and why the 3-step label was needed.
7. Whether intermediate-step chunk subsampling (RLT stride 2) is used. Alg. 1 stores one transition per H.
8. Action normalization behind β (FORGE/AutoMate 6-D deltas). Episode length per task (only inferable from "~3%").
9. Whether B^k is capped or FIFO.
10. Semantics of the Fig. 4 minute labels (saved vs ACCRUE time).
11. GR00T N1.7 / π0.5 parameter counts (absent).

**Port-specific (ours to decide in the design of record):**
1. The stage-0 anchor for never-RL'd families: (i) base rollouts with â := ã, vs (ii) demo states with base-sampled ã. Δ8.
2. RL chunk C=8 with ã[0:8], vs conditioning on the full 16. Δ4.
3. E = frozen own-trunk cond, vs keypoints + proprio raw. Δ2.
4. Reference sampler: DDPM-100 (census-matched) vs DDIM-10 (web, faster, distribution shift). Δ12.
5. Store the continuous or the binarized grip in a_t. Δ3.
6. Family stage order (one ordering = one read; the paper averages 4). Δ18.
7. Task identity for a teacher-free family: base TASK_NULL ã plus an explicit actor/critic task input, vs goal-in-pixels via E. Δ15.
8. Census mapping of NBT and F_final under final-checkpoint, no-selection rules. Δ14.
9. Whether the dp or the l1 base is the reference generator. With l1, ã is deterministic and RLT's mode argument does not apply.
