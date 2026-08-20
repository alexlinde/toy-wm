# Pseudo-code diff #3 — the 2026 WM-as-judge systems vs our WM instruments (G3 design input)

**Date:** 2026-08-12 (comparison #3 of the sequential program; feeds
the G3 design of record directly).
**Sources:** arXiv HTML for WorldGym 2506.00613v3, RoboWorld
2607.01060v4, dWorldEval 2604.22152v1, EV-WM 2606.13053v2 (rubric
texts / CEM counts flagged UNCONFIRMED where the fetch didn't expose
appendices); our side ground-truthed at `ecf173f` from
`src/jepawm/plan/{wm_rehearsal,wm_verify,predicates,kinematic}.py`,
`src/jepawm/models/{settle_readout,penetration_head,judge_value,value_head}.py`,
`scripts/{fit_judge_value,fit_value_baseline,diag_f3c_drift}.py`,
and the e3a artifacts under `runs/w2/g1_e3a/` (file:line refs via the
2026-08-12 recon).

**Headline:** the four published systems share ONE shape — roll the
policy closed-loop inside a generative WM for a full task horizon,
score the rollout externally, aggregate, correlate — and **none of
the four ablates the rollout away** (dWorldEval says so explicitly;
the other three simply don't report it). *[CORRECTED 2026-08-13
(confirmation pass, `research/2026-08-13_g3_confirmation_pass.md`):
the dWorldEval "says so explicitly" clause is WRONG — the quoted
sentence does not exist in the paper; all four are silent by
OMISSION, none explicit. The none-ablates claim itself was re-verified
against all four full texts (and WEAVER, making five) and STANDS.]* Our s0 arm-conditioned judge
(deployed AUC ~0.877 on KG2 with NO rollout) is exactly the ablation
the field skipped. G3's three-way read is therefore the missing
experiment, not a replication — provided three landmines recorded
below are pre-registered around.

---

## 1. The four reference pseudo-codes (compressed)

### WorldGym (2506.00613)
```
WM: latent DiT (SD3-VAE space), Diffusion Forcing; actions added via
    AdaLN-Zero; action-dropout training → CFG at inference
eval: for each of the SAME 10 recorded real trials per (policy, task):
    o = recorded initial frame
    loop: chunk_a = π(o)                    # chunk sized to π's native horizon
          frames = WM(chunk_a)              # denoise matching frame chunk
          o = frames[-1]                    # CLOSED LOOP
    score = GPT-4o(all frames, instruction) ∈ {0, 0.5, 1}   # TERMINAL, per-rollout
agg: mean over trials → per-task rate; r = 0.78 Pearson over 51
     (policy, task) points, 3 policies × 17 tasks; sim-real gap 3.3%
```

### RoboWorld (2607.01060)
```
WM: Wan2.1-1.3B video DiT → frame-causal AR; actions via cross-attn
    per frame (EE-cartesian space; joint-vel policies via adapter);
    2 fixed cams + wrist tiled 2×2 into ONE composite frame
    STEP FORCING: stochastic mix of (i) self-forwarded prior with
    stop-gradient, (ii) anchor steps grounded in noisy ground truth —
    both halves load-bearing (FVD 231 vs 294/258 ablated)
eval: 30 s closed-loop rollouts; 4,186 rollouts / 8 policies;
    score = GPT-4o with a GRADED 0-5 progress rubric, judging progress
    from FIXED views only and attributing artifacts to the wrist view
agg: policy ranking vs RoboArena leaderboard: r=0.989 / ρ=0.970;
    binary-vs-graded scorer ablation: ρ 0.970 → 0.922 (rubric is
    load-bearing); 100 H100-hours per leaderboard replication
```

### dWorldEval (2604.22152)
```
WM: masked discrete diffusion, ONE token stream (MAGVIT-v2 vision ⊕
    LLaDA text ⊕ FAST actions — actions are first-class tokens);
    sparse keyframe memory (K=4 low-res + absolute frame-index text
    tokens; removing it: r 0.91 → 0.786)
scorer: a PROGRESS TOKEN distilled INTO the WM at train time (VLM
    annotates progress; the WM learns to emit it, loss weight 2×) —
    NO VLM at inference; per-frame scalar; success iff terminal
    progress == 1.0
agg: J = mean success over N=20 (sim) / 30 (real) rollouts;
    r ≈ 0.91-0.93 across LIBERO/RoboTwin/real vs checkpoint truth;
    "initial frame only (no rollout): NOT TESTED" — verbatim
    [CORRECTED 2026-08-13: this quote does NOT exist in the paper
    (no Limitations/Future-Work section at all); the absence of a
    zero-rollout ablation is real but silent — confirmation pass.]
```

### EV-WM (2606.13053) — plan verifier, not policy ranker
```
latent dynamics F_θ(z_{t-k:t}, proprio, a_window) → ẑ_{t+H}
event decoder G_ψ(ẑ, history, task) → ê = {b, r, q, s, u}
S_EV-WM = S_task + λ_s·S_semantic + λ_p·S_physical − λ_u·U
CEM ranks candidates by S; conservative gate: accept the CEM winner
only when its verifier margin beats the demonstration action
```
Convergent twin of our `wm_verify` + predicates + rehearsal stack
(the 2026-07-27 sweep's assessment stands), with one term we lack
in-score: the explicit uncertainty penalty U.

## 2. Our instruments — pseudo-code (ground truth at `ecf173f`)

```
# rollout (the ONLY encode→roll→decode path, wm_rehearsal.py:325-383):
frame = GhostRenderer(kinematic_tape_state)      # poses-never-steps
z0 = encode(frame);  h = min(H*=5, avail)        # _HSTAR binding invariant
zp = patch_ar_rollout(jepa, z0, tape_actions)    # (h, N, D) tokens
read = settle_readout(zp[h-1])[class]            # ONE milestone, (x,z) + conf
# consumers: drift bar vs analytic release; per-push fold (Retrieve:
# WM read REPLACES the quasi-static estimate, then deterministic
# geometry re-checks run on folded state); penetration head on free
# milestones (ridge probe, AUC 0.946, max-not-sum risk)
# NOTE: the action tape is a PLAN's; no policy is ever in the loop

# scorers:
settle_readout : rolled tokens → position+conf (decode-native, conf
                 gate 0.3; per-class calibration incl. a k=4 CLIFF for
                 ball: 2.3-3.5 cm at k1-3 → 33 cm at k4-5)
predicates     : pure geometry on analytic/folded/sim positions
wm_verify      : REAL end-state pixels → detector → margin-tightened
                 claim (restrict-only; 1.5 cm; 0 phantoms ever)
s0 judge       : TokenReadout(s0 tokens, goal_x) ⊕ ArmEmbedding[arm]
                 → win logit; BCE on (scene, arm) win bits; scene-
                 disjoint band-stratified val; KG2 in-fit 0.89-0.95,
                 DEPLOYED ~0.877 pooled (see landmine 3)
value readout  : TokenReadout(rollout-frame tokens ⊕ proprio∪goal) →
                 BCE vs broadcast episode outcome; REAL frames only,
                 never WM-predicted; KG2 AUC 0.583 / 0.559 (×2)
```

## 3. Diff — convergences and gaps

| theirs | ours | note |
|---|---|---|
| dWorldEval's distilled progress token (no VLM at inference) | settle readout (decode-native, trained on rolled tokens) | CONVERGENT — both bake the scorer into/onto the WM's own representation; ours adds the conf gate + per-class calibration record |
| RoboWorld's artifact-view split (judge progress on clean views only) | conf-gating + decode-native training | same problem (generation artifacts read as task failure), different mechanism |
| RoboWorld graded 0-5 rubric, LOAD-BEARING (ρ −0.048 binary) | graded scores + failure taxonomy already standing protocol | keep graded scoring in the G3 read — now literature-armed |
| EV-WM's S_EV-WM with uncertainty term U | wm_verify margin + conf gate; NO in-score uncertainty term | U-term is the one EV-WM piece we lack; BUT see landmine 2 — confidence terms do not catch prior-collapse |
| closed-loop policy-in-WM, full task horizon (30 s / ~300 frames) | plan-tape rollouts, H*=5 milestones, one-milestone decode | THE structural gap — and the H* tension below |
| correlation vs real leaderboards/checkpoints | 217 locked scenes × 42-row archive (aliases!) + 383 train scenes × 15 arms dense binary — census truth, per-scene | our substrate is finer-grained than any of theirs |
| none ablates zero-rollout scoring | s0 judge IS the zero-rollout judge | the missing ablation — G3's distinctive read |

## 4. Closed-loop policy-in-WM: the gap is small and enumerable

No code path feeds WM-predicted tokens back to a policy today. For a
DENSE arm the observation is constructible: predicted `(N,D)` tokens
(round to the executor's float16 — `TOKEN_DTYPE` discipline) ⊕
proprio from the kinematic self-model ⊕ constant goal vec. Build
list: (i) an `act(tokens=…)` seam on `PolicyExecCtx` (or sibling
ctx); (ii) 3 missing fields on `KinematicWorld.build_info()` —
`joint_velocities` (computed then discarded at kinematic.py:177-180),
`last_action` (caller-held), `target_ee` (existing property);
(iii) a per-chunk fold on the `_wm_push_settle_fold` template so the
kinematic world advances from WM reads. Sparse arms are OUT — the F2
live detector reads rolled tokens at 33-77 cm with collapsed conf
(the F3-a record); dense-only is a design pin, not a choice.

## 5. Three landmines for the G3 design of record (pre-register around all three)

1. **Rank-honest ≠ magnitude-honest — and we hold a measured
   rank-honesty ≈ 0 negative.** N4-era record: magnitude-honest
   window ≥ 12 control steps while the RANK-honest window was ≈ 0
   (fine, in-ball candidate discrimination). The published systems
   rank POLICIES — a far coarser discrimination — which is plausibly
   why 30-second generative rollouts correlate at all. G3 must state
   which regime its read is in, per band; expect rank-honesty to be
   band-dependent (KG2's at-cap chaos vs crisp bands).
2. **The conf gate does not catch prior-collapse.**
   `f3c_drift_diag.json` seed 3: the sim-anchored read collapses to a
   training-prior fixed point with 0.372 m error at conf 0.586 while
   the correct kin-anchored read carries conf 0.355 — the WRONG read
   is MORE confident. Any rollout+scorer judge arm inherits this
   failure mode; EV-WM-style U-terms built from confidence would
   inherit it too. The mitigation we own is the const-floor column
   discipline (report every scorer against a constant predictor) +
   per-band calibration, both mandatory in the G3 read.
3. **The 0.877 baseline must be re-derived before it is
   load-bearing.** No local artifact carries the deployed number
   (inputs exist: `judges/routes_J_*.json` scores × archived
   outcomes; token stores are GCS-only, sha-pinned); it shares a
   rounding with an unrelated in-fit number (report_knock_s3 overall
   0.8767); and the 0.877-vs-0.56 dissociation confounds THREE
   variables — s0 vs rollout state, (scene,arm)-unit vs frame-unit,
   arm-conditioned vs unconditioned. G3's factorial must separate
   them: {s0, rollout-state} × {arm-conditioned, not} × {value
   readout, WM-rollout+scorer} — the missing cells are cheap; the
   claim depends on them.

## 6. What G3's design inherits from this diff

- **Three judge arms** (the sweep's design note, now build-specified):
  (A) s0 arm-conditioned judge (exists; re-derive the deployed
  baseline per landmine 3); (B) rollout-state value readout (exists,
  the twice-measured chance read); (C) WM-rollout + external scorer —
  closed-loop policy-in-WM per §4, scored by the settle readout /
  predicates at chunk-fold granularity, GRADED not binary, with a
  const-floor column and per-band calibration. H\* discipline holds:
  fold every ≤5 milestones (the `_wm_push_settle_fold` shape), never
  a 300-frame free roll — our honesty doctrine is the differentiator,
  not a limitation to apologize for; the k=4 ball cliff says even 5
  is generous for some classes.
- **The ranking substrate is ready**: 217 locked scenes with known
  per-arm outcomes + 383 train scenes × 15 arms dense binary — with
  the ALIAS list applied first (ds1ctl_s5 ≡ kA etc.; 42 rows ≠ 42
  ckpts) and arms fetched from GCS (only JSONs are local; token
  stores GCS-only).
- **The generative arm is a BUILD, not a revival**: `PixelDecoder` is
  CLS-shaped; trainers are entrypoint-less since `4c9a8f2`; no ckpts
  exist. A patch-token→pixels decoder at w2 geometry is new work —
  price it in the G3 design; the latent arm's scorers all exist.
- **Report frame**: the 2606.15032 decision-centric ladder (sweep
  note), with our census truth instantiating its upper rungs and the
  zero-rollout ablation as the headline contribution.
