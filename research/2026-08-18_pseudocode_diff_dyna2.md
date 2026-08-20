# Pseudo-code diff — DYNA-2 (Dyna Robotics' World-Action Model) vs our stack

**Date:** 2026-08-18 (user-requested read, post-G3-close).
**Source:** https://www.dyna.co/dyna-2 (fetched 2026-08-18). SINGLE-PAGE
WEB SOURCE — no technical report or arXiv link is exposed on the page or
the site root (`/research` exists but surfaces no papers as fetched).
Every number below is a PAGE CLAIM pending a technical report; the
confirmation-pass discipline (2026-08-13 file, §2.5) applies: nothing
here is load-bearing for a design bar until re-derived or a report
lands. Cited concepts on the page: flow matching, DiT, EgoScale, RT-2,
OpenVLA, π0.
**Method:** the standing pseudo-code comparison (write THEIR loop, write
OURS at the same altitude, diff, land the consequences in the live
design). Companion to the five G3 reads and the 2026-08-12 WM-judge
diff.

---

## 1. What DYNA-2 is (as described)

A **World-Action Model (WAM)**: ONE generative model that can "denoise
future video and future actions jointly or separately." Successor to
DYNA-1 (a VLA; DYNA-2 claims 1.55× its success rate head-to-head).

- **Architecture:** video-diffusion backbone (mixture-of-transformers,
  DiT layers), flow matching ("predict the velocity that denoises the
  corrupted sample"). Separate token streams: video tokens
  CAUSAL-masked; action tokens BIDIRECTIONAL self-attention;
  proprioception fed directly to a SHALLOW action transformer that
  joins the video stream at EARLY layers.
- **The load-bearing design decision:** the co-training objective is
  joint video+action denoising with separate marginal velocity fields —
  "the video loss shapes shared representation but **action prediction
  remains reactive (doesn't attend to predicted future video at
  inference)**." The world model is a TRAINING-TIME representation
  shaper; the RUNTIME policy is a reactive action head that never
  consumes a generated rollout.
- **Data:** >1M hours of egocentric HUMAN video ("~170 years of
  continuous waking experience"; cooking/tidying/folding/assembling),
  action labels DERIVED from 3D hand-pose tracks (wrist pose →
  end-effector trajectory; continuous grasp signal). NO robot data in
  pre-training. Robot data enters only in post-training
  ("a few hours"; one task: 10 minutes of teleop moved 10%→50%).
- **Scaling method:** nested ladders — exact subsets of 1k/10k/100k/1M
  hours at identical source proportions. Metrics on action chunks:
  MSE, L1, Acc@0.5, Acc@0.1.
- **Headline claims (page):** held-out human-data scaling
  MSE ∝ D^−0.0184 (R² 0.919), Acc@0.5 ∝ D^0.0203; ZERO-SHOT robot
  transfer scaling MSE ∝ D^−0.0713, Acc@0.5 ∝ D^0.139; on-robot mean
  normalized score 20→28→45→53% across the ladder (14 tasks, 3
  embodiments incl. a 20-DOF hand); "Accuracy@0.1 rises 51% across the
  ladder against 12% for MSE"; zero-shot at customer sites DYNA-1 46%
  → DYNA-2 87%; language-following 35% (action-only) → 96% (video
  co-trained); lockbox key-turning 0% at 100k hrs → 90% at 1M
  (capability emergence at the top rung).
- **Ablations (page):** "joint denoising beats action-only UNANIMOUSLY
  at every scale"; scaling VIDEO-ONLY data (no action labels) improves
  robot zero-shot while slightly degrading human-domain performance.
- **One-step video generation:** a distilled generator (10,203 ms →
  110 ms, ~90×; FVD 121 vs teacher's 80) — a product/preview surface,
  reported at L0 metrics.

## 2. Their loop, as pseudo-code

```
# ---- pre-training (no robot data) ------------------------------------
for batch in human_egocentric_video_1M_hours:            # nested ladders
    v_tokens  = tokenize(video_clip)                     # causal mask
    a_tokens  = tokenize(hand_pose_actions)              # bidirectional
    vt, at    = corrupt(v_tokens, t), corrupt(a_tokens, t)   # flow matching
    h         = trunk(vt, at, proprio)                   # shared DiT trunk;
                                                         # shallow action
                                                         # transformer joins
                                                         # the video stream
                                                         # at EARLY layers
    loss      = w_v * velocity_mse(head_video(h),  v_target)  \
              + w_a * velocity_mse(head_action(h), a_target)
    # JOINT denoising — the video loss shapes h; ablation: beats
    # action-only at every data scale.

# ---- post-training (embodiment adaptation) ---------------------------
finetune(trunk+heads, few_hours_of_robot_teleop)         # minutes matter

# ---- inference (deployment) ------------------------------------------
loop at control cadence:
    a_chunk = denoise_actions(trunk, obs, proprio, lang) # REACTIVE:
                                                         # no video is
                                                         # generated, no
                                                         # rollout consumed
    execute(a_chunk)

# ---- optional, OFF the control path ----------------------------------
video = one_step_distilled_generator(obs, lang)          # preview surface,
                                                         # FVD-scored (L0)
```

## 3. Our stack at the same altitude

```
# ---- substrate training ----------------------------------------------
encoder   = jepa_union_cotrain(7_family_shards)          # latent, frozen
predictors = per_regime_relational(frozen_encoder)       # rehearsal path

# ---- policy training --------------------------------------------------
policy = BC(dense_tokens ⊕ kinematic_proprio ⊕ goal,
            demos_from_scripted/planner_teachers,
            aux_position_loss λ=10)                      # the aux-head
                                                         # repair: an
                                                         # AUXILIARY
                                                         # PERCEPTION loss
                                                         # shaping the trunk
# teacher-time only: wm-rehearsal keep-filter gates the demo corpus (U3)

# ---- inference (the adopted parity runtime form) ----------------------
arm    = s0_judge(frozen_scene_tokens, goal)             # ONE selection pass
loop:  a_chunk = policy(obs_tokens, proprio, goal)       # chunked REACTIVE
       execute(a_chunk)                                  # no rollout, no
                                                         # refusal in loop
# imagination/preview: D1 decoder over rehearsal folds — UI surface only
```

## 4. The diff — five convergences and one genuinely new lever

**4.1 CONVERGENCE (the headline): the runtime-reactive /
training-time-generative split is now a frontier ARCHITECTURE, and G3
measured its justification independently at toy scale.** DYNA-2's
action head never attends to generated video at inference; generative
dynamics exist to shape the representation during training. G3-b's
verdict was the same split arrived at from the measurement side: the
generative substrate contributes NOTHING in any runtime decision role
(judge/rank/certify — RESULTS "G3-b"), while the WM's live value is
teacher-time (U3 keep-filter) and s0 selection. The frontier and the
toy program agree: **rollouts do not belong on the control path;
prediction belongs in the objective.** Their deployed form (one
language-conditioned reactive chunked head) is our §1
parity-runtime-form almost verbatim.

**4.2 THE NEW LEVER (U4): predictive co-training as a policy-trunk
objective — the one WM role our program has never tested.** Our U1/U2
(judge), U3 (teacher) taxonomy has no slot for DYNA-2's actual use of
the world model: an AUXILIARY FUTURE-PREDICTION LOSS on the shared
trunk, dropped at inference. We hold strong adjacent evidence that
this mechanism class works: the aux-head repair (direct position
supervision, λ=10) fixed what the BC objective alone could not, and
transferred to the policy's own rollouts (e2a). DYNA-2's unanimous
joint-beats-action-only ablation is the same mechanism extended from
STATIC perception to DYNAMICS. **Recorded for the G4 design as the
U4 co-training arm:** add a future-latent-prediction head (predict
the frozen encoder's t+k tokens — latent, not pixel; our own G3-b
result says the pixel objective's rolls collapse, and DYNA-2 itself
never consumes the video at runtime, so the toy-honest form is
latent-target prediction à la JEPA) to the option-(D) student trunk,
weight it like the aux head, drop it at inference. One knob, cheap,
directly motivated by both our record and theirs. It composes with
option (D) rather than competing (the corpus changes vs the objective
changes are separate arms; per one-knob discipline they do NOT run in
the same round unless designed as a factorial with pre-registered
cells).

**4.3 CONVERGENCE: human-passive-data-first, robot-data-light.**
Their pre-training is passive experience with DERIVED action labels;
embodied data enters in minutes-to-hours at post-training. The toy
analogue of "video-only scaling improves zero-shot transfer" is our
encoder-side family additions (w2_free etc.) — passive coverage
feeding the perception/instrument stack — which our record also
scores positive, vs demo-volume scaling which our record prices
NEGATIVE for BC. Same sign structure on both sides of the analogy.
The refusal-distribution exploration lever (recorded 2026-08-15)
gains a frontier rhyme: coverage data is cheap and helps the
substrate; corrective/embodied data is expensive and belongs at the
end, in small quantities, on-policy.

**4.4 CONVERGENCE: tail metrics move first.** "Acc@0.1 rises 51%
against 12% for MSE" — the tight-threshold metric carries the scaling
signal while the mean barely moves. That is our standing "instrument
the tail, never the median alone" lesson (resolution-cliff era) in
their scaling frame. For G4 reads: option-(D) iteration metrics
should include an Acc@tight-threshold-style action metric, not only
MSE-flavored losses.

**4.5 CONVERGENCE: language rides co-training, not a bolted parser.**
Language-following 35%→96% from the VIDEO objective (not from a
bigger LM). Consistent with toy-vlm-w2's premise (a learned language
head over the shared representation) and a caution for its evaluation:
language capability may be as much a property of the SHARED trunk's
objective as of the language head — the toy-vlm-w2 read should
report both the head's accuracy AND whether the frozen grid already
linearly carries the answer (the count-beyond-channels probe already
planned).

**4.6 DIVERGENCE, priced by our record: the L0 preview surface.**
Their one-step distilled generator is scored by FVD — the altitude
our design retired (the Vista/Epona reversal, measured again by us as
one-step-perfect/roll-collapsed). The page's own architecture agrees
in practice: the generator is a product surface off the control path,
exactly our "crisp imagination as communication artifact" framing and
the recorded sampling-decode-head lever for the imagine view.

## 5. Landmines / UNCONFIRMED

- **Single marketing-page source.** No paper, no protocol appendix.
  The customer-site 87%, the 14-task normalized score, and the
  ladder exponents have no stated eval protocol; treat as directional
  until a technical report exists (re-check `/research` periodically).
- The scaling exponents are SHALLOW (MSE D^−0.018 on human data);
  the story is carried by tail metrics and by emergence anecdotes
  (lockbox 0%→90% on the last rung) — both are the kinds of reads our
  verdict discipline would flag for per-scene/banded backing.
- "Jointly or separately" denoising implies the video head CAN roll at
  inference — nothing on the page reports closed-loop rollout quality
  or any judge-style use of it. The absence matches our zero-rollout
  finding but is absence, not evidence.
- Hand-pose-derived action labels are a HUMAN embodiment interface;
  the zero-shot transfer claim spans an embodiment gap our toy world
  does not model. The U4 lever imports the OBJECTIVE mechanism, not
  the transfer claim.

## 6. Consequences landed

1. **G4 design menu gains the U4 co-training arm** (§4.2): a
   latent future-prediction auxiliary loss on the option-(D) student
   trunk, dropped at inference; pre-registered as its own knob,
   separate from the corpus knob. The G4 design of record should pin
   whether round 1 runs it as a factorial cell or defers it.
2. **Option-(D) iteration metrics add a tight-threshold action
   accuracy** alongside loss (§4.4).
3. **toy-vlm-w2 evaluation reports head-vs-representation
   attribution** (§4.5).
4. **The recipe synthesis (G4's living document) cites DYNA-2 as the
   frontier confirmation of the G3 split**: prediction in the
   objective, reaction on the control path, generation as UX (§4.1,
   §4.6).
