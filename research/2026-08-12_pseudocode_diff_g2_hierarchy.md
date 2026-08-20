# Pseudo-code diff — language-subtask hierarchies vs our machinery (G2 design input, 2026-08-12)

Standing method (memory + `research/2026-08-12_pseudocode_diff_g1f.md`
lineage, four-for-four on overturning snippet summaries): FULL-TEXT
read → faithful pseudo-code → diff vs our-code pseudo-code → impact
lines. Three anchors read for the G2 design
(`research/2026-08-12_g2_design.md`). Full-text status: 2606.10267
complete incl. appendices A–K + all prompts; π0.5 (2504.16054) + π0.7
(pi.website/download/pi07.pdf) complete incl. π0.7 Algorithm 1 +
appendices; Gemini ER 2 has NO capabilities tech report — coverage =
blog + model card + official sample-agent CODE + the 18-pp safety
report + the GR 1.5 tech report (2510.03342) as the predecessor
mechanism source. Figure-derived numbers below are chart reads,
marked. The snippet-vs-full-text scoreboard extends: the sweep
(2026-08-11 §7) recorded "no measured predicted-subtask vs direct-goal
ablation exists" — BOTH 2606.10267 (Table 1) and π0.5 (Fig. 13)
contain one; what remains unpublished is narrower and better (below).

---

## 1. Our machinery, as pseudo-code (the diff baseline)

Incumbent deployed form (every G1 number was measured under this):

```
# s0, once per episode:
goal_pred = parse_goal(command | suite spec)        # N5 slot grammar / predicate goal
plan      = discover_plan(goal_pred, s0)            # bounded search, WM-certified leaves
                                                    # steps: kind ∈ {push, place} + object + target
# execution, per decision (exec_m=1, chunked reactive):
for step in plan:                                   # advance = executor step-completion
    while not step_done:
        goal_vec = encode(step)                     # kind onehot + subject onehot(8) + target x/z
        tokens_t = frozen_encoder(frame_t)          # 16×16×192, computed live per decision
        a_chunk  = policy(proprio, goal_vec, tokens_t)   # dense v4/v5/v6 trunk
        env.step(a_chunk[0])
```

Read as a hierarchy: hand-crafted HL (search planner, one s0 pass) →
grounded-NUMERIC subtask channel (goal_vec, per-step) → chunked
reactive LL. Conditioning machinery in reserve: the v6 task-token
embedding (zero-init graft, mutual-exclusion gates, per-frame ids —
`tests/test_g1_f_task_token.py`), measured stabilize-but-cap at
family granularity (G1-(f)).

---

## 2. arXiv 2606.10267 — "What Matters in Orchestrating Robot Policies" (full text)

Their loop (Alg. 1 + App. E/F/G/I prompts):

```
while not done:
    o'   = φ(o_t)                        # obs → text (VLM description; grounded variants: bboxes / contact)
    O    = mem(past step records)        # window 3; optional VLM summarization (cross-episode = best lever)
    l    = π_VLM(l | O, I)               # ZERO-SHOT prompted Gemini; "one command, doable in 10 s"
    while not β(o_t, t):                 # β ∈ {fixed 8 s, VLM success detector, VLM-predicted duration}
        a = π_VLA(a | o_t, l)            # l is PLAIN TEXT in the VLA's normal language slot
        o_t = env.step(a)
```

Headline: Table 1 (same frozen VLA, same prompt): naive hierarchy vs
flat = 69.6 vs 69.6 short-horizon, **+15.3 long-horizon, +15.6
reasoning**; best hierarchy 67.1/80.9. Dimension findings: VLM
THINKING matters, VLM size does not (Pro ≤ Lite-thinking); VLA size
matters; **in-domain fine-tuning of the VLA collapses the hierarchy**
(long-horizon 41.3 → 7.5 — steerability loss); success-detector
termination best on long-horizon, VLM-predicted DURATION worst;
ungrounded text descriptions HURT; in-episode memory length inert.

DIFF vs ours:
- Their high level is prompted, never trained; NO subtask supervision
  exists anywhere in the paper. Ours is trained on recorded plan/stage
  channels — the paper is silent on exactly the thing G2-ii isolates.
- Their naive-vs-flat confounds subtask conditioning with closed-loop
  replanning (fresh images every 8 s; no goal-re-issue arm). Our D/L
  arms run the identical loop at identical cadence — token content is
  the only knob. **Natively deconfounded.**
- Their steerability warning maps to: a low level must be TRAINED with
  its conditioning channel. Ours is, by construction.
- Adopted into the design: no predicted durations, no pre-committed
  horizons (their Table 4); vocabulary grounded in recorded channels,
  never generated (their Table 5); their success-detector result +
  App. B error-asymmetry (false POSITIVES kill; iid-corruption
  understates correlated-error damage) recorded for the escalation
  lane and G3.

## 3. π0.5 (2504.16054) + π0.7 (full texts)

π0.5 inference (no algorithm box in paper; reconstructed):

```
# ONE model, two sequential decodes; π(a | o, ℓ̂) — ℓ̂ REPLACES ℓ for the low level
[boxes,] ℓ̂ = AR_decode(πθ | o_4cam, ℓ)             # free text; bbox chain-of-thought prefix
a_{t:t+50}  = flow_expert(πθ | o_wrist+fwd, ℓ̂)      # 10 denoise steps, 50 Hz chunk
# no completion signal anywhere: ℓ̂ re-predicted fresh per HL call; cadence never quantified
```

π0.5 training: subtask labels = MANUAL human segmentation; HL+LL
joint, one loss stream; post-train adds VI ("language teleoperation"
of the trained LL — DAgger-flavored subtask demos matched to executor
competence, ~11% of HL data, ablates critical).

π0.5 Fig. 13 (chart reads; p vs full): full ~79 > **implicit-HL ~71
(p=0.144)** > human-oracle HL ~63 (p=0.016) ≈ no-HL ~62 (p=0.011) >
GPT-4 HL ~57 (p=0.002). The decisive published effect is
TRAINING-TIME subtask data; the runtime increment is a
non-significant trend at their n. Full model BEATS the human oracle.
Known failure: HL loop/distraction (drawer open-close), no runtime
detector. Hierarchy value is task-shaped (large on Items-in-Drawer /
Dishes-in-Sink; flat on Laundry Basket).

π0.7: ℓ̂ₜ sweep-note CONFIRMED verbatim (§V-A: "produced by a learned
high-level policy or a human (or be omitted) and may change over
time"). HL = separate finetuned π0.7 instance with ℓ̂-HISTORY input,
async thread, no fixed period; LL keeps BOTH ℓ and ℓ̂ in context;
omission trained-in via DROPOUT (ℓ̂ dropped 30% among subgoal-bearing
examples); Algorithm 1 = async latest-context consumption (chunks
every Ĥ∈{15,25} steps, RTC-smoothed; subgoal images event/4 s-timer).
NO flat-vs-hierarchical ablation in π0.7; learned-HL ≈ human-coaching
(Fig. 16). No subtask-level accuracy metric in either paper —
evaluation is whole-task progress only.

DIFF vs ours:
- Form adopted: the π0.7 shape (constant top-goal + OPTIONAL subtask
  token, dropout p=0.3 → NULL row) rather than π0.5's
  subtask-replaces-goal, because it makes omission in-distribution
  and yields the L-omit row from the same ckpts.
- The 2×2 π0.5's result demands (subtask-in-training ×
  hierarchy-at-runtime) is adopted as B2's structure; per-scene
  McNemar gives the runtime contrast the power π0.5's whole-task read
  lacked. This — trained hierarchy, matched recipe, paired per-scene,
  oracle + omit rows — is the piece that remains genuinely
  unpublished.
- LO ≠ ceiling (their full > human-oracle; VI teaches
  executor-matched subtasks). Our HL trains on teacher demos — the
  VI analogue (HL labels from POLICY-state planning) is the recorded
  escalation, priced by P2 and LO−L.
- Their HL failure mode (loops) → our oscillation tripwire
  (switch-rate vs oracle stream), an instrument neither paper has.
- Labels: their human annotation ↔ our deterministic recorded-channel
  labeler; their VI ↔ our planner-as-oracle-labeler on captured
  states (P2/LO). No human in our loop — the toy advantage.
- Cadence: unspecified/unswept in both papers; our every-decision pin
  is the clean limit and itself open ground.

## 4. Gemini Robotics ER 2 (no capabilities report; code + safety-report + GR 1.5 grade)

The loop (sample-agent code, literal; GR 1.5 report for the
tech-grade skeleton):

```
frames → context @ 1 Hz (polled 5 Hz)
every 2.0 s (heartbeat):                    # forced decision, ONE model
    decision = ER2(context + heartbeat prompt)
    ack()                                   # step progressing — no-op (dominant action)
    run_instruction(next_subtask)           # boundary DECLARED: judge says step complete
    ask_human(q) | robot_stop() | reset()
# executor returns NON-AUTHORITATIVE: success claimed only from fresh post-action frames
# judge heads: 5-level progress (57.4%), binary success (87.7% img / 82.4% video),
#              moment finding (91.3%, 0.96 s MAD)
```

DIFF vs ours:
- Verification is CONTINUOUS; the subtask boundary is an OUTPUT of
  the judge, not a trigger for it. Our G2-ii round 0 uses implicit
  re-prediction (π0.5 form) — the verify-head escalation is recorded
  with ER 2's numbers as anchor.
- NO with/without-verification ablation exists at any generation
  (GR 1.5's orchestrator-swap table 44.5% → 22% failures confounds
  planning with verification). Stays G3's gap, alongside the
  zero-rollout WM-judge ablation from the 2026-08-12 audit.
- Non-authoritative executor returns = our wm_verify posture
  (claims verified from observation, never from the executor's
  report) — frontier convergence with the certification-era
  instrument, worth one line in the G4 writeup.

## 5. Method scoreboard

Snippet summaries overturned by full text, this pass: (a) "no
measured predicted-vs-direct ablation exists" — two exist
(2606.10267 Table 1; π0.5 Fig. 13); the unpublished piece is the
trained-hierarchy, matched-recipe, per-scene-paired isolation with
omit/oracle rows, which is exactly what G2-ii now runs. (b) π0.7's
ℓ̂ₜ note survived verification verbatim — the first sweep claim to do
so unmodified. (c) ER 2's "subtask-boundary progress verification"
(sweep phrasing) is mechanically CONTINUOUS judging with
boundary-as-output — the sweep's phrasing implied the inverse
trigger direction. Cumulative: six-for-eight overturned or
materially sharpened.
