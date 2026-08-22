# The scene-report convergence — toy-cot, ssm_aux, and the frontier's
# reasoning axis

**Date:** 2026-08-22 (in-session discussion during the R4.5 wave;
user-initiated). Status: thesis input + R5-memo material.

## The law, found twice independently

- **toy-cot** (~/dev/toy-cot, sibling project): a 5M-param from-scratch
  VLM reached 98.4% exact-match by ENUMERATE-THEN-REASON — the
  rationale writes a structured scene report first, making the answer
  trivial arithmetic; auxiliary count heads (~86K params) assisted;
  its hard case (dense-rank ordinals, ~60%) cracked to 99% when the
  trace made intermediate scene state explicit.
- **toy-wm R4.5** (today): the ssm_aux trunk — a NON-linguistic,
  train-time-only scene report (reconstruct per-slot identity/x/goal
  from cond; 0.01M params; discarded at deploy) — jumped the
  variable-binding task +73 scenes at seed 0 (189/216 vs the control's
  116/216, which replicated R4's record exactly).

Same law, two carriers: **end-task gradients do not install scene
understanding; supervise the scene report** — in tokens at runtime
(toy-cot) or in a reconstruction loss at train time (toy-wm). This is
B10's mechanism named more generally.

## The frontier's positions on the explicitness axis

1. Runtime language reasoning: ECoT (2024) — VLAs emit plan/subtask/
   object BOXES/gripper positions before actions (supervised scene
   enumeration; large OpenVLA gains); Gemini Robotics-ER (points,
   boxes, trajectories as intermediates); π0.5 HL subtask stream;
   Helix S2/S1 split.
2. Amortized into pretraining: π0 (PaliGemma), OpenVLA (Prismatic/
   Llama), GR00T (Eagle) — the backbone's vision-language pretraining
   IS the scene-report supervision (thesis revision §1: backbones as
   binding suppliers).
3. Implicit at scale — Generalist's contrarian bet: **GEN-0/1.5 has no
   language-model backing per all public material** (from-scratch on
   270k+ h sensorimotor data; "Harmonic Reasoning" = asynchronous
   think-while-acting, not language CoT; one-shot prompts are
   sensorimotor tapes; emergence credited to physical-data
   statistics). Caveat: lab-report disclosure, no architecture paper.
   Reconciliation via B4/B10: their sensorimotor PREDICTION
   pretraining is itself a representation-shaping objective —
   prediction may buy binding where π0 buys it with language.
   Language is one carrier of supervised intermediate structure;
   prediction another; a reconstruction head the minimal third.

## Open bridge experiment (R5-memo candidate)

Our G2/π0.5 reads priced RUNTIME stage tokens ≈ nil — but those were
2-token streams. toy-cot + ECoT argue a full runtime SCENE REPORT is a
different mechanism (it re-parameterizes the computation, not just the
conditioning). A "report-then-act" arm — the policy first emits (or
consumes its own) enumerated scene state, then acts — is the bridge
between the two toy projects and the natural next question after
R4.5's train-time result. Record, do not schedule.
