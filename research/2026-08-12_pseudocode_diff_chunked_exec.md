# Pseudo-code diff #1 — our chunked executor vs ACT temporal ensembling & PI Real-Time Chunking

**Date:** 2026-08-12 (comparison #1 of the user-directed sequential
program: chunked exec → RECAP audit → WM-judge scorers).
**Method:** the standing paper-pseudo-code diff protocol
(`research/2026-08-12_pseudocode_diff_g1f.md` §method; memory
`pseudocode-paper-comparison-method`).
**Sources:** ACT `imitate_episodes.py` fetched verbatim
(github.com/tonyzhaozh/act); RTC arXiv 2506.07339 + the authors'
reference implementation `Physical-Intelligence/real-time-chunking-
kinetix` (`src/model.py`, `src/eval_flow.py`, fetched verbatim —
NOTE: openpi proper ships only the NAIVE `action_chunk_broker.py`;
RTC lives in the sibling repo + a LeRobot production port); our side
ground-truthed from `src/jepawm/ui/policy_exec.py`,
`src/jepawm/ui/run_command.py`, `scripts/train_policy_distill.py`
(file:line refs inline).

**Headline:** the comparison REFUTES the motivating hypothesis — at
our deployed protocol there are NO chunk seams, so seam discontinuity
cannot explain the G1-8 prefix failures — and surfaces two LATENT
defects that only bite if `exec_m > 1` is ever run, one available
no-retrain lever (recorded, unscheduled, with a counter-datum), and
one instrument gap (executed-action jerk has never been measured).

---

## 1. Our pseudo-code (ground truth)

### Training (scripts/train_policy_distill.py)

```
# targets: DENSE next-k-from-every-frame, maximally overlapping (589-621)
cont[t, j]  = actions[t + j]          # j = 0..7; row 0 = "execute NOW"
valid[t, j] = (t + j < L)             # tail: pad, valid=False
# loss: UNIFORM over chunk rows (1885-88) — only per-STEP stage/idle
#       weights, never per-chunk-position discounting
# recurrence: teacher-forced per frame; one segment = one attempt span,
#             fresh zero hidden per segment
# done: ONE logit per step, never chunked
```

### Deploy (policy_exec.py 184-195, 446-461; run_command.py 816-859)

```
h = None                              # fresh GRU state per ATTEMPT
loop until done/cap:
    raw   = render()                                  # fresh obs EVERY step
    chunk8, done_p, h = policy.step(obs(raw), h)      # all 8 rows computed
    execute chunk8[0]                                 # rows 1..7 DISCARDED
    # (exec_m=1 everywhere: adopted pin, protocol parity, 69 uses;
    #  exec_m semantics: predict-all-8, materialize first m only)
    if done_p > 0.5 after the m rows: attempt_over    # post-chunk check
# smoothing: NONE — raw newest row 0, clamp [-1,1], grip argmax ternary
# plant-side only: velocity-command integration + P-lag (sim/arm.py)
```

### History (the two endpoints, nothing between)

- Full-chunk (m=8/0): **collapsed twice** — stack 0/12 (F4-c round 8,
  deliberate) and PG2 7→0 (invocation-drift accident). Diagnosis of
  record: "8 blind steps at cm-scale contact PLUS recurrence-cadence
  mismatch" (GRU teacher-forced per frame, fed every k-th at deploy).
- m=1: the fix (same ckpt, no retrain: stack 0/12 → 10/12). m∈2..7
  never run.

## 2. ACT (arXiv 2304.13705) — pseudo-code and diff

```
# temporal_agg=True: query EVERY step (query_frequency forced to 1)
all_time_actions[t_pred, t_pred : t_pred+k] = policy(qpos, img)   # k=100
cands = all_time_actions[:, t]        # every past chunk's prediction FOR NOW
w_i   = exp(-0.01 * i) / Z            # i=0 = OLDEST surviving prediction
action = Σ w_i * cands_i              # executed action = weighted BLEND
# feedforward policy — NO recurrent state between queries (confirmed in code)
```

Verified counter-intuitive detail: the exponential weights favor the
**oldest** prediction still in the window (cross-checked against
LeRobot's independent port: "positive coefficient values favor older
predictions") — TE deliberately resists the freshest chunk, which is
where its smoothing comes from. Paper gains are modest: +3.3% for ACT
(+4% BC-ConvMLP, NEGATIVE for VINN); chunking itself is the big term
(k=1 1% → k=100 44%).

### Diff vs us

| ACT w/ TE | ours at m=1 |
|---|---|
| query every step | query every step — SAME cadence |
| execute a blend over ≤k overlapping predictions | execute newest row 0 only; rows 1..7 discarded |
| feedforward — blend cannot perturb model state | recurrent GRU + `last_action` proprio: ALL arms lean ~4× on last_action (p5 report-only finding) — an executed BLEND equals no policy output, mild off-manifold pressure EVERY step |
| all dims continuous joints | our grip head is ternary argmax — only the 3 cont dims could blend; grip must stay hard |

**The available no-retrain lever:** rows 1..7 are already computed
every step; an ACT-style ensembling wrapper is pure exec-side (bank
the last 8 chunks, blend the 8 predictions-for-now). **Counter-data
before funding it:** (i) RTC's paper measured TE "performed poorly
across the board, even with d=0" in Kinetix; (ii) our failure
phenotype (below) is not smoothness-shaped; (iii) the last_action
off-manifold risk is ours alone (ACT has no recurrence). RECORDED,
UNSCHEDULED — trigger: fund only if a deploy jerk instrument (§4)
ever shows executed-action discontinuity correlating with failure
onsets.

## 3. RTC (arXiv 2506.07339) — pseudo-code and diff

```
# problem: execute chunk i while GENERATING chunk i+1 (inference
# latency d); naive switch at the seam is out-of-distribution jerk
# method: guided inpainting DURING flow denoising —
#   freeze first d actions (already committed), soft-pull the next
#   H−s−d toward the previous chunk (exp-decay mask, get_prefix_weights),
#   leave the far tail free; guidance = vjp of the denoiser on the
#   masked error, weight min(c·inv_r², β), β=5 (kinetix) / 10 (LeRobot)
# splice: exec [old[:d], new[d:s]]; two-thread async double-buffer
```

### Diff vs us

- RTC's problem **does not exist in our deployment**: sim eval has no
  inference latency (the world waits for `act()`), and at m=1 there is
  no chunk boundary to splice. d=0, s=1, seam-free by construction.
- RTC's mechanism is **structurally diffusion/flow-only** (paper's own
  limitation; the guidance needs a noisy latent, a differentiable
  denoiser, and a noise schedule). Our MSE chunk head has no object to
  attach it to. What transfers is only the async double-buffer +
  overlap-blend PATTERN — i.e. ACT-shaped ensembling, already covered
  in §2.
- Revisit trigger: only if the executor ever runs with real inference
  latency (e.g. a large policy on real hardware, or the UI executor on
  a slow device with the world free-running). Not a toy-scale concern.

## 4. Findings

**(a) Refuted hypothesis (the comparison's main result).** The G1-8
prefix failures (partial-stack → collapse → hover on perturb_v1 SA
prefixes) CANNOT be chunk-seam artifacts: at m=1 the executed stream
has no seams, is maximally reactive, and carries no smoothing to go
wrong. The prefix deficit stays what G1-8 called it —
census-scoped capability (distribution/corpus-side), not an
execution-mechanics defect. The chunk-exec design is CLEARED by this
audit: our m=1 receding horizon IS the ACT deploy pattern minus the
blend, adopted for the measured reason (full-chunk collapse ×2) with
the recurrence-cadence rationale ACT (feedforward) doesn't need.

**(b) Latent defects — armed only if m>1 ever runs (both recorded
here so a future round's preflight can cite them):**
1. `run_command.py:858` checks `p_done` AFTER the chunk loop: at m>1,
   up to m−1 actions execute after done fires (at m=1: no-op).
2. `RolloutCapture` banks `chunk[0]` per DECISION
   (`policy_exec.py:453-460`): at m>1 the bank silently omits executed
   rows 1..m−1 — any downstream corpus/probe would read a
   subsampled action stream as if complete.

**(c) Instrument gap.** Executed-action jerk at deploy has never been
measured: p5's validated `|Δa|` estimators are offline/teacher-forced
and read row j=0 only; the E4 live monitor sees every executed action
(`MonitoredWorld._on_step`) but only computes a LOW-variance
(freezing) channel. Composing p5's changepoint-density formula with
the MonitoredWorld tap is a ~small diagnostic if ever needed —
prerequisite for the §2 lever's trigger.

**(d) Terminology guard.** "Seam" in this codebase = the 60-dim
observation vector at the perception/policy boundary
(`policy_exec.py:59`), NOT a chunk seam. Any future doc using
"chunk seam" must say "chunk boundary" or qualify explicitly.

**Net:** no funded lever; one cleared design; two recorded latent
defects; one recorded unscheduled lever with an explicit trigger; one
composable instrument. Comparison #2 (RECAP vs our advantage
conditioning) follows.
