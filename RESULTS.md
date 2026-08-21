# RESULTS — headline numbers per rung
(created at R0 close, 2026-08-20, per SPEC §6)

## R1 — the literature rung — **CLOSED, RUNG PASS** (2026-08-20)

Design: research/2026-08-20_r1_design.md (+ amendment #1). Fidelity
contract: research/2026-08-20_pseudocode_diff_r1_methods.md. Read:
research/artifacts/r1_read.json. Corpus: 200 scripted demos (200/200
success), noise 0.0. Bar: ≥29/36 on suite_r1_heldout_v1 on EACH of 3
seeds. 60k steps, batch 64, final-checkpoint-only evaluation.

| arm | heldout per seed | bar | vs l1 (paired exact McNemar, 108 trials) |
|---|---|---|---|
| **l1_mini** (deterministic chunked L1) | **34, 29, 31** | **PASS** | — |
| dp_mini (DDPM-100) | 28, 31, 29 | miss (s0 by one scene) | p=0.31 — indistinguishable (9 vs 15 discordants) |
| act_mini (CVAE+transformer) | 12, 14, 17 | miss | p≈0 — worse (3 vs 54 discordants) |

**Headline finding (the B1 regime read):** with the goal rendered into
pixels and a deterministic, observability-clean scripted teacher (zero
demonstrator action-ambiguity by construction — the R0 A7 design), the
parent's own unimodal head class under chunking + receding-horizon
matches the diffusion head. Expressive heads compensate for
DEMONSTRATOR ambiguity, not task difficulty; this corpus poses none.
THESIS B1 is annotated (scoped to human/stochastic-demo settings), not
rewritten. R2 re-poses the head question where multimodality is real
(stage order/switching).

- **dp_mini** is at-bar in all but the letter: min seed 28/36, one
  scene short; its misses include a 3.8 u near-miss and stall/park
  signatures. dp≈l1 statistically.
- **act_mini** is a **scoped negative**: "our act-mini variant at the
  named deltas" (chunk 16 vs 100 — D2; lr 1e-4/batch 64/d128 vs
  1e-5/8/512 — D4), NOT "ACT fails." Pre-registered D3 fallback
  (full-chunk open-loop deploy, ACT's own protocol) did not rescue:
  11/20/16 vs 12/14/17 → execution exonerated, the trained policy
  underperforms. Failure signature: systematic undershoot (pushes die
  a few u short; d=3.4/3.6 just-outside-tol cases), worst on band C.
  Same trunk as dp, so head/objective-specific.
- **Eyes-pass** (all 324 heldout episodes sheeted; every failure of
  bar-relevant runs + full l1_s0 read): l1 failures are color-binding
  errors (wrong object into wrong marker), marker-poking, wrong-side
  stalls, unrecovered overshoot — no freezing epidemic; successes
  reproduce the teacher's full approach-descend-push-retreat shape.
- Design §8 demo-scale read (N=50/100): ELIGIBLE (bar passed, spend
  21% of cap) but deferred into R2's design, which needs its own
  corpus sizing anyway. Head-regime read: done (the McNemar above).

**Cost:** $5.30 (1×A100 us-east-1, 2 h 40 m incl. act fallback), vs
cap $25. Wall-clock launch→teardown ≈ 2 h 45 m. GPU class A100 pinned
for all reads. Artifacts: runs/r1 (local), truth tables in each run's
heldout/index.json, sheets in runs/r1_sheets.

**Web viewer** (instrument, research/2026-08-20_web_viewer_design.md):
**https://toy-wm.vercel.app** — l1_s2 (median seed) exported to ONNX
(torch↔ort parity 1.7e-06), scenes/rendering byte-exact TS ports,
approximate tolerance-gated browser physics. Redeployed at each rung
close with that rung's model.

## R0 — substrate + instruments — **CLOSED, GATE PASS** (2026-08-20)

Design of record: research/2026-08-20_r0_design.md (amendments #1–#3).
Gate record: research/artifacts/r0_gate.json. Sweep:
research/artifacts/r0_sweep.json.

Gate was run twice, PASS both times: once at the original close, and in
full again the same day after amendment #3 (cross-language PCG32 seed
contract, toy-cot twin — `toy_wm/world/rng.py`) regenerated every scene
and suite. The committed gate record and the table below are the re-run.

| Check | Result |
|---|---|
| G1 collect determinism (30 eps, 2 processes) | 30/30 identical content hashes |
| G2 replay determinism (10 eps) | 10/10 byte-identical obs |
| G3 suite regeneration vs committed hashes | match (dev_v1, r1_heldout_v1) |
| G4 teacher truth, suite_dev_v1 (bar ≥23/24) | **24/24**, all bands 1.00 |
| G4 teacher truth, suite_r1_heldout_v1 (bar ≥35/36) | **36/36**, all bands 1.00 |
| G5 anti-idle lint (30 demos) | worst idle run = 0 steps |
| G6 20+20 videos + eyes-pass | PASS (checklist in gate record) |
| G7 tests | 19 passed, 6.2 s (<60 s budget) |

Pinned world: constants hash in gate record; substeps=12 (10 Hz control,
episodes ≤15 s), max_step=2.5, friction_object=0.4,
ball_angular_damping=0.95 (sweep: 54 cells, 16 passed P1–P4, chosen cell
P5=60/60). Teacher push_v1 median T=90 on smoke.

**Cost:** $0 (local CPU, 8-vCPU EPYC). Wall-clock: sweep 14 s, full gate
1 m 46 s, tests 6 s. Collection throughput ≈ 1.1 s/episode with obs
rendering, ≈ 0.01 s/episode truth-only.

**Pre-registered R1 bar** (design §11): ≥80% (≥29/36) on
suite_r1_heldout_v1 on EACH of 3 training seeds; pixels(≤2 frames)+proprio;
no planner. R1 failure routes to instrument audit → reimplementation diff
→ substrate amendment, never to a method finding.
