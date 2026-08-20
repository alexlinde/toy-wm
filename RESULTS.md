# RESULTS — headline numbers per rung
(created at R0 close, 2026-08-20, per SPEC §6)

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
