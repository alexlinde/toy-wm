# R4 design input — tile goals, relational targets, channel-borne task spec

**Date:** 2026-08-21 (in-session discussion, mid-R3-wave-1; user-initiated)
**Status:** INPUT to the future R4 design of record. Not a design; no
build implied. Read this before drafting R4 (LEARNINGS B11).

## The diagnosis (user's, confirmed)

Goal-in-pixels (the marker) was a founding choice that made the task
Markovian from one frame — it bought clean R1/R2 answers and high
floors, but it *guarantees* every conditioning channel is redundant:
I(token; action | pixels) ≈ 0 by construction. The R3 token read (Q3)
and part of the iHL story were therefore low-information ex ante. The
ladder's honest meta-finding: **with the goal in pixels, nothing beyond
a competent visuomotor head matters** — each frontier mechanism earns
its keep only against a specific ambiguity, which a clean closed world
must deliberately inject. R3 stays valuable for B5 (breadth) and the
binding/confusion diagnostic; the conditioning reads locate where the
mechanisms do NOT pay.

## The proposal (user's, refined in discussion)

Replace the marker with **constructed ambiguity**, keeping perception
easy: all candidate goals visible, the commanded one specified ONLY by
the channel (token or tape). The channel then carries exactly log2(K)
bits pixels cannot supply.

- **Colored floor tiles** (2–3, static, colors distinct from objects):
  "push OBJ to the red tile" vs "push OBJ to tile 3" are *different
  experiments* — color binding (attribute→location) vs ordinal/spatial
  binding (counting; harder, compositional, known frontier failure
  class). Keep both as separate arms/levels.
- **Relational pick-place**: goal = (object, destination) pair —
  ball→pedestal, cube→pedestal, ball→cube. Unlocks:
  - **Argument-level binding errors** (right skill, wrong argument) —
    the GEN-1.5 signature failure class; our current confusion
    diagnostic only tests family-level binding.
  - **Compositional generalization**: train on a subset of
    (object, destination) pairs, hold out a combination; compare a
    compositional two-slot token (object token + destination token)
    vs a flat enumerated task id. Census + McNemar as usual.
  - "Ball on cube" makes the destination *dynamic* (nudgeable
    mid-approach) — a real difficulty step stressing receding-horizon
    replanning.

## Design commitments agreed

1. **Don't retrofit F1–F3.** Marker-world results stand; tiles are
   R4's setting. Fits R4's premise: the prompt-tape only has a job if
   the scene underdetermines the task (tape arm = "here's a demo
   pushing to the red tile; infer the goal").
2. **Marker as control arm**: same tile scenes + marker drawn over the
   commanded goal = goal-in-pixels ceiling on identical geometry. The
   gap to token/tape arms is the measured price of channel-borne
   goals. Preserves R1–R3 methodological continuity.
3. **Pedestal in every scene** (from the earlier shortcut discussion):
   pedestal-presence currently predicts family perfectly — a designed
   spurious correlation. R4 default: pedestal (and tiles) present
   regardless of commanded task, killing the shortcut and buying
   robustness-to-irrelevant-statics.
4. Suites: census unit becomes **scene × instruction** (36 scenes × K
   instructions per family), enumerated, never sampled.

## Open questions for the R4 draft

- Token vocab shape: flat enumeration vs compositional (object, goal)
  pair — this is itself an arm, not a nuisance choice.
- Tape encoding: full demo episode vs keyframes; how the trunk ingests
  it (cross-attention vs concat) — keep minimal per SPEC.
- Whether "tile 3" (ordinal) is R4 or deferred to R5 difficulty tiers.
- Rendering: tiles must be pixel-distinct from markers/objects at
  64×64; pick colors before suite generation, pin in constants v2.x
  with amendment.
