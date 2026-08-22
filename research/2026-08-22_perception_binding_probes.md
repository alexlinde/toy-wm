# Perception & binding probes — the bottleneck is the TRUNK, not the eye

**Date:** 2026-08-22 (R4 close-out, user-gated). Script:
scripts/perception_probes.py; artifact: research/artifacts/r4_probes.json.
Both probes exist because the "perception-limited" story had been
carried by eyes + elimination only (user challenge, in-session).

## Probe 1 — perception-precision readout: 64 px is NOT the limit

A trunk-scale conv+spatial-softmax readout regressing both F2 object
x-positions from SINGLE 64 px frames (5k train / 1.3k val frames,
episode-split):

| err (units) | mean | p50 | p90 | p99 |
|---|---|---|---|---|
| object x | **0.154** | 0.13 | 0.28 | 0.65 |

Sub-pixel — 20x finer than the 3.0 u success tolerance. **The F2
last-nudge/undershoot class is NOT resolution-limited.** A policy
could in principle know the object is 3.5 u short. CORRECTION to the
running story (R2 "aliased at 64px", repeated at R3/wave-3): the
residual undershoot mass must be behavioral/head-side — imitated
teacher disengagement and the small-action regression floor — not
perception. R2's aliasing framing survives only for the advance-STATE
decision, not for position readout. Wave-3's weak lever result now
reads as: boundary-state demos alone don't overcome the behavioral
prior, though they trend positive (+18/-11).

## Probe 2 — binding decodability: the trunk DISCARDS the binding

"Which object is commanded" from t=0 marker-arm frames (marker
rendered — 1.2k train / 300 val episodes):

| decoder | accuracy |
|---|---|
| raw-pixel CNN (control) | **1.000** |
| frozen marker_dp trunk cond (128-d) + linear | **0.603** (majority = 0.600) |

The information is trivially present in pixels; the TRAINED policy
trunk's conditioning vector retains essentially NONE of it. This is
the opposite of the parent's G2 shape (decodable-but-unused): here the
representation never extracts it. Architectural diagnosis: a
SpatialSoftmax-keypoint trunk is a POSITION extractor — attribute
CONJUNCTION (marker color <-> object color matching across the scene)
barely survives keypoint pooling. R1-R3 worked because position
proxies existed (single targets, marker-at-goal, task-identifying
statics); F4 removed the proxies — two interchangeable objects bound
only by attribute matching — and the trunk failed. This single result
explains the R4 wrong-object class, the 63% marker ceiling, and (as
the same bottleneck squeezed through a 16-d embedding) the channel
arms' collapse to ~25%.

## Program consequence

The next capability lever is neither data (priced: 3x demos bought
36->63% then plateaued at binding failures; noise nil; recovery-states
weak) nor the head (dp>l1 already banked) but the TRUNK: attribute-
preserving features (channel-attention pooling, larger cond, or
appearance tokens). Recorded for the R5 memo as the measured boundary
of the recipe — with these two probes as the evidence that locates it.
