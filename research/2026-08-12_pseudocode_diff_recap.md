# Pseudo-code diff #2 — π*0.6 RECAP vs our G1-(e)/(e2b) advantage-conditioned rounds

**Date:** 2026-08-12 (comparison #2 of the sequential program).
**Purpose:** retrospective faithfulness audit — the durable finding
"weight-space fine-tuning SWAPS basins, never unions (measured twice
with the advantage-conditioning counter-design in place)" rests on our
RECAP-shaped instantiation; scope it honestly for the G4 writeup.
**Sources:** arXiv 2511.14759 (HTML v2; Algorithm 1 verbatim; α, β,
H, N, C_fail numerics NOT exposed — flagged); our side from
`scripts/fit_value_baseline.py`, `scripts/g1_e_rl.sh`,
`scripts/g1_e2b_rl.sh`, `src/jepawm/models/{value_head,policy_distill}.py`,
`history/{LEARNINGS,RESULTS}_2026-07-31_to_08-09.md` (file:line refs
inline via the 2026-08-12 recon).

**Headline (two results):**
1. **NEW DEFECT RECORDED — the bin-sign collapse.** Our 2-bin
   "advantage" conditioning is mathematically OUTCOME conditioning:
   V̂ = sigmoid(·) ∈ (0,1) strictly, so sign(S − V̂) ≡ S — every frame
   of a success is bin 1, every frame of a failure bin 0, and the
   value function contributed nothing to the bin (only the |A| loss
   weight). Recorded nowhere in-tree until now.
2. **The durable finding STANDS, re-scoped and externally
   corroborated.** What we measured twice is basin-swapping under
   outcome-conditioned, advantage-WEIGHTED, single-iteration BC
   continuation. And π*0.6's own Algorithm 1 quietly agrees with the
   conclusion: PI retrains BOTH policy and value FROM THE PRETRAINED
   BASE every iteration — "we found this to be useful for avoiding
   drift" — i.e. the frontier engineered around weight-space
   continuation rather than solving it. Our (e2b) re-basing onto
   aux10 (not continuing from round-1 RL arms) matched their practice
   before we knew it was their practice.

---

## 1. RECAP (arXiv 2511.14759) — pseudo-code

```
# Algorithm 1 (verbatim structure)
V_pre ← train on D_demo (Eq.1);  π_pre ← train on D_demo (Eq.3, V_pre)
D_l ← task demos
V_l^0 ← finetune V_pre on D_l;   π_l^0 ← finetune π_pre on D_l
for k = 1..K:                                   # K = 1..2 in practice
    collect with π_l^{k-1}  (+ LIVE TELEOP CORRECTIONS on error;
                             corrections hard-labeled I=True)
    D_l += everything                            # NO filtering
    V_l^k ← finetune FROM V_pre on D_l           # reset-to-base
    π_l^k ← finetune FROM π_pre on D_l           # reset-to-base ("avoiding drift")

# value: 670M VLM head, DISTRIBUTIONAL — p(V | o_t, l) over 201 bins,
#        CE to binned return-to-go (Eq.1); rewards r_t = -1/step,
#        -C_fail on failure (Eq.5)
# advantage: n-step bootstrapped A(o_t, a_t) = Σr + V(o_{t+N}) − V(o_t)
#        I_t = 1[A > ε_l],  ε_l = 30th PERCENTILE of task values
#        → PER-CHUNK indicator; CAN FLIP WITHIN AN EPISODE
# conditioning: literal text token "Advantage: positive/negative" in
#        the language prefix; objective = DUAL NLL (Eq.3):
#            -log π(a|o,l)  - α·log π(a|I,o,l)
#        with random INDICATOR DROPOUT → classifier-free guidance
# deploy: I=True always; optional CFG tilt (Eq.2) with weight β
# deployment shape: PER-TASK SPECIALISTS from π_pre; a separate final
#        GENERALIST trained FROM SCRATCH on the union (Sec IV-C,
#        UNCONFIRMED context)
```

## 2. Ours — G1-(e) / G1-(e2b) pseudo-code

```
# ONE iteration per round. (e): bases kA/pA; (e2b): bases aux10_s{1,3,5}
# collect: attempt-all rollouts of the arm panel (NO corrections channel;
#          reward = binary sim truth, γ=1, undiscounted — pinned for
#          at-cap demolition wins)
# value (fit_value_baseline.py): V̂(s_t) = sigmoid(MLP(token_readout ⊕
#          kept seam dims)) per ROLLOUT FRAME; BCE against the EPISODE
#          OUTCOME broadcast to every frame; group-level split;
#          AUC/Brier/ECE audited BEFORE labels trusted (0.905 / 0.855)
# advantage sidecar:  A_t = S − V̂(s_t);   bin_t = 1[A_t > 0]
#          == S  (THE COLLAPSE: sigmoid ⇒ sign(A) ≡ S, every frame)
# conditioning: zero-init nn.Embedding(2,16) CONCAT into the GRU trunk
#          input (v4→v5 graft, step-0 forward ≡ base, unit-tested);
#          SINGLE conditioned BC loss: mse + ce + λ_done·bce (+λ_aux);
#          |A| enters as a per-frame WEIGHT clip(|A|, 0.05, 1) on
#          cont/grip only (floor>0 enforced twice: anti-filtering)
# deploy: fixed bin=good at every decision (no unconditional head,
#          no CFG)
# no PG, no TD, no filtering anywhere
```

## 3. Diff table

| aspect | π*0.6 RECAP | ours (e)/(e2b) | verdict |
|---|---|---|---|
| data channels | demos + teleop corrections + autonomous | demos + autonomous | corrections channel ABSENT (it is option (D)'s DAgger channel by another name) |
| reward | per-step −1, −C_fail, fleet outcome | binary sim truth, γ=1 | cleaner, undiscounted — deliberate |
| value form | distributional 201-bin CE to return-to-go | per-frame BCE on broadcast episode outcome | different estimator class |
| value input | rollout state (o_t, ℓ) | rollout state (tokens ⊕ proprio∪goal) | faithful — and BOTH hit the same wall (our KG2 AUC 0.56/0.58 ×2 → SPEC's s0 scoping) |
| advantage | n-step bootstrapped, 30th-pct threshold, PER-CHUNK, flips within episode | A=S−V̂, bin=1[A>0] **≡ S**, per-episode constant | **NOT faithful — outcome conditioning** |
| conditioning entry | text token in prefix | embedding concat in trunk | mechanically equivalent for a non-VLM |
| objective | DUAL NLL (uncond + α·cond) + indicator dropout → CFG | single conditioned BC + \|A\| weighting | dual-loss/CFG machinery ABSENT |
| deploy | I=True (+CFG β) | bin=good constant | faithful minus CFG |
| filtering | none | none (floor 0.05, enforced twice) | faithful — the counter-design HELD |
| iterations | K=1–2, RESET-TO-BASE each round | one per round; (e2b) re-based onto aux10 | scale deviation; reset practice MATCHES |
| deployment shape | per-task specialists from pretrain (+from-scratch generalist) | per-family arms | matches — the frontier is population-shaped here too |

## 4. Audit findings

**(a) The bin-sign collapse (new record).**
`fit_value_baseline.py:598-600`: `a = S − probs; bin = 1 if a > 0`.
With `probs = sigmoid(·) ∈ (0,1)` and S ∈ {0,1}, bin ≡ S identically.
Consequences, honestly stated:
- The conditioning channel tested in (e)/(e2b) was **episode-outcome
  conditioning** (upside-down-RL / return-conditioned BC at episode
  granularity), not chunk-level advantage conditioning.
- The value model's ONLY causal role was the |A| loss weighting
  (which does implement the intended profile: rare wins ≈ max weight,
  expected outcomes ≈ floor).
- This does NOT overturn the (e)/(e2b) gate results: the bars fired
  on measured capability; the anti-filtering counter-design held; the
  perception control (e2b) is unaffected. What changes is the
  MECHANISM NAME the record should use.

**(b) Scoping of the durable finding (for the G4 writeup).**
"Weight-space fine-tuning swaps basins, never unions" is measured
twice under: outcome-conditioned + advantage-weighted BC, single
iteration, no corrections channel, 6 fine-tunes and ~1–3k episodes
per round, 3 seeds. Two RECAP mechanisms are UNTESTED at our scale:
(i) within-episode per-chunk advantage indicators (state-local credit
assignment), (ii) the dual-loss + indicator-dropout + CFG machinery.
Whether either changes basin dynamics is unmeasured — the honest
writeup sentence is "a RECAP-shaped variant," not "RECAP."
**External corroboration, new:** π*0.6 resets policy AND value to the
pretrained base every iteration, verbatim "for avoiding drift over
multiple iterations" — the frontier's own recipe treats weight-space
continuation as the thing to avoid. Our finding and their engineering
practice point the same way; the writeup can cite Algorithm 1
directly.

**(c) Pins for any future RL rung (extends SPEC §4 arm (E), recorded
here; SPEC text unchanged):**
1. TRUE advantage bins: n-step bootstrapped A at chunk granularity,
   percentile-thresholded per family — the bin must be able to flip
   within an episode, and the sidecar schema must assert
   `bin ≢ outcome` on any corpus with V̂ variation (the collapse
   guard this audit would have wanted).
2. Dual loss + indicator dropout. CFG is AVAILABLE even for our
   deterministic head: a_cfg = a_uncond + β·(a_cond − a_uncond) on
   the cont dims (two forward passes) — the extrapolation form
   needs no likelihood.
3. Conditions at s0, not rollout state (unchanged — the twice-measured
   KG2 value blindness, AUC 0.56/0.58 vs the s0 judge's 0.877).
4. Consolidated base prerequisite (unchanged). The corrections
   channel and option (D) are the same channel — fund once, if ever.
5. Reset-to-base per iteration (adopt PI's practice explicitly;
   (e2b)'s re-basing already did).

**(d) Resonance noted, no claim:** (e)'s policy corpora mixed OTHER
arms' bank rollouts with demos — cross-arm trace consumption inside
the RL round, predating the (e3b) trace-poison finding. The at-cap
flail loss phenotype recorded at (e) and the later poison phenotype
are distinct on their faces; left as an observation for any future
consolidation post-mortem, not a mechanism claim.

## 5. Verdict

The finding stands with sharpened scope; the record gains one new
defect (bin ≡ S, previously invisible), one new corroboration (PI's
reset-to-base), and five concrete pins for the deferred RL rung.
LEARNINGS_LATEST gets the one-paragraph pointer; RESULTS/SPEC
unchanged (no numbers moved).
