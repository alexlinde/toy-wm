# Corner token probe — token-gated skills don't compose for recovery

**Date:** 2026-08-22. Exploratory diagnostic (R3 amendment #4b), NOT a
pre-registered read. Script: scripts/corner_probe.py; artifacts:
research/artifacts/corner_probe_{l1,dp}.json.

**Setup:** 12 synthetic push2 states — stage 1 done, second object
pinned against a wall (extraction requires grip: effector r=3 +
half-width 4 > the 5 u wall gap). United checkpoint evaluated under
different task tokens. l1_united_s2 results:

| token | success | gripped (ever) | escaped wall |
|---|---|---|---|
| push2 (correct) | 2/12 | **0/12** | 3/12 |
| pick (wrong) | 0/12 | **3/12** | 0/12 |
| NULL (untrained row) | 0/12 | 0/12 | 2/12 |

**Reads:**
1. **Token-gated skill suppression is real.** Under the push2 token
   the model NEVER engages grip — the one skill that can extract. The
   handful of escapes/successes are pure-push flukes (wall-side
   nudging). Under the pick token grip DOES engage (3/12) — the token
   is the gate on the skill, extending the R3 delegation finding from
   task selection to skill availability.
2. **But cross-skill recovery doesn't compose.** The pick token grips
   and then executes pick-place semantics (seeks a pedestal that
   isn't there; hovers) — 0 escapes, 0 deliveries. No single token
   yields extract-then-deliver. Skills are token-gated monoliths.
3. **Design consequence:** recovery from wall-trap states requires
   SEQUENCED conditioning — e.g. pick-token to extract, then
   push2-token to deliver. That is exactly the plan-execution arm of
   the chained-instruction rung (R4 input note): an external schedule
   switching tokens mid-episode. Named follow-up (cheap, unfunded):
   a token-schedule probe on these same 12 states would preview
   whether frozen R3 checkpoints can execute a 2-step plan under
   external switching.
4. Caveat: NULL row is untrained in R3 checkpoints (no task dropout —
   the R3 confound); its row is noise, not "no instruction". R4
   trains NULL rows via channel dropout.

Corner-trap fix itself stays deferred (amendment #4c): it needs
cross-skill data or sequenced conditioning, both belonging to later
rungs. The wall-trap OOD class is recorded for the R5 memo.
