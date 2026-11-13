# R7c — instruction tokens instead of the visual marker (design)

Date: 2026-11-13. Status: Phase 0 PRE-REGISTERED here, before any
marker-free model is trained. Phases 1–2 are sketches, each
pre-registered by amendment at the gate before it.

## 0. Decision (user, 2026-11-13)

- The goal marker drawn into the image goes away. Destinations are
  physical things in the scene (floor tiles, the pedestal) that the
  model has to find; **which** object goes **where** is given to the
  policy as an instruction (object token + destination token), because
  that is what the R8 language layer will output.
- Order of work: settle the instruction interface (Phase 0) → retrain
  without the marker (Phase 1) → mid-episode recovery / perturbation
  test on the new base (Phase 2; R7b amendment #4 moves here) → R8
  (language layer + wider instruction and object space).
- Compute: bigger or multiple boxes are fine to save wall-clock
  (user); the $500 program cap and the launch-gate rule still apply.
- This supersedes the plan's "goal spec rendered as the F4 marker in
  pixels" interface (`2026-11-10_r7_plan.md` §9).

## 1. Evidence going in

- **R4 (2026-08-22, RESULTS R4):** the same setup — tiles as physical
  destinations, no marker, instruction as tokens — on the old trunk.
  Marker 63% trained / 18–29 of 36 never-trained; object + goal tokens
  (late fusion) 26% trained / 7–13 of 36 never-trained. Two readings:
  - Against tokens: −38 points on trained pairings.
  - For tokens: the token arm did the never-trained pairing at about
    its trained rate (it composes); the marker does not.
  - Mechanism located by probe: the keypoint trunk kept positions and
    discarded attribute binding (commanded object decodable at 60% =
    majority rate from the cond vector). "The next lever is the trunk."
- **Since R4:** the trunk gained the attribute-reconstruction aux head
  (`ssm_aux`), and marker F4 went from 63% to 99% on trained pairings
  (R7b R3: 537/540). The token arm was never rerun on it.
- **R7b (amendment #3 + the cell breakdown in #4):** with the marker,
  R3 does the never-trained pairing at 68/108 against 537/540 trained;
  73 of its 97 remaining F4 + recovery-suite failures are that pairing.
- **Why late fusion alone may still fail:** tokens concatenated after
  the trunk can only select among what the trunk already binds. Early
  fusion (FiLM on the conv features, as in language-conditioned
  policies) lets the instruction steer which keypoints form. Both are
  tested.

## 2. Interface (frozen for Phase 0)

- **Instruction ids:** up to two (object, destination) pairs,
  `[obj1, goal1, obj2, goal2]`; objects 0/1 (+ NULL), destinations
  tile_a / tile_b / ped (+ NULL). Phase 0 uses one pair.
- **Arm LATE:** object and destination embeddings (16-d each, shared
  tables for both pairs, 64-d total) concatenated to the trunk's cond
  vector before the diffusion head.
- **Arm FILM:** LATE plus FiLM (per-channel scale and shift from the
  instruction vector) on each of the trunk's three conv blocks,
  zero-initialised so it starts identical to LATE.
- **Aux target for both:** instruction-independent — per object slot
  (present, x0, shape) and the three landmark x positions (tile_a,
  tile_b, pedestal). The marker-era target included the commanded
  goal's x, which a trunk that cannot see the instruction cannot know.
- Everything else is R3's recipe: dp head (DDPM-100 / DDIM-10), 32
  keypoints, horizon 16, replan 8.

## 3. Phase 0 — does the instruction interface work on the current trunk? (pre-registered)

- **Scenes:** the existing F4 family (2 objects × 2 tiles × pedestal),
  rendered with `marker=False`. No world change.
- **Arms × 3 seeds, F4-only models:**
  - MARK (control): marker in pixels, no tokens — R3's recipe
    restricted to its F4 corpora.
  - LATE, FILM: marker-free renders of the same corpora.
- **Corpora:** R3's three F4 corpora re-collected marker-free from the
  same namespaces with the same v2 teacher (`demos/r4c` 1,500,
  `r7rec/corpus` 300, `r7rec/corpus_ped` 280 episodes; the teacher is
  not a pixel policy, so scenes and trajectories are identical and
  only the rendering differs — verified at collection by comparing
  actions and privileged state episode by episode). MARK reuses R3's
  marker corpora. The never-trained pairing (o1 → tile_b) stays out of
  all training.
- **Steps:** 137,000 each (R3's 207k scaled by the F4 share of its
  frames, 109k of 165k); lr 1e-4, batch 64, warmup 500, as R3.
- **Reads (DDIM-10, exploit-excluded):** heldout F4 (216 per seed) and
  the recovery suite (208 per seed), marker and marker-free twins,
  paired by (seed path, instruction). Pooled over 3 seeds.
- **Bars:**
  - **Q-i(a) trained pairings (the gate):** an instruction arm is
    VIABLE iff it shows no REGRESS vs MARK on the trained cells of
    heldout F4 (540) and of the recovery suite (516).
  - **Q-i(b) never-trained pairing (216 = 108 + 108):** reported for
    every arm with the paired test vs MARK; "composes better" iff
    favourable at p < 0.05.
  - **Selection:** among VIABLE arms, the one with more successes on
    the never-trained pairing; if LATE and FILM do not differ there at
    p < 0.05, LATE (the simpler one).
  - **K-i:** if neither arm is VIABLE, no retrain is launched blind.
    The better arm is probed (is the commanded object's position
    decodable from the cond vector?) and the result comes back to the
    user with a proposal.
  - Sanity, reported: MARK (F4-only) vs R3 (joint) on the same suites.
- **Budget:** 9 trainings of 137k steps + 36 evals; two A100s ≈ 2 h
  each, ≈ $8–10.

## 4. Phase 1 — retrain without the marker (sketch)

- One scene family, commanded by instruction, replaces the
  marker-based F1–F3 families in the model:
  - single instruction "put X on Y" covers pushing to a tile (F1's
    skill) and placing on the pedestal (F3's skill) — the F4 cells;
  - two instructions "put X on Y and Z on W" covers the two-object
    sequencing F2 exercised. This is a new task on the existing F4
    scenes: a bound two-pair spec, a conjunctive tracker that handles
    tile and pedestal goals together, a sequential teacher, suites.
    No physics or scene-generator change; recorded by amendment with
    the teacher's own census before any training.
- The never-trained pairing stays held out, so composition remains
  measurable until R8 widens the space.
- **Clean-up as we go (user, 2026-11-13; house rule):** retired code is
  deleted, not parked — git history is the archive. Staging:
  - once Phase 0 is launched (boxes pinned to their commit): the
    teacher-free families and, if the user confirms, the RL stack;
  - at the Phase 0 read (the marker control is needed until then): the
    marker rendering path and flag, marker suites, the marker-based
    F1–F3 families (generators, teachers used only by them, collector
    tasks, suites, tests) and the one config allowance for checkpoints
    without an `instr` key;
  - when the new model ships to the viewer: the web twins of the same.
- Recovery corpora (near-miss starts) are re-collected marker-free.
- Web viewer: marker-free render twin, instruction passed to the ONNX
  model, picker drives the tokens.

## 5. Phase 2 — perturbation test on the new base (sketch)

R7b amendment #4's design carries over unchanged in form (shake,
bursts, takeover; PERT vs CTL fine-tunes; the half-the-loss bar), with
corpora and censuses re-collected marker-free on the Phase 1 base.

## 6. Budget

R7c line: $60 (Phase 0 ≈ $10, Phase 1 ≈ $25–35, Phase 2 ≈ $5–10).
Program ≈ $215 of $500 at the start of R7c.

## Amendment log
- **#1 (2026-11-13, before any Phase 0 model trained): both renderings
  are collected on the training box.** §3 said MARK reuses R3's marker
  corpora and the marker-free corpora are verified identical to them
  episode by episode. That check stopped the first launch on all three
  boxes: R3's corpora were collected on the VM (numpy 2.5) and the
  boxes run numpy 1.26, so the push teacher's actions differ in the
  last ulp in 377 of 2,080 episodes and 4 episodes diverge visibly
  (same outcome and length). Fix: each box collects the marker and the
  marker-free renderings itself (same namespaces, same teacher), the
  check is bit-exact between those twins, and MARK trains on the
  box-collected marker corpora. Nothing else changes. Cost of the
  false start: about 5 idle minutes on three boxes. Launched at commit
  41b622d on 3 × A100 (us-east-1), one seed per box. Jobs:
  `artifacts/r7c_p0_jobs.py`.
