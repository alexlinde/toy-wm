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
- **#2 (2026-11-13): Phase 0 read — K-i fires (neither arm VIABLE);
  FiLM is close; Phase 0b pre-registered** (`artifacts/r7c_p0.json`,
  read script `r7c_p0_read.py`). 9 trainings of 137k steps, 18 evals,
  0 job failures; corpus twins bit-exact on all three boxes.
  - **Heldout, pooled over 3 seeds, paired vs MARK (+arm-only /
    −MARK-only, exact McNemar p):**

    | arm | F4 trained /540 | recovery trained /516 | never-trained pairing /216 |
    |---|---|---|---|
    | MARK (marker, F4-only) | 529 | 495 | 52 |
    | LATE | **438** (+2/−93, REGRESS) | **392** (+9/−112, REGRESS) | 74 (+59/−37, p = 0.03) |
    | FILM | 520 (+6/−15, p = 0.08) | **476** (+14/−33, p = 0.008, REGRESS) | 92 (+63/−23, p = 2e-5) |

  - **Q-i(a):** LATE fails on both suites. FILM passes on heldout F4
    and fails on the recovery suite. **Neither is VIABLE → K-i: no
    retrain is launched on either arm as it stands.**
  - **Q-i(b):** both instruction arms do the never-trained pairing
    better than the F4-only marker (FILM 92 vs 52). FILM vs LATE there:
    92 vs 74, p = 0.13.
  - **FILM vs LATE on trained pairings:** 520 vs 438 and 476 vs 392
    (p < 1e-15 both). Early fusion is the lever R4 was missing.
  - **Sanity, and a finding:** MARK (F4-only) vs R3 (joint F1–F4, same
    marker): trained 529 vs 537 (p = 0.04) and 495 vs 495, but the
    never-trained pairing **52 vs 143 of 216** (p = 2e-18). Per seed
    MARK gets 15 / 13 / 24 of 72 where R3 gets 22 / 61 / 60. Training
    alongside other task families is what made the marker compose; an
    F4-only model, marker or tokens, composes poorly.
  - **K-i probe — what the failures are (trained pairings; F4 +
    recovery; classified from privileged state):**

    | | MARK | LATE | FILM |
    |---|---|---|---|
    | failures | 32 | 226 | 60 |
    | right object, wrong destination | 2 | 101 | 10 |
    | both objects moved | 15 | 43 | 23 |
    | nothing moved | 6 | 35 | 14 |
    | right object, short or far | 5 | 30 | 12 |
    | wrong object only | 4 | 17 | 1 |

    LATE picks the right object and takes it to the wrong tile: the
    trunk does not hand the head a usable "which tile is which"
    (o0→tile_a and o0→tile_b carry 149 of its 226 failures; pedestal
    cells 33). FILM removes that class almost entirely; what is left
    looks like MARK's own failure mix at about twice the count, worst
    on o0→tile_b (26 of 60).
  - **Proposal taken forward as Phase 0b (pre-registered here, before
    any of its models train). Two levers, crossed:**
    - **Grounding (arm suffix G):** FiLM plus an aux target that asks
      the cond vector where the instruction points — per pair, the
      commanded object's x and the commanded destination's x. The
      marker-era aux target contained exactly this (the commanded
      goal's x); Phase 0's instruction arms had it removed because a
      late-fusion trunk cannot know it. A FiLM trunk can.
      (`--instr filmg`.)
    - **Joint data (arm suffix J):** singles plus the two-instruction
      task (F4x2, commit 4d33d10; teacher census 432/432 heldout, 0
      exploits). The R3-vs-MARK gap above says task diversity matters
      for composition; the doubles are the diversity this family has.
      Corpus: 1,200 two-instruction demos over the 8 trained ordered
      cells (150 each), namespace `demos/r7c/f4x2`.
    - **Arms × 3 seeds:** FILMG (singles, 137k steps), FILM-J and
      FILMG-J (singles + doubles, 285k steps = the same per-frame
      exposure). FILM (singles) and MARK are Phase 0's.
    - **Reads:** as Phase 0 on heldout F4 and the recovery suite, plus
      the two-instruction heldout suite (432 per seed: 288 trained-cell
      rows, 144 rows containing the never-trained pairing); FILMG
      (singles) is also run on it zero-shot, report-only.
    - **Bars:** VIABLE as Q-i(a) (no REGRESS vs MARK on trained cells
      of heldout F4 and of the recovery suite). A joint arm is the
      **retrained base** iff it is VIABLE and solves ≥ 85% of the
      two-instruction trained-cell rows pooled (864). If both joint
      arms qualify: the one with more never-trained-pairing successes
      (singles 216 + doubles 432 pooled); no difference at p < 0.05 →
      FILM-J (simpler). Never-trained-pairing results are reported for
      every arm. If no joint arm qualifies, FILMG's result says
      whether grounding alone closes the single-instruction gap, and
      the next step comes back to the user.
    - **Why this is not "launching the retrain blind":** the joint
      arms are what Phase 1 sketched, run now as gated pilot arms on
      idle boxes; nothing ships unless the bars above are met.
  - **Budget:** Phase 0 ≈ 3 boxes × 1.7 h ≈ $10. Phase 0b: 3 boxes ×
    ≈ 2 h ≈ $12. R7c ≈ $22 of $60 after 0b; program ≈ $237 of $500.
- **#3 (2026-11-13): Phase 0b read — no joint arm qualifies; grounding
  alone is VIABLE and composes; the next step is the user's**
  (`artifacts/r7c_p0b.json`, read script `r7c_p0b_read.py`; failure
  classes `r7c_p0b_tax.{py,json}`). 9 trainings, 27 evals, 0 job
  failures; the two-instruction corpus was 1,200/1,200 teacher
  successes on every box; 0 exploit rows in any eval. Launched at
  commit 213e339 on the three Phase 0 boxes, one seed per box.
  - **Heldout, pooled over 3 seeds, paired vs MARK:**

    | arm | F4 trained /540 | recovery trained /516 | never-trained pairing, singles /216 | two-instruction trained rows /864 |
    |---|---|---|---|---|
    | MARK (Phase 0) | 529 | 495 | 52 | — |
    | FILM (Phase 0) | 520 (p = 0.08) | **476** (p = 0.008, REGRESS) | 92 | — |
    | FILMG | 530 (+11/−10) | 482 (+14/−27, p = 0.06) | **176** (+130/−6, p = 2e-31) | 3 (zero-shot) |
    | FILM-J | 525 (+6/−10) | **473** (+15/−37, p = 0.003, REGRESS) | 87 | 823 (95.3%) |
    | FILMG-J | 527 (+8/−10) | **470** (+11/−36, p = 0.0003, REGRESS) | 139 | 822 (95.1%) |

  - **Bars.** FILMG is VIABLE (recovery is 13 rows short of MARK,
    p = 0.06 — inside the bar, not comfortably). Both joint arms clear
    the 85% two-instruction bar by a wide margin (per seed 272–277 of
    288) and fail VIABLE on the recovery suite. **No joint arm
    qualifies; no retrained base is declared.**
  - **Grounding is the composition lever.** FILMG does the
    never-trained pairing 176 of 216 (81%; per seed 63 / 48 / 65 of
    72), against FILM 92, MARK 52 and R3's marker model 143. On
    trained cells FILMG vs FILM is 530 vs 520 (p = 0.09) and 482 vs
    476 (p = 0.48): grounding does not cost anything there.
  - **Joint data does not hurt trained singles and does not help
    composition.** FILM-J vs FILM: 525 vs 520, 473 vs 476 (p = 0.36,
    0.78). FILMG-J vs FILM-J: 527 vs 525, 470 vs 473, doubles 822 vs
    823. But on the never-trained pairing FILMG-J trails FILMG, 139 vs
    176 (p = 7e-5): the doubles show object 1 at every destination
    except tile_b eight more ways, which reads as more evidence for
    the shortcut. Amendment #2's guess that the doubles would supply
    the task diversity R3 had is not supported.
  - **Two-instruction rows that contain the never-trained pairing
    (report-only, /432):** FILM-J 121, FILMG-J 140. Strongly ordered:
    with the pairing second, 106 and 135 of 216; with it first, 15 and
    5 of 216. Eyes: with it first the policy does carry the green
    object to the magenta tile, then wedges against the red object
    that still sits there.
  - **What the recovery gap is (trained cells, F4 + recovery,
    classified from privileged state; thresholds differ slightly from
    amendment #2's table, same classes):**

    | | MARK | FILM | FILMG | FILM-J | FILMG-J |
    |---|---|---|---|---|---|
    | failures | 32 | 60 | 44 | 58 | 59 |
    | both objects moved | 16 | 33 | 9 | 42 | 20 |
    | nothing moved | 7 | 14 | 20 | 5 | 17 |
    | wrong object only | 4 | 1 | 7 | 5 | 10 |
    | right object, short / far / wrong tile | 5 | 12 | 8 | 6 | 12 |

    The loss against MARK sits in the recovery suite's red-object tile
    cells (o0→tile_a and o0→tile_b: MARK 206 of 216; FILM 187, FILMG
    203, FILM-J 186, FILMG-J 190). Eyes on FILM-J's failures there:
    near-miss starts where the other object sits beside the commanded
    one; the gripper comes down between or against the pair, shoves
    both, and stalls for the rest of the episode. This is R7b
    amendment #3's stall class in clutter, not a wrong reading of the
    instruction. FILMG's own residue is different: 9 of its 44 are
    o1→ped starts already near the pedestal where it never moves.
  - **Side finding (not a census):** the in-training dev check uses
    the 100-step sampler; the joint models score 10–14 of 24 there
    while the same checkpoint scores 21 of 24 under the deploy sampler
    (DDIM-10; the 3 misses are the never-trained pairing). Confirmed
    on film_j seed 0 on the box. All censuses use DDIM-10. The dev
    check should use the deploy sampler; fix at clean-up.
  - **Eyes:** `runs/r7/eyes/r7c_p0b/` — two-instruction successes
    (order respected, pedestal placements on top, no marker), FILM-J
    recovery failures, never-trained-pairing episodes.
  - **Budget:** Phase 0b ran 20:18Z–22:50Z on 3 boxes ≈ $15 (projected
    $12; the joint arms took 100 min, not 80). Boxes terminated
    22:50Z, all outputs pulled (2,589 files per box, checksummed).
    R7c ≈ $25 of $60; program ≈ $240 of $500.
  - **Returned to the user (per the bar above).** Options: (A) take
    FILMG-J as the base as it stands — it is the Phase 1 recipe (one
    family, singles + doubles + recovery, marker-free), already
    trained on 3 seeds — and make the recovery gap the explicit target
    of Phase 2's perturbation demos; this sets aside the VIABLE bar on
    the recovery suite and so needs the user's go. (B) one more pilot
    before declaring a base (e.g. FILMG-J with the recovery corpora
    up-weighted or enlarged with cluttered near-miss starts).
- **#4 (2026-11-13, PRE-REGISTERED before any perturbed corpus
  exists): the user takes option A; Phase 2 — perturbation and
  takeover demonstrations on the FILMG-J base.**
  - **Decision (user, 2026-11-13):** "let's proceed with A". The
    grounded two-instruction model (FILMG-J, Phase 0b, 3 seeds) is the
    base as it stands; the VIABLE bar on the recovery suite is set
    aside by the user, and closing that gap is this phase's explicit
    target. Phase 1 as sketched in §4 is therefore not run separately:
    FILMG-J is that recipe.
  - **Local checks before this registration (CPU, at 8f7b6c7):**
    two-instruction teacher under shake + bursts 155/160; takeover
    from near-miss starts with FILMG-J seed 0 as driver, t* ~ U[10,
    60]: 24 episodes kept, teacher finishes 24/24, 13 driver-solved
    scenes skipped; a 40-step fine-tune from the base checkpoint runs
    end to end. Strengths below are R7b amendment #4's, frozen.
  - **Perturbed corpora (teacher, marker-free, per box):**
    - SHK: singles, five trained cells, 300 episodes, shake 3 × 16
      u/s, window 60.
    - BST: same, bursts 2 × 4 steps, motion 0.8, grip-flip 0.3,
      window 60.
    - TKO_s: same cells, 300 episodes; driver = base seed s under SHK
      + BST for t* ~ U[20, 100] steps, teacher finishes.
    - **RTK_s (new, aimed at the recovery gap):** near-miss starts
      (`commanded_rec`), five trained cells, 300 episodes; driver =
      base seed s, unperturbed, t* ~ U[10, 60], teacher finishes. This
      puts demonstrations at the states the policy itself reaches
      from a near miss, including the wedge between two adjacent
      objects amendment #3 saw.
    - X2P: two-instruction task, 8 trained ordered cells, 4 × 300
      episodes, shake + bursts.
    - Namespaces `r7cpert/*`, disjoint from every suite and from the
      base's corpora.
  - **Arms (3 seeds, one box per seed; fine-tune from base seed s,
    20k steps, lr 5e-5 cosine, `--instr filmg`):** PERT = the base's
    corpora (singles 1,500, doubles 1,200, near-miss 300 + 280) +
    SHK + BST + TKO_s + RTK_s + X2P. CTL = the base's corpora alone.
  - **Reads (DDIM-10, exploit-excluded, paired on identical scenes
    and identical perturbation schedules; base, CTL and PERT all run
    on the same box):** unperturbed heldout F4, recovery suite and
    two-instruction suite; heldout F4 under `shk`, `bst`, `both` and
    report-only `strong` (shake 5 × 20, bursts 3 × 6 at 1.0, grip-flip
    0.5, window 80); the two-instruction suite under `both`
    (report-only).
  - **Bars:**
    - **P-i robustness (trained cells of F4 `both`, 540 pooled):**
      LEVER iff PERT beats CTL at p < 0.05 and PERT_both − CTL_both ≥
      0.5 × (CTL_unperturbed − CTL_both). PARTIAL iff p < 0.05 but
      less than half. NULL otherwise.
    - **P-ii the near-miss gap (recovery suite, trained cells, 516
      pooled, unperturbed):** CLOSED iff PERT shows no REGRESS against
      MARK's Phase 0 census (495) by the standing rule (unfavourable
      p < 0.05 or Δ < −5% of N). PERT vs CTL and vs base are reported
      paired.
    - **P-iii no cost:** no REGRESS of PERT vs CTL on unperturbed
      heldout F4 trained cells (540) or on two-instruction trained
      rows (864), and PERT's two-instruction trained rows stay ≥ 85%.
    - Reported, no bar: the never-trained pairing (singles and
      doubles); `strong`; per-kind censuses; the two-instruction
      `both` census; failure classes; base re-evaluated on the new
      boxes against its Phase 0b census.
  - **Consequence:** P-iii met and P-ii CLOSED → PERT's recipe is the
    demo base recipe; next are the viewer update and the R8 design.
    P-iii met, P-ii not closed, P-i LEVER or PARTIAL → PERT replaces
    FILMG-J as the base and the remaining gap goes back to the user.
    P-iii not met → PERT is not adopted and FILMG-J stands. A
    from-scratch retrain with the perturbed corpora in the recipe
    remains the user's decision.
  - **Launch:** 3 × A100, code pinned at 8f7b6c7 (the job generator
    `artifacts/r7c_p2_jobs.py` is shipped beside it; the clean-up
    commits after 8f7b6c7 are not on the boxes). Projected ≈ 1.2 h ×
    3 boxes ≈ $7–10 (the user's go covered ≈ $10). R7c ≈ $35 of $60
    after it; program ≈ $250 of $500.
- **#5 (2026-11-14): Phase 2 read — PERT is not adopted; FILMG-J
  stands. The perturbed fine-tune did not close the near-miss gap and
  broke the unperturbed two-instruction task** (`artifacts/r7c_p2.json`,
  read script `r7c_p2_read.py`). 3 boxes, 33 collections, 6 fine-tunes,
  72 evals, 0 job failures, 0 exploit rows. Teacher success in the
  perturbed corpora 97–100%; takeover skipped 99–119 driver-solved
  scenes per 300 kept.
  - **Trained cells, pooled over 3 seeds (never-trained pairing in
    brackets):**

    | census | base (FILMG-J) | CTL | PERT |
    |---|---|---|---|
    | F4 /540 | 527 [68/108] | 525 [79] | 523 [78] |
    | recovery /516 | 470 [71/108] | 469 [73] | 460 [79] |
    | two-instruction /864 | 822 [140/432] | 801 [141] | **621** [109] |
    | F4 `shk` | 465 | 472 | 462 |
    | F4 `bst` | 427 | 437 | 434 |
    | F4 `both` | 396 | 404 | 420 |
    | F4 `strong` | 320 | 327 | 337 |
    | two-instruction `both` | 306 | 310 | 378 |

  - **P-i: NULL.** PERT vs CTL on F4 `both`: 420 vs 404 (+75/−59,
    p = 0.20); CTL's perturbation loss is 121 rows, PERT recovers 16.
  - **P-ii: NOT CLOSED.** Recovery suite vs MARK (495): base 470, CTL
    469, PERT 460 (+13/−48, p = 8e-6). PERT vs CTL 460 vs 469
    (p = 0.30). The takeover-from-near-miss corpus did not move it;
    the loss stays in the red-object tile cells (PERT 184 of 216,
    MARK 206).
  - **P-iii: NOT MET.** F4 unperturbed is level (523 vs 525), but
    two-instruction trained rows fall from CTL's 801 to **621 of 864**
    (+29/−209, p = 8e-35; 72%, under the 85% floor), on every seed
    (215 / 197 / 209 of 288) and every cell (67–86 of 108).
  - **Registered consequence: PERT is not adopted; FILMG-J stands as
    the base.**
  - **What else the table says.** (a) The base is brittle under these
    perturbations: 527 → 396 on F4 `both`, 822 → 306 on the
    two-instruction suite. (b) Perturbed demos do buy robustness on
    the two-instruction task under perturbation (378 vs 310,
    p = 0.0003) — at the price above. (c) Fine-tuning alone (CTL)
    costs a little on doubles (801 vs 822). (d) The base re-evaluated
    on the new boxes matches its Phase 0b census scene for scene
    (648/648, 624/624, 1,296/1,296).
  - **Probe of the two-instruction collapse (unperturbed, trained
    cells):** PERT's 243 failures are timeouts with the gripper still
    moving: 102 with the first pair never completed (CTL 13), 118 with
    the first done and the second not (CTL 45). Eyes
    (`runs/r7/eyes/r7c_p2/`): objects taken to the wrong destination
    (e.g. onto the pedestal for a tile instruction), then wandering.
  - **A labelling flaw found while probing (candidate cause, not yet
    tested).** The trainer cuts each demonstration into 16-step action
    chunks. In a shaken or burst episode, a chunk that starts before a
    disturbance carries, after it, the teacher's reaction to something
    the policy cannot see coming at the chunk's first frame. In the
    perturbed two-instruction corpus 26% of chunk starts have a
    disturbance inside their first 8 actions and 37% inside all 16.
    Takeover corpora do not have this problem (the saved segment is
    undisturbed). The correct target is to stop supervising a chunk at
    the first disturbed transition after its start. R7b amendment #4's
    design had the same flaw; it was never run.
  - **Side findings.** (i) MARK's per-scene census is frozen as data
    (`artifacts/r7c_mark_census.json`, written at 8f7b6c7 by
    `r7c_mark_census_freeze.py`) because the marker code is gone.
    (ii) EMA vs raw weights of FILMG-J seed 0 on CPU: identical under
    DDIM-10 on the recovery suite (156 of 172 trained rows each);
    under DDPM-100 on the dev suite raw 20 of 20, EMA 10 of 20. The
    low in-training dev scores in Phase 0b were that; the dev check
    now uses DDIM-10 (commit e724a9f). (iii) A fine-tune restarts the
    EMA from the raw weights at step 0 (decay starts at 0); same for
    PERT and CTL.
  - **Budget:** Phase 2 ran 23:10Z–00:17Z on 3 boxes ≈ $7. Boxes
    terminated, outputs and corpora pulled (6,488 files per box).
    R7c ≈ $32 of $60; program ≈ $247 of $500.
  - **Clean-up done in parallel (commits 6a0c688 … 088d927):**
    teacher-free families, the RL stack (own commit c65f545), the
    marker and the F1–F3 families, the `none` and `late` model modes.
    `scripts/export_web.py` and `scripts/export_engine_goldens.py` do
    not import until the viewer update rewrites them.
- **#6 (2026-11-14, PRE-REGISTERED; launch awaits the user's go):
  Phase 2b — the perturbation test with chunk supervision cut at
  disturbances, and a takeover-only arm.**
  - **Fix (commit 87c4bec):** when a demonstration records bursts or
    shakes that applied to the saved segment, a chunk starting at t is
    supervised only up to and including the first disturbed step ≥ t
    (`dataset.disturbed_steps`). Undisturbed corpora, including the
    takeover sets, are unchanged (0 positions masked); SHK, BST and
    X2P lose 25–28% of their supervised chunk positions. The training
    report prints the per-corpus count.
  - **Arms (3 seeds; fine-tune from base seed s exactly as #4: 20k
    steps, lr 5e-5 cosine):** PERT-M = #4's PERT recipe, same corpora
    (Phase 2's, reused from the pulled copies; shared corpora are
    identical across the three boxes), trained with the fix. TAKE =
    the base's corpora + TKO_s + RTK_s only (no shaken or burst
    demonstrations, so no chunk is affected by the fix).
  - **References, not re-run:** base, CTL and Phase 2's PERT, from the
    Phase 2 census (the base reproduced scene for scene across boxes).
    The code differs from Phase 2's by the clean-up commits and the
    fix; the clean-up was checked to leave training numerics and
    rendering unchanged.
  - **Reads:** as #4 for each arm (unperturbed F4, recovery,
    two-instruction; F4 under shk / bst / both / strong;
    two-instruction under both).
  - **Bars, per arm, against CTL and MARK exactly as #4:** P-i
    (LEVER / PARTIAL / NULL on F4 `both`), P-ii (CLOSED iff no REGRESS
    vs MARK's 495 on the recovery suite), P-iii (no REGRESS vs CTL on
    unperturbed F4 and two-instruction trained rows; two-instruction
    ≥ 85%).
  - **The flaw as cause:** CONFIRMED iff PERT-M shows no REGRESS vs
    CTL on unperturbed two-instruction trained rows (CTL 801; Phase
    2's PERT 621). Otherwise the damage has another source in the
    shaken / burst data, and TAKE says whether takeover demonstrations
    alone are harmless.
  - **Consequence:** an arm is adoptable iff its P-iii is met. If both
    are: PERT-M if it beats TAKE on F4 `both` at p < 0.05, else TAKE
    (fewer corpora). The adopted arm's recipe replaces FILMG-J's as
    the base recipe; P-ii and P-i are reported with it and any gap
    left goes back to the user. Neither adoptable → FILMG-J stands and
    robustness moves to R8.
  - **Launch plan:** one A100, 6 fine-tunes + 48 evals, ≈ 1.3–1.5 h ≈
    $3 (three boxes ≈ 50 min ≈ $5 if speed matters more). Jobs:
    `artifacts/r7c_p2b_jobs.py`. R7c ≈ $35 of $60 after it.
- **#7 (2026-11-14): Phase 2b read — TAKE adoptable; the PERT-M arm is
  VOID (the mask never reached the loss); Phase 2c pre-registered.**
  - **Run:** one A100, 15:58Z–17:20Z ≈ $2.8 (user's go 2026-11-14).
    6 fine-tunes + 48 evals, no job failures, 0 exploits. Box
    terminated, outputs pulled (12,984 files, count matched).
  - **PERT-M is void, my error.** Commit 87c4bec cleared `valid` after
    a disturbance, but `DPHead.loss` never read `valid` ("DP-faithful
    … no mask"), so the fix changed nothing in training. PERT-M's
    train loss equals Phase 2's PERT to 16 digits at every logged step
    and all 8 censuses match scene for scene (x2: +0/−0). The tests
    checked the mask array, not the loss. The #6 "flaw as cause"
    verdict is therefore NOT READ: the hypothesis is still untested.
    Side result: the clean-up commits left training and evaluation
    numerics unchanged across boxes.
  - **TAKE (base corpora + TKO_s + RTK_s; no masked data, valid):**
    trained rows pooled over 3 seeds, vs CTL (and base):

    | census | base | CTL | PERT | TAKE | TAKE vs CTL |
    |---|---|---|---|---|---|
    | F4 unperturbed /540 | 527 | 525 | 523 | 531 | +11/−5, p = 0.21 |
    | recovery /516 | 470 | 469 | 460 | 484 | +30/−15, p = 0.036 |
    | two-instruction /864 | 822 | 801 | 621 | 802 | +30/−29, p = 1 |
    | F4 shk /540 | 465 | 472 | 462 | 482 | p = 0.23 |
    | F4 bst /540 | 427 | 437 | 434 | 456 | p = 0.073 |
    | F4 both /540 | 396 | 404 | 420 | 427 | +72/−49, p = 0.045 |
    | F4 strong /540 | 320 | 327 | 337 | 331 | p = 0.82 |
    | two-instr. both /864 | 306 | 310 | 378 | 335 | p = 0.105 |

    Never-trained rows: F4 76/108, recovery 76/108, two-instruction
    142/432 (CTL 79, 73, 141). **P-i PARTIAL** (427 vs 404, p = 0.045;
    gain 23 of the 121 lost). **P-ii CLOSED** (484 vs MARK 495,
    +17/−28, p = 0.135: no REGRESS). **P-iii MET** (two-instruction
    92.8%). TAKE is adoptable under #6.
  - **Eyes (seed 0 sheets, `runs/r7/eyes/r7c_p2b`):** TAKE's remaining
    recovery failures are the same wedge / stall pictures as the
    base's; its successes under bursts and shakes are real deliveries.
  - **Wedge test (`artifacts/r7c_wedge.{py,json}`; user's question
    2026-11-14).** Every failed tile episode of the base on trained
    cells (47 = F4 + recovery, 3 seeds) replayed to its last frame and
    handed to a teacher: the carry teacher (top-down pick, carry,
    place) solves 45, the push teacher 46 (by train-pushing both
    objects, up to ~80 steps). 24 of 47 end touching the other object
    (9 also at a wall); 12 of the 24 overshot the tile into it; 8 of
    47 had rested inside tolerance 4–9 steps before the policy pushed
    again. The policy lifted the commanded object in 1 of the 45
    push-method failures. Cause in the data: the single-instruction
    teacher fixes push / carry from the start geometry and never
    switches (the 180 near-miss tile demonstrations: 0 carries); the
    carry teacher releases anywhere inside tolerance while the push
    teacher corrects down to 0.33 × tolerance. Same test on TAKE: 33
    tile failures (11 touching), carry solves 33. Proposed, NOT
    pre-registered here (teacher change, needs the user's go): a
    runtime carry when the push approach is obstructed, as
    `Seq4x2Teacher` already does, and one finish rule for both
    methods. Never-trained-pairing failures (77 of 216) are a
    different class: 34 carry out a different, trained instruction
    and 7 move only the other object; 6 are wedges. Deferred to R8 by
    the user.
  - **Fix (commit ba96167):** the dataset's `valid` becomes `sup`
    (False only after a disturbance cut; tail padding stays
    supervised, as before), labels after the cut are overwritten by
    repeat-last so they cannot enter the network as noised input, and
    `DPHead.loss` averages over supervised positions (all-True batches
    take the old expression). Tests now assert on the loss and its
    gradient, not only on the mask. Checked on the real SHK corpus
    with base seed 0: 26.5% of positions unsupervised; loss 0.135 with
    the mask, 0.347 with it ignored.
  - **Phase 2c, PRE-REGISTERED before data:** PERT-M alone, exactly
    #6's arm (3 seeds, same corpora, 20k steps, lr 5e-5 cosine, from
    base seed s), on the fixed code; 3 fine-tunes + 24 evals on one
    A100, ≈ 45 min ≈ $1.5, inside the $3–5 the user approved for this
    test. Launch guard: the chain fails (`mask_inert`) if a seed's
    step-500 train loss equals Phase 2's PERT value. Bars, the
    flaw-as-cause rule and the PERT-M / TAKE selection rule are #6's,
    unchanged, with TAKE read from Phase 2b. Jobs:
    `artifacts/r7c_p2c_jobs.py`.
  - **Budget:** R7c ≈ $35 of $60 after Phase 2b; program ≈ $250 of
    $500.
- **#8 (2026-11-14, PRE-REGISTERED before data; user's go 2026-11-14
  "yes, have it ready to go"): Phase 2d — the single-instruction
  teacher that carries when hemmed in and has one finish rule
  (`teacher:auto4_v3`, commits 1b94ad9 + bce6dbd).**
  - **Teacher change (new version; auto4_v2 and its sub-teachers are
    untouched, so web goldens and existing corpora stand):** tile
    goals only. (1) A held object's carry is finished. (2) One finish
    rule for both start methods: an object resting on the ground
    inside tolerance, not held and not in pushing contact, is left
    alone. (3) A push-method scene is served by the ground carry when
    the push approach is obstructed by the other object as observed
    now, the push contact position is beyond the effector's wall
    limit, or the other object is in contact ahead while the object
    is outside tolerance. Pedestal goals are PickPlaceTeacher
    unchanged.
  - **As implemented (`toy_wm/teachers/auto4.py`; recorded before any
    data):** the finish rule applies only when the effector is not
    push-engaged (at pushing height within 2 u and within 10 u of the
    object horizontally), so a push in progress still centres to
    0.33 × tolerance as in v2 — the first version, without that
    clause, left 48 of 144 held-out tile deliveries more than 2 u
    off-centre (v2: 7; now 6). Wall rule narrowed to truly pinned
    states (effector centre ≥ 1 u inside the object's half-width at
    the clamp; clean starts are up to 3.5 u short and push fine).
    Contact-ahead rule also requires the goal column free for a
    set-down. Added: an object not resting on the ground is carried;
    the other object is parked when it is latched by mistake or rests
    on the commanded one; an object lying on the effector is slid
    off. Checks: suite truth 216/216 and 208/208 (= v2); all 47 stuck
    frames of #7 rescued (33 by lifting; push teacher 46, carry 45);
    near-miss tile demonstrations with a lift 0 → 22 of 120; max idle
    run 0–2 steps. I looked at a sheet of the lifting demonstrations
    (`runs/r7/eyes/r7c_p2d`): deliberate push-then-lift and
    lift-from-the-wall deliveries, set down on the tile.
  - **Arm (3 seeds), TAKE3:** the TAKE recipe of #6 with every
    single-instruction tile corpus regenerated by auto4_v3 on the same
    namespaces and counts (same scenes): `v3_f4` (1,500), `v3_f4rec`
    (300), `v3_tko_s`, `v3_rtk_s` (300 each; driver = base seed s, as
    #4). Unchanged and shipped: the two-instruction corpus (its
    teacher already carries on an obstructed approach; its other
    rules are not changed here) and the pedestal near-miss corpus
    (v3 = v2 there). Fine-tune from base seed s, 20k steps, lr 5e-5
    cosine, as TAKE.
  - **Reference:** TAKE from Phase 2b (same seeds, scenes, sampler).
    Reads: the 8 censuses of #6.
  - **Bars (trained rows, paired exact McNemar, REGRESS as defined in
    this doc):** **W-i**, on the pooled single-instruction rows (F4 +
    recovery, 1,056): LEVER iff TAKE3 > TAKE at p < 0.05; REGRESS iff
    the REGRESS flag; else NULL. TAKE is 1,015 of 1,056, so at most
    41 rows are there to win. **W-ii**: no REGRESS vs TAKE on
    unperturbed F4, recovery, two-instruction, and F4 `both`.
    Descriptive, not a bar: the wedge test on TAKE3's failed tile
    episodes (TAKE: 33 failures, 11 touching the other object), and
    how many successes lifted in a push-method scene.
  - **Consequence:** v3 is adopted for the from-scratch retrain iff
    W-i LEVER and W-ii holds; the two-instruction teacher's rules are
    then aligned to it before that retrain. NULL or REGRESS → v2
    stays and v3 is deleted (house rule), the wedge class is recorded
    as open.
  - **Videos before training:** the chain stops after collection; I
    look at v3 teacher and takeover demonstrations before the
    fine-tunes start.
  - **Launch plan:** the Phase 2c box, kept up after its run (user:
    a box may stay up to an hour after a run for a fast restart):
    8 collections, 3 fine-tunes, 24 evals ≈ 55 min ≈ $1.8. Jobs:
    `artifacts/r7c_p2d_jobs.py`. R7c ≈ $39 of $60 after 2c and 2d.
- **#9 (2026-11-14): Phase 2c and 2d reads — TAKE is the adopted
  recipe; the chunk flaw is a large part of PERT's damage but not all
  of it; the v3 teacher is NULL and not adopted.**
  - **Runs:** one A100, 17:34Z–19:02Z ≈ $2.9 for both (2c: 3
    fine-tunes + 24 evals; 2d: 8 collections, 3 fine-tunes, 24 evals,
    overlapped with 2c's tail from a second clone at 51c298b sharing
    `runs/`). No job failures, 0 exploits. 2c's guard passed (step-500
    loss 0.039–0.042 vs 0.078–0.083 unmasked).
  - **2c, PERT-M with the mask in the loss (trained rows, 3 seeds):**

    | census | CTL | PERT | PERT-M | TAKE |
    |---|---|---|---|---|
    | F4 /540 | 525 | 523 | 525 | 531 |
    | recovery /516 | 469 | 460 | 474 | 484 |
    | two-instruction /864 | 801 | 621 | 746 | 802 |
    | F4 both /540 | 404 | 420 | 412 | 427 |
    | two-instr. both /864 | 310 | 378 | 423 | 335 |

    **Flaw as cause: NOT THE WHOLE CAUSE** by #6's rule (746 vs CTL
    801, +35/−90, p = 9e-7: REGRESS), though the fix recovers 125 of
    the 180 rows PERT lost (746 vs 621, p = 3e-16). P-i NULL (412 vs
    404, p = 0.54), P-ii NOT CLOSED (474 vs MARK 495, p = 0.002),
    P-iii NOT MET. **Selection (#6): TAKE**, the only adoptable arm.
    Noted for R8: PERT-M is the best arm on two instructions under
    shakes and bursts (423 vs TAKE 335, p = 2e-7).
  - **2d, TAKE3 (v3 teacher) vs TAKE:** corpora: v3_f4 1,500/1,500,
    v3_f4rec 300/300, v3_rtk 299/300 each, v3_tko 291, 286, 288 of
    300 (v2: 292 for seed 0). Near-miss tile demonstrations with a
    lift 0 → 35 of 180; seed 0 takeover sets 1 → 27 of 186 and 40 →
    66 of 168. Sheets of the lifting demonstrations looked at before
    training (`runs/r7/eyes/r7c_p2d`).

    | census (trained) | TAKE | TAKE3 | paired |
    |---|---|---|---|
    | singles pooled /1,056 | 1,015 | 1,008 | +27/−34, p = 0.44 |
    | F4 /540 | 531 | 524 | p = 0.14 |
    | recovery /516 | 484 | 484 | +22/−22 |
    | two-instruction /864 | 802 | 803 | p = 1 |
    | F4 shk / bst / both / strong | 482 / 456 / 427 / 331 | 494 / 452 / 426 / 341 | all n.s. |
    | two-instr. both /864 | 335 | 337 | p = 0.95 |

    **W-i NULL; W-ii held. v3 is not adopted; v2 stays.** Why, from
    the episodes: the policy did learn to lift in push-method scenes
    (62 episodes vs TAKE's 6) and failures ending against the other
    object fell 11 → 5, but 18 of TAKE3's 41 tile failures had lifted
    (TAKE: 5 of 33). Of the 19 lifted failures (one carry-method), 15
    had the object resting on its tile inside tolerance at some point
    and 11 lifted it two or more times: the policy picks a delivered
    object up again. The finish rule in the teacher did not transfer;
    lifting gave the policy another way to disturb a finished
    delivery. Both wedge-test teachers still rescue all 41 last
    frames.
  - **Standing after R7c Phase 2:** recipe = FILMG-J + TKO_s + RTK_s
    fine-tune (TAKE): F4 531/540, recovery 484/516 (no REGRESS vs
    MARK 495), two-instruction 802/864, never-trained 76 + 76 of 108
    and 142 of 432. Open: the "does not know it is finished" class
    (re-push / re-lift of a delivered object), the wedge class
    (TAKE: 11 of 33 tile failures), robustness under disturbance
    (427/540), never-trained pairings (R8). Median TAKE seed by
    trained rows: seed 2 (602 / 608 / 607).
  - **Code:** `toy_wm/teachers/auto4.py` and its tests are slated for
    deletion under #8's consequence; held until the user has reviewed
    the failing seeds, since a from-scratch test of v3 is the one
    variant not covered here.
  - **Budget:** Phase 2b–2d ≈ $5.7 (2b $2.8, 2c + 2d $2.9) plus the
    post-run hour on the 2c box (≤ $2). R7c ≈ $40 of $60; program ≈
    $255 of $500.
- **#10 (2026-11-14, PRE-REGISTERED before data; user's go 2026-11-14
  "Yes, try the coherent sampling then"): Phase 3 — coherent chunk
  sampling and a shorter execution length, evaluation only.**
  - **Why:** the browser scan of TAKE seed 2 (web seeds 0–79 single /
    near-miss, 0–39 two-instruction: 392/400, 364/388, 278/320; lab
    runner on the same two-instruction scenes 284/320) sorts 28 of 74
    failures as delivered-then-disturbed or still-holding. Traced
    case (seed 6, red → yellow tile): delivered at step 20 at 0.6 u,
    re-pushed from step 27 — two or three steps before the hold
    completed — 10 u past the tile into a wedge. The same model
    solves that scene under six other noise draws (28–30 steps): one
    re-plan sampled the wrong mode and 8 actions ran open-loop. Only
    10 of 42 two-instruction failures persist across three noise
    seeds.
  - **Change (commit 1196c54; both off by default, defaults bit-exact):**
    `--coherent-k K`: at each re-plan sample K chunks in one batch
    and keep the one with the smallest mean squared difference to the
    unexecuted tail of the previously chosen plan (first plan:
    candidate 0); backward coherence only, no forward contrast.
    `--exec-horizon E`: actions executed per plan (design value 8,
    fidelity diff D3).
  - **Arms (TAKE checkpoints, 3 seeds, DDIM-10):** COH (K = 8, E = 8),
    SHORT (K = 1, E = 4), COH+SHORT (K = 8, E = 4). Reference: TAKE as
    evaluated in Phase 2b (K = 1, E = 8); one default-flag re-run of
    seed 0's F4 census must match it scene for scene. Censuses:
    unperturbed F4, recovery, two-instruction, and F4 `both` (to see
    whether sticking to the previous plan costs reactivity).
  - **Bars (trained rows, paired exact McNemar vs TAKE):** **C-i**, on
    the pooled unperturbed rows (1,920; TAKE 1,817): LEVER iff the
    arm > TAKE at p < 0.05; REGRESS iff the REGRESS flag; else NULL.
    **C-ii**: no REGRESS on F4, recovery, two-instruction or F4 `both`
    individually. Descriptive: delivered-then-disturbed failures per
    arm.
  - **Consequence:** the arm that is LEVER with C-ii held and the
    highest pooled score (ties: COH, then SHORT, then COH+SHORT)
    becomes the deploy setting in the lab and the web twin; none →
    the deploy setting is unchanged. No retraining either way.
  - **Launch plan:** one fresh A100, 37 evals, ≈ 50–60 min ≈ $2.
    Jobs: `artifacts/r7c_p3_jobs.py`. R7c ≈ $42 of $60 after it.
  - **For R8 (user, 2026-11-14):** R8 owns the definition of done —
    no done-detection is added to the low-level policy or teacher
    here. Also for the R8 design: the push teacher's stop radius
    (1 u) is one pixel at this scale (64 u across 64 px), so its
    done-versus-nudge cue is about one pixel column; the user
    proposes smaller shapes or a bigger scene. That is a
    world-constants change (amendment, world_version bump, web twin)
    and belongs with R8's from-scratch retrain.
- **#11 (2026-11-14): Phase 3 read — no sampler arm qualifies; the
  deploy setting is unchanged (one sample, execute 8).**
  - **Run:** one A100, 37 evals, 21:05–22:00Z, 0 failed jobs, 0
    exploits. The default-flag re-run of seed 0's F4 census matches
    TAKE's stored census on 216 of 216 scenes. Read:
    `artifacts/r7c_p3_read.py` → `artifacts/r7c_p3.json`.
  - **Table (trained rows, 3 seeds; never-trained after the bar):**

    | census | TAKE | COH (K 8, E 8) | SHORT (K 1, E 4) | COH+SHORT (K 8, E 4) |
    |---|---|---|---|---|
    | F4 /540 | 531 \| 76 | 528 \| 74 | 517 \| 68 | 524 \| 73 |
    | recovery /516 | 484 \| 76 | 481 \| 68 | 482 \| 65 | 476 \| 73 |
    | two-instruction /864 | 802 \| 142 | 807 \| 143 | 784 \| 115 | 807 \| 132 |
    | pooled unperturbed /1,920 | 1,817 | 1,816 | 1,783 | 1,807 |
    | F4 `both` /540 | 427 \| 67 | 403 \| 57 | 402 \| 54 | 419 \| 54 |

  - **Bars:** COH — **C-i NULL** (1,816 vs 1,817, +58/−59, p = 1.0);
    **C-ii REGRESS** on F4 `both` (403 vs 427, +53/−77, p = 0.043).
    SHORT — **C-i REGRESS** (1,783 vs 1,817, p = 0.008); C-ii REGRESS
    on F4 (517 vs 531, p = 0.009) and F4 `both` (402 vs 427,
    p = 0.044). COH+SHORT — **C-i NULL** (1,807 vs 1,817, p = 0.44);
    C-ii held. **Selected: none.**
  - **Descriptive (`artifacts/r7c_p3_disturbed.py`):** failed trained
    episodes where a commanded delivery met the tracker's per-step
    test (inside tolerance and settled) at some step and not at the
    last one, pooled unperturbed: TAKE 17 of 103, COH 21 of 104, SHORT
    28 of 137, COH+SHORT 26 of 113; on F4 `both`: 16 of 113, 30 of
    137, 21 of 138, 23 of 121. The class the arms were aimed at did
    not shrink under any of them.
  - **Reading:** about 60 scenes flip each way between TAKE and COH,
    so the per-scene outcome is sensitive to the draw, but choosing
    the draw closest to the previous plan does not move the total; it
    makes the policy slower to react to a disturbance (eyes,
    `runs/r7/eyes/r7c_p3`: a disturbed episode in which the effector
    holds the block in the air to the time limit). Re-planning every
    4 steps is worse outright: the model was trained to commit to 8
    of 16. The re-push of a delivered object is therefore not a
    plan-switching artefact that inference-time selection removes;
    the wrong mode is in the model's distribution at that
    observation. That leaves it with R8 (definition of done, and the
    1 px stop cue), as the user directed.
  - **Code:** `--coherent-k` and `--exec-horizon` stay as evaluation
    flags with their defaults (1, 8); nothing changes in the web twin.
  - **Budget:** Phase 3 ≈ $1.4 (box up 21:00–22:05Z, terminated).
    R7c ≈ $41 of $60; program ≈ $257 of $500.
