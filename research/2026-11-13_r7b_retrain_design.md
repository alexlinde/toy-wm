# R7b — from-scratch retrain with recovery starts (design + pre-registration)

2026-11-13. User gate: "let's do the from-scratch retrain" (after R7
amendments #9–#14). This rung rebuilds the R7 stack from scratch with
the two things R7's reads added, in gated phases as R7 did:

1. **Recovery starts in the demonstration corpus** (R7 #12–#14: LEVER).
2. **A reduced edit strength at deploy** (R7 #9: exploratory, confirmed
   here on new checkpoints or dropped).

Parent record: `2026-11-10_r7_design.md` (amendments #1–#14). Nothing
here changes physics, suites, or the R7 reads.

## 1. What R7 established (inputs to this design)

| policy (heldout, 3 seeds pooled) | F1 /108 | F2 /108 | F3 /108 | F4 /648 | TF1 | TF2 | critic at deploy |
|---|---|---|---|---|---|---|---|
| B\*4b (from scratch, 156k) | 104 | 72 | 96 | 597 | — | — | no |
| base⁺ (B\*4b + TF bootstrap) | 101 | 63 | 94 | 574 | 0 | 2 | no |
| RL full (β 0.1) | 103 | 96 | 99 | 509 | 7 | 28 | yes |
| RL, edit scale 0.5 (exploratory) | 105 | 94 | 105 | 567 | 12 | 23 | yes |
| D¹ (distilled from RL full) | 102 | 81 | 88 | 573 | 12 | 16 | no |
| REC (base⁺ + 300 F4 recovery demos, BC) | 103 | 87 | 105 | 598 | — | — | no |

- B\*4b row: `artifacts/r7_p1b.json` (R7 #5).
- **The R7 2a bootstrap step cost the base** (R7 #15, found while
  writing this design): base⁺ vs B\*4b on heldout is F2 63 vs 72
  (REGRESS by the 5% rule) and F4 574 vs 597 (p = 0.002, REGRESS). The
  2a gate read 72 dev scenes and passed. Every R7 "vs base⁺" comparison
  is therefore against a degraded reference.
  - CTL (base⁺ + 20k BC steps, no new data) is back at B\*4b's level
    (104 / 74 / 100 / 589): its "trend up" in #14 was repair, not
    under-training.
  - REC vs B\*4b: F2 87 vs 72 (p = 0.014), F3 105 vs 96 (p = 0.004),
    F1 103 vs 104, **F4 598 vs 597 (flat)**. Against the from-scratch
    reference the recovery demos lift F2 and F3 and the near-miss
    starts, not F4's ordinary heldout score.
- Base selection below is against B\*4b, the from-scratch reference.

## 2. The remaining failures (census of REC, the best critic-free policy)

Recorded evals only (`runs/r7/rec`), 3 seeds.

- **F4 heldout, 50 failures of 648.**
  - **35 are the held-out combination** (o1_tile_b: 73/108; trained
    cells 525/540 = 0.97). In 17 of the 35 the WRONG object is moved;
    16 reach the true goal at some point and do not stay. This is
    instruction-binding generalisation, not recovery, and no lever in
    this rung addresses it. It stays held out here (every R4–R7 read
    depends on it); whether the team demo trains on all six cells is a
    separate choice.
  - Trained cells: 12 uncorrected near-misses (3–6 u), 3 other.
- **F2 heldout, 21 failures of 108:** C3 (endgame) 14, C1 4, C2 3.
  RL full leaves C3 at 7. F2 got no recovery demos in #13/#14; R3's
  `recovery2` generator (one object done, the other 3–8 u short) makes
  exactly the C3 state.
- **Near-miss starts, 492 unrecovered of 1,800:**
  - **Never touches the object: 239** (ped-on 111, ped-beside 24, tile
    104). The policy treats the scene as finished.
    - Tile: a boundary effect. Never-touched share by start offset:
      3–4 u 0.27, 4–5 u 0.10, 5–6 u 0.02, > 6 u 0.00.
    - Pedestal-on: no such gradient (0.21–0.51, worst at 7–8.5 u); the
      corpus has only 59 pedestal-on demos.
  - Tries and leaves it 3–6 u off again: 82 (70 tile). Tries and leaves
    it far: 84.
  - Still working at t_max: 81. Successes from pedestal starts have p90
    T = 113 of 150.
- **RL-side facts carried from R7 #9/#11:** the edit actor's steady
  motion bias costs F4 at full strength; the critic values a stalled
  near-miss at ~0.60 (t_max is bootstrapped, never a zero target); TF
  acquisition took off on one seed of three and the TF foothold
  successes were never in the replay buffer.

**What this rung does about each:**

| remaining failure | in this rung | how |
|---|---|---|
| near-miss never noticed / not corrected (F4) | yes | F4 recovery corpus in the base (Phase 1) |
| F2 endgame (C3) | yes, as a selected arm | F2 recovery corpus (R2 vs R1) |
| edit damage on F4 | yes | deploy edit scale 0.5 as the primary rule (Phase 2) |
| distil loses half the F2 gain | yes | distil from the scale-0.5 policy over a recovery-capable base (Phase 3) |
| held-out combination | no | recorded; a binding question for R8 |
| critic blind to stalls; TF demos in buffer | Phase-2 candidates | decided by amendment at the Phase-1 read |
| pedestal-on coverage, boundary oversampling | not yet | reported per-mode; a corpus-mix follow-up if G2 is short |

## 3. Phase 1 — bases from scratch (pre-registered here)

- **Corpora** (all teacher, action noise 0, marker F4):
  - F1 `r3_corpus_push` 200, F2 `r3_corpus_push2` 200, F3
    `r3_corpus_pick` 200, F4 `r4_corpus_marker_xl` 1,500 (the B\*4b set).
  - **F4 recovery** `r7_corpus_f4rec`: 300 demos, 5 trained cells
    (R7 #13; 12,856 frames).
  - **F2 recovery** `r7_corpus_f2rec`: 102 `teacher:push2_color` demos
    from `recovery2` starts, bands A/B/C × 34, namespace
    `r7rec/corpus_f2`, 102/102 successes, 4,070 frames, zero overlap
    with any suite. Eyes on `runs/r7/eyes/rec_f2_corpus`: genuine.
- **Arms, 3 seeds each, the B\*4b recipe** (dp, ssm_aux, lr 1e-4, batch
  64, warmup 500, horizon 16), recovery corpora as `--train-only-demos`
  (no val carve-out), steps scaled by frames so per-family exposure
  matches B\*4b (124,404 frames at 156k steps):
  - **R1** = B\*4b corpora + F4 recovery. 137,260 frames → **172,000 steps**.
  - **R2** = R1 + F2 recovery. 141,330 frames → **177,000 steps**.
- **Reads** (DDIM-10, final checkpoint, exploit-excluded, paired exact
  McNemar pooled over seeds; reference = B\*4b's recorded evals):
  - Heldout F1, F2, F3, F4 (the Q-g suites).
  - **`suite_f4_recovery_marker_v1`** (new committed census: 36 scenes
    × 6 instructions of `recovery_scene4` starts, infeasible pairs
    skipped). B\*4b is evaluated on it too (eval-only) as the reference.
- **Rules:**
  - **G1 (no cost):** no REGRESS (R6 rule) vs B\*4b on F1–F4 heldout.
  - **G2 (the lever, from scratch):** recovery suite > B\*4b with
    p < 0.05, and pedestal-on rows ≥ 0.50 pooled.
  - **Selection:** R2 iff R2 > R1 on F2 heldout with p < 0.05 and no
    REGRESS of R2 vs R1 on F1, F3, F4 and the recovery suite; otherwise
    R1 (the simpler corpus). The selected arm must pass G1.
  - G1 fails for the selected arm → stop and report. G2 failing does not
    stop the rung; it is reported (the from-scratch lever is then
    weaker than the fine-tune in #14).
  - Reported, not gating: F2 taxonomy; per-mode recovery; the held-out
    cell; the #11 near-miss census on F4 heldout episodes.

## 4. Phases 2–3 (sketch; each pre-registered by amendment at the gate before it)

- **2a** TF footholds WITHOUT changing the base: R7's bootstrap BC
  bought no measurable TF rate (dev TF p0 stayed ~1%, R7 #7) and cost
  F2/F4 (R7 #15). Default for this rung: collect the foothold successes
  as R7 2a did and put them in the RL demo buffer only. A BC'd base⁺ is
  used only if an amendment argues for it, and then it is gated on the
  heldout suites, not on 72 dev scenes.
- **2b** joint RL, R7 2b settings unless amended at the Phase-1 read
  (candidates: recovery corpora and TF footholds in the demo buffer;
  t_max as a zero target). **Deploy read at edit scale 0.5 is primary;
  scale 1.0 and select-only are reported.** This is the pre-registered
  confirmation R7 #9 asked for.
- **3** distil from the scale-0.5 policy; Q-d as R7.
- Demo candidate: the best critic-free policy that passes Q-d; else the
  RL policy at scale 0.5.

## 5. Budget

Lambda 1×A100 @ $1.99/h. Phase 1 ≈ 2.5 box-h (6 trainings concurrent +
evals) ≈ $5. Phases 2–3 ≈ 8–10 box-h ≈ $16–20. **R7b line: $30**, with
a check at each gate. Program ≈ $195 of $500 before this rung. Boxes
idle > 1 h are torn down; chains run box-side.

## Amendment log

- **#1 (2026-11-13, PRE-REGISTERED before arm R3 trains; user
  directive).** "Make all the changes we can now given the evidence and
  include [them] for this retrain, even though we usually make one
  change at a time ... if we regress for some reason we can go back and
  sequence." The retrain recipe becomes a BUNDLE; R1/R2 (training now)
  stay as the sequenced fallback and as attribution evidence.
  - **New evidence behind the extra changes (probes, no training):**
    - The push teacher's own finished states sit at the tolerance edge
      (tol 3.0 u): final |offset| F4 tile demos median 1.73 (40% beyond
      2 u), F2 demos median 2.51 (83% beyond 2 u), pedestal 0.00. A
      near-miss at 3.3 u is under one pixel from a demonstrated
      "finished" state; REC's unnoticed tile near-misses are 0.27 of
      starts at 3–4 u and 0.00 beyond 6 u (§2).
    - **Teachers v2** (commit 8eca927;
      `teacher:push_v2`, `push2_color_v2`, `auto4_v2`): push stop radius
      0.33 tol (v1 0.8); the F2 teacher re-opens a parked target beyond
      0.6 tol (v1 1.0). v1 names are bit-identical to the previous code
      (62/62 episodes compared). v2 probes: F1 36/36, F2 36/36, F4
      heldout 216/216, F4 recovery suite 208/208, F2 recovery starts
      60/60; final offsets F1 1.68 → 0.54, F2 2.37 → 1.33, F4 tiles
      1.73 → 0.58; episodes 5–18 steps longer. Residual: ~5–10% of F4
      tile demos still end beyond 2 u (max ≈ 3.0), unexamined (carried
      or jammed cases keep v1 logic).
    - Side note: current code does not reproduce the stored R3 push
      corpora bit-for-bit (0/15; XL 15/20). That predates this rung
      (teacher/world changes since August) and affects nothing here:
      R3 uses freshly generated corpora.
  - **Arm R3 = "ALL"** (3 seeds, same recipe as R1/R2). Corpora, all
    v2 teachers, action noise 0, same scene namespaces as the originals:

    | corpus | demos | frames | teacher final offset (median) |
    |---|---|---|---|
    | F1 `r7b_corpus_push` | 200 | 18,019 | 0.58 |
    | F2 `r7b_corpus_push2` | 200 | 21,325 | 1.33 |
    | F3 `r3_corpus_pick` (unchanged) | 200 | 12,048 | — |
    | F4 `r7b_corpus_marker_xl` | 1,500 | 82,646 | tiles 0.56 |
    | F4 recovery `r7b_corpus_f4rec` (5 trained cells) | 300 | 13,948 | — |
    | F4 pedestal recovery `r7b_corpus_f4rec_ped` (`r7rec/corpus_ped`) | 280 | 12,337 | — |
    | F2 recovery `r7b_corpus_f2rec` | 102 | 4,519 | — |

    - 100% teacher success in every corpus; zero scene-hash overlap
      with any suite. Pedestal-on recovery demos: 59 + 142 = **201**
      (pedestal-beside 199, tile 180). Eyes on `runs/r7/eyes/r7b_corpus_*`:
      genuine.
    - 164,842 frames → **207,000 steps** (exposure-matched to B\*4b).
      Recovery corpora as `--train-only-demos`.
  - **Rules for R3:**
    - **G1:** no REGRESS vs B\*4b on F1–F4 heldout. If it passes, **R3
      is the base for Phase 2** (the directive; no superiority test
      against R1/R2 is required).
    - If R3 fails G1: fall back to the §3 selection between R1 and R2,
      and sequence the remaining changes from there.
    - G2 (recovery suite vs B\*4b, pedestal-on ≥ 0.50) is read for R3
      as for the others; reported, not gating.
    - Reported: R3 vs R1 vs R2 on every read (the bundle is confounded
      by design: teacher + pedestal demos + F2 recovery); the
      never-touched share on the recovery suite; the student's own
      final-offset distribution (does it inherit the tighter stop);
      the held-out cell; F2 taxonomy.
  - **Phase 2 bundle (built and tested now; final pre-registration at
    the Phase-1 gate):** opt-in RL options, defaults bit-identical
    (238 tests pass):
    - `--deploy-edit-scale 0.5`: stored in the checkpoint, applied by
      the deployed policy only (`rl:PATH@S` overrides for the scale-1.0
      and select-only reads).
    - `--timeout-terminal 1`: a t_max cutoff is stored as a terminal
      failure (r = 0), online and for failed prior episodes.
    - `--recovery-frac 0.25`: that share of F4 and F2 RL episodes start
      from near-miss scenes.
    - Demo buffer: the v2 corpora + the recovery corpora + the TF
      foothold successes (collected with the selected base; no BC).
    - Everything else as R7 2b (β 0.1, 2.5M steps, same mixture).
  - **Held-out combination:** unchanged (stays held out).
  - **Budget:** R3 adds ≈ 1.5 box-h (≈ $3). R7b line raised $30 → $35.
- **#2 (2026-11-13): Phase 1 read — R3 (the bundle) is the base — and
  the Phase 2 pre-registration** (`artifacts/r7b_p1.json`; eyes on
  `runs/r7/eyes/r7b_p1`). 9 trainings, 0 job failures, 0 exploits in
  every cell.
  - **Heldout, pooled over 3 seeds, paired vs B\*4b:**

    | arm | F1 /108 | F2 /108 | F3 /108 | F4 /648 | recovery suite /624 |
    |---|---|---|---|---|---|
    | B\*4b (reference) | 104 | 72 | 96 | 597 | 330 |
    | R1 (+ F4 recovery) | 106 | 70 | 105 | 601 | 539 |
    | R2 (+ F2 recovery) | 107 | 86 | 100 | 604 | 519 |
    | **R3 (bundle, v2 teachers)** | **106** | **105** | **101** | **605** | **570** |

    - R3 vs B\*4b: F2 +33 (p ≈ 1e-8); F1, F3, F4 n.s. up; recovery
      suite p ≈ 3e-56. Per seed R3: F2 35 / 34 / 36, F4 186 / 211 / 208,
      recovery 180 / 196 / 194 of 208.
    - **G1 passes for all three arms; G2 passes for all three.** By
      amendment #1, **R3 is the Phase-2 base.** (The sequenced fallback
      would have selected R2: R2 > R1 on F2, +27 / −11, p = 0.014, no
      REGRESS.)
  - **Attribution from the sequenced arms (confounded for R3 by
    design, but the steps are visible):**
    - F4 recovery demos (R1): the recovery suite 330 → 539; F2
      unchanged (70).
    - F2 recovery demos (R2 vs R1): F2 70 → 86.
    - Tighter teachers + pedestal demos (R3 vs R2): F2 86 → 105
      (+21 / −2), recovery suite 519 → 570 (+79 / −28).
  - **The F2 endgame class is gone in R3:** taxonomy C1 / C2 / C3 =
    2 / 1 / **0** (B\*4b 7 / 4 / 25; R7's RL-with-critic left C3 at 7).
    R3 is a critic-free policy at 105/108 on F2; R7's RL reached 96.
  - **The student inherits the tighter stop** (median final |offset| on
    its own successes; share beyond 2 u): F1 0.58 (0.01) vs B\*4b 1.97
    (0.48); F2 1.40 (0.18) vs 2.39 (0.78); F4 tiles 0.63 (0.08) vs 1.60
    (0.34). R1/R2, on v1 corpora, stay at B\*4b's offsets.
  - **Recovery suite by start (R3; B\*4b in brackets):** pedestal-on
    106/108 (7), pedestal-beside 82/84 (50), tile 382/432 (273).
    Never-touched starts: 18 of 624 (218). With 201 pedestal-on demos
    the pedestal gap of #14 (0.53) is closed.
  - **Not improved: the held-out combination.** R3 68/108 vs B\*4b 75
    (+21 / −28, p = 0.39); trained cells 537/540. Seed 0 is the weak
    seed (F4 186). As planned, nothing here addresses binding.
  - **Phase 2 (final pre-registration; components as amendment #1):**
    - **2a footholds:** R3 rolled out on TF1 and TF2, 3,000 episodes per
      family per seed, keep-all, exploit-audited (R7 2a's collection,
      same `rl7boot` namespaces). No BC: the kept successes go to the RL
      demo buffer only.
    - **2b joint RL over frozen R3** (per seed): R7 2b settings (β 0.1,
      REDQ 10 heads, 32 draws, UTD 20, update-every 25, 2.5M env steps,
      mixture F2 0.25 / F4 0.20 / F1 0.075 / F3 0.075 / TF1 0.20 / TF2
      0.20) plus `--deploy-edit-scale 0.5 --timeout-terminal 1
      --recovery-frac 0.25`; demo buffer = v2 corpora F1–F4 + the three
      recovery corpora (first 200 episodes each) + all TF footholds.
    - **Reads** (heldout F1–F4, TF1, TF2 and the recovery suite; paired
      vs R3 on identical scenes; DDIM-10; exploit-excluded):
      - **Primary deploy rule: edit scale 0.5** (the checkpoint's own
        setting). Scale 1.0 and select-only (scale 0) are reported on
        every suite.
      - **Q-g′(a) no cost:** no REGRESS vs R3 on F1, F2, F3, F4 and the
        recovery suite. (F2 has 3 failures left; a closure bar is
        meaningless there.)
      - **Q-g′(b) teacher-free acquisition:** per TF family, R7's rule
        (ACQUIRED: pooled p < 0.05 vs R3 and ≥ 4/36 on ≥ 2 of 3 seeds;
        PARTIAL: p < 0.05 on < 2 seeds; else NOT_ACQUIRED).
      - **RL earns its place** iff Q-g′(a) holds and at least one TF
        family is ACQUIRED. PARTIAL-only is reported as "not yet".
    - **K2′ (before Phase 3):** if Q-g′(a) fails at all three deploy
      rules, RL is not adopted, Phase 3 is not run, and the demo
      candidate is R3 alone.
    - **Phase 3** (if K2′ does not fire): distil from the deployed
      policy as R7 3a, init = R3; Q-d′ = no REGRESS vs R3 on F1–F4 and
      the recovery suite, and ≥ 0.75 retention on every ACQUIRED TF
      family.
  - **Budget:** Phase 1 ran ≈ 2.4 box-h on box 1 and ≈ 1.6 on box 2
    (≈ $8). R7b ≈ $8 of its $35 line; program ≈ $204 of $500.
- **#3 (2026-11-13): Phase 2 read — RL does not earn its place; the
  demo candidate is R3 alone; Phase 3 not run**
  (`artifacts/r7b_p2.json`, read script `artifacts/r7b_p2_read.py`;
  eyes on `runs/r7/eyes/r7b_p2`). 3 RL runs of 2.5M env steps, 69 eval
  jobs, 0 job failures, 0 exploits in every cell.
  - **Footholds (2a):** R3 solved TF1 43 / 65 / 106 and TF2 10 / 23 /
    12 of 3,000 per seed (R7's base: TF1 19–45). All went to the demo
    buffer, no BC.
  - **Heldout, pooled over 3 seeds, paired vs R3 (+arm-only / −ref-only,
    exact McNemar p):**

    | deploy rule | F1 /108 | F2 /108 | F3 /108 | F4 /648 | recovery /624 | TF1 /108 | TF2 /108 |
    |---|---|---|---|---|---|---|---|
    | R3 (reference) | 106 | 105 | 101 | 605 | 570 | 3 | 0 |
    | edit 0.5 (primary) | 107 | 107 | 106 (+7/−2, 0.18) | **589** (+11/−27, 0.014) | **547** (+26/−49, 0.011) | 8 (+6/−1, 0.125) | 1 |
    | edit 1.0 | 107 | 105 | 104 | **563** (+15/−57, <0.001) | **535** (+24/−59, <0.001) | 8 (0.125) | 1 |
    | select-only | 106 | 106 | 107 (+6/−0, 0.031) | 609 (+17/−13, 0.59) | 563 (+21/−28, 0.39) | 8 (+5/−0, 0.062) | 2 |

  - **Q-g′(a) no cost:** FAIL at the primary rule (REGRESS on F4 and on
    the recovery suite) and at edit 1.0; PASS at select-only.
  - **Q-g′(b) teacher-free acquisition:** NOT_ACQUIRED for TF1 and TF2
    at every rule. Per seed TF1 is 2 / 4 / 2 (primary) and 1 / 4 / 3
    (select-only) of 36; only seed 1 reaches 4/36. Online, RL solved
    TF1 on 6.5–7.5% and TF2 on 0.3–2.8% of training episodes; that did
    not transfer to heldout scenes.
  - **Verdict: RL does not earn its place** under any deploy rule (no
    TF family ACQUIRED). K2′ does not fire, because select-only passes
    (a). **Phase 3 is nevertheless not run** (judgment at the gate,
    recorded as such): Phase 3 exists to distil an adopted RL policy,
    Q-d′'s retention bar is defined only on ACQUIRED families and there
    are none, and the one favourable cell (select-only F3, p = 0.031,
    one of seven uncorrected) is not worth a distillation whose R7
    predecessor failed Q-d. **Demo candidate = R3 alone.**
  - **What the bundle's RL options did:** halving the deploy edit scale
    halves the damage but does not remove it (F4 losses 57 → 27,
    recovery 59 → 49), and the loss is on trained cells (523/540 vs
    537/540), as in R7 #9. Select-only is cost-free and slightly
    faster (median steps to success F2 87 vs 110) but adds nothing
    significant. `--timeout-terminal` and `--recovery-frac` did not
    make the edit actor safe.
  - **Stall diagnostic (exploratory, not pre-registered;
    `artifacts/r7b_p2_stall.json`, script `r7b_p2_stall.py`; failed F4
    + recovery-suite episodes, 3 seeds):**

    | | R3 | select-only | edit 0.5 | edit 1.0 |
    |---|---|---|---|---|
    | failed episodes | 97 | 100 | 136 | 174 |
    | gripper idle in last 50 steps (< 10 u path) | 1 | 3 | 1 | 0 |
    | median gripper path / net displacement, last 50 steps (u) | 43 / 3.8 | 50 / 4.1 | 57 / 5.1 | 62 / 5.2 |
    | median height above target / sideways distance (u) | 5.0 / 8.2 | 7.6 / 8.0 | 8.7 / 7.3 | 7.9 / 7.1 |
    | median target-to-goal distance at the end (u) | 6.0 | 6.0 | 5.5 | 5.2 |
    | gripper closed on nothing for most of the last 50 steps | 31 | 32 | 47 | 60 |
    | share of direction reversals on the first step of a replan (chance 0.125) | 0.35 | 0.34 | 0.34 | 0.34 |

    The "stall" is not a frozen policy: the gripper keeps moving but
    nets nothing, hovers above and beside a target that sits a few
    units from its goal, and changes direction preferentially when a
    new 8-step plan starts. Roughly a third of failures end with the
    gripper closed on nothing, a state no demonstration contains (the
    teachers never close on empty air). The signature is the same in
    R3's own failures; the edit actor raises the entry rate and offers
    no exit, because the critic can only choose among base draws plus
    small edits and the base proposes more hovering from there.
  - **Eyes:** RL-only F4 wins are ordinary carries and pushes. RL-only
    losses are the hover above (closed-empty or open), a few
    wrong-object moves. TF1 failures: the gripper waits beside an
    object or carries one to the pedestal and holds it there.
  - **Proposed next step (NOT pre-registered; awaits the user):**
    mid-episode recovery demonstrations — perturb the teacher's
    execution in short bursts (including a premature close or release),
    label with the teacher's clean action — then a fine-tune test of
    the #13/#14 form on R3. The existing `--action-noise` path records
    the noisy action as the label, perturbs motion only and is i.i.d.
    per step, so it needs a new collector mode. Second, more
    speculative: commitment across replans.
  - **Budget:** box 1 ran 00:24–06:06Z and box 2 01:09–04:57Z, ≈ 9.5
    box-h ≈ $19. R7b ≈ $19 of its $35 line; program ≈ $215 of $500.
    Both boxes terminated; all outputs pulled with matching file
    counts.
- **#4 (2026-11-13, PRE-REGISTERED before any perturbed corpus is
  trained on; launch awaits the user's go): mid-episode recovery
  demonstrations — shake, action bursts, takeover.**
  - **Correction to #3's stall diagnostic:** 73 of R3's 97 F4 +
    recovery-suite failures are on the never-trained pairing
    (o1 → tile_b: F4 40/108, recovery 33/108 failed); on trained
    pairings R3 fails 3/540 and 21/516. The hover in R3's own failures
    is therefore mostly an untrained instruction, not a missing
    recovery. The RL-added failures are on trained pairings (edit 0.5:
    17/540 and 37/516), so that part of #3 stands. The unperturbed
    suites leave this lever almost no headroom; the perturbed censuses
    below do.
  - **Collector (commit 9c5b1d6):** `--shake-*` (velocity impulses on
    free bodies, physics resolves; user's suggestion), `--perturb-*`
    (bursts on the executed action incl. grip flips, clean labels),
    `--takeover-*` (a driver acts t* ~ U[lo, hi] steps, the teacher
    finishes; only the teacher's segment is saved).
  - **Local checks before this registration (CPU; F4 marker):**
    teacher auto4_v2 240/240 unperturbed, 239 shake, 236 bursts, 235
    both. R3 seed 2, heldout F4 trained cells (of 180): 179
    unperturbed, 157 shake, 136 bursts, 132 both. Takeover with R3
    seed 2 as driver: teacher finishes 28/30. Perturbation strengths
    were first guesses and are frozen here as the census definition.
  - **Corpora (teacher auto4_v2, F4 marker, the five trained cells,
    300 episodes each):** SHK (shake 3 × 16 u/s, window 60), BST
    (bursts 2 × 4 steps, motion 0.8, grip-flip 0.3, window 60), TKO_s
    (driver = R3 seed s under SHK + BST, t* ~ U[20, 100]). Namespaces
    `r7bpert/*`, disjoint from every suite.
  - **Arms (3 seeds each, fine-tune from R3 seed s, 20k steps, lr
    5e-5 cosine, as #13):** PERT = R3's corpus + SHK + BST + TKO_s;
    CTL = R3's corpus alone.
  - **Reads (DDIM-10, exploit-excluded, paired on identical scenes
    and identical perturbation schedules):**
    - Perturbed censuses on heldout F4 (648): `shk`, `bst`, `both`,
      and report-only `strong` (shake 5 × 20, bursts 3 × 6 at 1.0,
      grip-flip 0.5, window 80 — outside the training strengths).
      Report-only: `both` on heldout F1, F2, F3 (no perturbed demos
      exist for those families). R3 itself on all of these.
    - Unperturbed heldout F1–F4 and the recovery suite.
  - **Bars:**
    - **Primary (trained cells of the `both` census, 540 pooled):**
      LEVER iff PERT beats CTL at p < 0.05 and recovers at least half
      of CTL's perturbation loss, i.e. PERT_both − CTL_both ≥ 0.5 ×
      (CTL_unperturbed − CTL_both) on the same cells. PARTIAL iff
      p < 0.05 but less than half. NULL otherwise.
    - **No cost:** no REGRESS of PERT vs CTL on unperturbed F1, F2,
      F3, F4 and the recovery suite.
    - Reported, no bar: the never-trained pairing; `strong`;
      per-kind censuses; F1–F3 transfer; closed-on-nothing stall
      counts.
  - **Consequence:** LEVER with no cost → perturbed corpora join the
    demo recipe and the R8 corpus design (a from-scratch retrain with
    them is the user's decision). NULL → recorded; the stall is then
    not a coverage problem at these strengths.
  - **Budget:** one A100, 5 collections + 6 fine-tunes + 93 evals,
    projected 1.5–2 box-h ≈ $3–4 (R7b ≈ $19 of $35 so far). Jobs:
    `artifacts/r7b_pert_jobs.py`.
- **#5 (2026-11-13): #4 is not launched on R3; R7b closes here.** User
  direction: settle the instruction interface first, retrain without
  the visual marker, then run the perturbation test on that base, then
  R8. #4's design moves to `2026-11-13_r7c_instruction_design.md`
  Phase 2. R7b's outcome stands: demo candidate R3 (imitation only);
  RL not adopted (#3). Spend: ≈ $19 of $35.
