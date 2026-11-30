# RESULTS — headline numbers per rung
(created at R0 close, 2026-08-20, per SPEC §6)

## R8 — 128 px world, wider instruction space, a language layer that owns "done" — **CLOSED: THE FROM-SCRATCH RETRAIN MEETS EVERY BAR EXCEPT W-iii; RECIPE OF RECORD = BASE STAGE (SEPARATE OBJECT / DESTINATION FiLM, PER-FRAME POSITION LABELS, GROUNDING CO-TRAINING) + TAKEOVER FINE-TUNE, KEPT BY USER DECISION AGAINST W-iii'S RULE; THE RETRAINED PAIR IS LIVE** (2026-11-17)

**Records:**
- Design: research/2026-11-14_r8_design.md (amendments #1–#44; #43
  is the Phase 4 read, #44 the user's decision and the close).
- Reads in `research/artifacts/`: `r8_res_{base,take}.json`,
  `r8_wide_{base,take}.json`, `r8_lang_test.json`, `r8_p3_read.json`,
  `r8_bind_read.json`, `r8_gnd_read.json`, `r8_gnd3_read.json`,
  `r8_p4_{base,take,sys,pick,lang_test,pert_cmp}.json` (read and job
  scripts beside them; Phase 4 chain `p4_all.sh`, `p4_seed.sh`).
- Shipped: policy `p4_take_s0` (1,906,396 parameters) + language
  layer `p4_lang_s0` (5,237,040), live at https://toy-wm.alexlinde.com
  with the write-up at `/model`.
- Archive (2026-11-17, bucket `gs://toy-wm-artifacts/toy-wm/datasets/`;
  each staged by hardlink copy, pushed and verified into a fresh dir):
  - `toywm_r7:v0` (runs/r7, r7_corpus_*; 6.15 GB) **verified
    59,155/59,155 files**, manifest sha256 `e92940f2…`.
  - `toywm_r7b:v0` (runs/r7b, r7b_corpus_*; 4.60 GB) **verified
    32,300/32,300 files**, manifest sha256 `27aafc34…`.
  - `toywm_r7c:v0` (runs/r7c, r7c_corpus_f4x2; 3.63 GB) **verified
    89,345/89,345 files**, manifest sha256 `58968fe1…`.
  - `toywm_r8:v0` (runs/r8, r8_*, bind, r8p4; 4.39 GB) **verified
    94,318/94,318 files**, manifest sha256 `3d7c18c0…`.
  - Not uploaded: 3,599 symlinks in runs/r7 and runs/r7b that point
    at box paths and dangle on the VM (the archive tool refuses
    symlinks). Each dataset lists its links and targets in
    `SYMLINKS.tsv` (3,340 and 259 lines). The R8 episode sheets under
    `runs/r7/eyes/r8_*` are in `toywm_r7`.

**World and interface (user decisions, 2026-11-14/15).**
- World version 5: 128 px render (2 px per unit); an instruction is
  finished when the object rests within 5 u of its destination for
  10 steps.
- Two objects per scene from four colours; two tiles from four
  colours, plus the pedestal. 20 object → destination pairings: 16
  demonstrated, 4 never demonstrated (green → magenta, red → cyan,
  pink → yellow, blue → pedestal).
- The policy takes ONE instruction. The language layer reads the
  typed sentence, grounds it, splits two-instruction sentences,
  answers questions about the scene and declares done (two
  consecutive yes answers, asked every 8 steps).

**RES (128 px against 64 px; R7c world and recipe; 3 seeds; 1,920
paired trained rows).**
- Base stage 1,819 vs 1,819: NULL.
- With the takeover fine-tune 1,842 vs 1,817 (p = 0.037): LEVER, a
  small one; no REGRESS on any suite. 128 px adopted.
- H-contact NOT SUPPORTED: stalls among failed rows 45 vs 76 (bar
  ≤ 38). Resolution alone does not remove the stall class.

**WIDE (first full run in the wider space; 3 seeds; #18, #20).**
- W-i MET: trained 2,546 / 2,550, near-miss starts 519 / 522.
- W-iii KEEP at that point: fine-tune vs base 3,065 vs 3,038 of
  3,072 (p = 3.5e-6).
- W-ii NOT SUPPORTED: never-demonstrated 507 / 690. The three tile
  pairings 386 / 387; blue → pedestal 121 / 303.

**Language layer and whole system, first pass (#22).**
- System bars S-i to S-iv MET: 3,062 vs 3,066 of 3,072 for direct
  instruction ids; false done 4, missed done 0; wrong pair 0; two
  instructions in one sentence 739 / 816.
- Two of three language seeds missed two "done" sub-bars (false yes
  beyond 7 u: 61 of 2,321 on seed 0, bar ≤ 23; delivered with the
  effector still on the object: 722 and 724 of 764, bar 726).

**Blue → pedestal pilots (base stage, 3 seeds; #31, #35, #40).**

| arm | blue → pedestal /303 | trained /3,072 | verdict |
|---|---|---|---|
| control: one joint FiLM generator | 126 | 3,038 | — |
| F: separate object and destination generators, added | 275 | 3,038 | adopted |
| GND: F + grounding co-training, start-position labels | 302 | 3,008 | not adopted (REGRESS; labels stale once the object moves) |
| GND3: F + co-training, per-frame position labels | **302** | **3,055** | adopted |

- GND3's position labels are read from `priv_state` as training
  targets only (SPEC §9, user 2026-11-17); no model takes them as an
  input.

**Phase 4 — from-scratch retrain of the stripped code (one A100,
7.13 h; 3 policy seeds, 3 language seeds; #43).**

| census (3 seeds pooled) | base stage | + takeover fine-tune | WIDE (last shipped) |
|---|---|---|---|
| trained, fresh scenes /2,550 | 2,536 | **2,544** | 2,546 |
| near-miss starts /522 | 519 | **519** | 519 |
| never-demonstrated, all /690 | 682 | **687** | 507 |
| blue → pedestal /303 | 302 | **303** | 121 |
| tile hold-outs /387 | 380 | **384** | 386 |
| shoved mid-episode, trained /2,550 | 2,164 | **2,386** | — |

- **W-i MET** (needs 2,474 and 481). **W-ii CLOSED:**
  never-demonstrated 99.6% against trained 99.8%.
- **W-iii DROP by its rule:** fine-tune vs base on trained rows
  3,063 vs 3,055 of 3,072 (+16 / −8, p = 0.152); near-miss 519 vs
  519. The base stage with co-training is already at 99.5%.
- **Census added after the W-iii read, NOT PRE-REGISTERED** (the
  shoved row above): 2,386 vs 2,164 (+287 / −65, p = 2e-34, every
  seed); never-demonstrated 621 vs 573 of 690 (p = 1e-6).
- **User decision (2026-11-17, "Yes, keep the fine tune"):** the
  fine-tune stays in the recipe of record, a recorded departure from
  W-iii. Its measured value is robustness to disturbance, not
  undisturbed success, and that support was not pre-registered.
- **Language layer, test frames:** every bar met on every seed, so
  the #9 fallback is not used. Grounding 2,000 / 2,000 on trained
  phrasings (all seeds), 1,986 / 1,966 / 1,929 of 2,000 on held-out
  phrasing combinations; done 99.0 / 99.2 / 98.9%; false yes beyond
  7 u 16 / 0 / 13 of 2,320; contact sub-bar 761 / 761 / 767 of 799
  (bar 760: two seeds pass by one frame); questions 2,991 / 2,996 /
  2,991 of 3,000.
- **Whole system (policy seed 0, 3 language seeds):** S-i 3,062 vs
  3,063 of 3,072 for direct instruction ids; S-ii false done 4,
  missed done 0; S-iii wrong pair 0; S-iv two instructions 765 / 816
  (40 timeouts, 11 false done). Never-demonstrated rows 822 / 822.
  Held-out phrasings 2,067 vs 2,072 of 2,082 (p = 0.062).
- **Medians shipped:** policy seed 0 (848 / 850 trained, 173 / 174
  near-miss, 101 / 101 blue → pedestal); language seed 0 (1,021 of
  1,024 through the system, false done 1, two instructions
  255 / 272).

**What is left open.**
- Wall-side starts are 9 of the fine-tuned model's 12 undisturbed
  failures (1,062 / 1,071 on those rows).
- Two instructions in one sentence: 51 failures of 816, 40 of them
  timeouts.
- The hold-outs are never demonstrated but are located in training;
  the location labels come from the simulator.
- The disturbance result has no pre-registered replication.

**Cost.** R8 ≈ $70 of its $130 envelope (RES $8.4, WIDE and first
language pass $13.5, pilots ≈ $34, Phase 4 $14.18). Program ≈ $328
of $500.

## R7c — instruction tokens instead of the visual marker — **CLOSED: MARKER DROPPED FOR INSTRUCTION TOKENS (FILMG-J base); ADOPTED RECIPE = FILMG-J + TAKEOVER FINE-TUNE (TAKE); PERT, PERT-M, v3 TEACHER, COHERENT SAMPLING, 4-STEP EXECUTION NOT ADOPTED** (2026-11-14)

**Records:**
- Design: research/2026-11-13_r7c_instruction_design.md
  (amendments #1–#11; #9 "Standing after R7c Phase 2" and #11 give
  the final state).
- Reads in `research/artifacts/`: `r7c_{p0,p0b,p2,p2b,p2c,p2d,p3}.json`
  (each with its `*_read.py`, `*_jobs.py`), `r7c_wedge.json`,
  `r7c_mark_census.json` (MARK's frozen per-scene census).

**Phase 0 (user decision 2026-11-13: marker out, instruction tokens
in; singles, F4-only, 3 seeds; MARK = marker control).**
K-i fired: neither arm VIABLE (trained cells, F4 /540, recovery /516).
- LATE 438 / 392 (REGRESS on both); FILM 520 / 476 (REGRESS on
  recovery, p = 0.008); MARK 529 / 495.
- Never-trained pairing /216: MARK 52, LATE 74, FILM 92. Early fusion
  is the lever R4 missed (FILM vs LATE p < 1e-15). MARK (F4-only) 52
  vs R3's joint marker model 143 (p = 2e-18): diversity made it compose.

**Phase 0b (grounding G = FiLM + aux on the commanded object's and
destination's x; joint J = singles + 1,200 two-instruction demos).**
- FILMG 530 / 482 (p = 0.06) is VIABLE and does the never-trained
  pairing **176 / 216** (81%; p = 2e-31 vs MARK). Grounding is the
  composition lever.
- FILM-J 525 / 473 and FILMG-J 527 / 470 (REGRESS on recovery,
  p = 0.003, 0.0003); two-instruction rows /864: 823, 822 (95.1%).
  Joint data did not help composition (FILMG-J 139 vs 176, p = 7e-5).
- No joint arm met the bars. **User took option A: FILMG-J is the
  base**, the recovery-suite VIABLE bar set aside.

**Phase 2 (fine-tune from base, 20k steps; trained rows; CTL = base
corpora alone).**

| census | base | CTL | PERT | PERT-M | TAKE |
|---|---|---|---|---|---|
| F4 | 527 | 525 | 523 | 525 | 531 |
| recovery (MARK 495) | 470 | 469 | 460 | 474 | 484 |
| two-instruction | 822 | 801 | **621** | 746 | 802 |
| F4 both (shake + bursts) | 396 | 404 | 420 | 412 | 427 |

- **PERT (shake + bursts + takeover): not adopted.** P-i NULL (420 vs
  404, p = 0.20); P-iii NOT MET (two-instruction 621 = 72% < 85%).
- **PERT-M (loss masked at disturbed chunks):** first run VOID
  (`DPHead.loss` never read the mask); fixed (ba96167), rerun: 746 vs
  CTL 801 (p = 9e-7, REGRESS); not adopted. The flaw explains 125 of
  PERT's 180 lost rows, not all.
- **TAKE (base corpora + takeover sets TKO_s + RTK_s, no shaken or
  burst demos): ADOPTED.** P-i PARTIAL (427 vs 404, p = 0.045);
  P-ii CLOSED (484 vs MARK 495, p = 0.135); P-iii MET (802, 92.8%).
  Never-trained: 76/108, 76/108, 142/432. Median seed: seed 2.
- **v3 teacher (2d): NULL, not adopted.** Singles 1,008 vs TAKE
  1,015 (p = 0.44); the policy lifts delivered objects again.

**Phase 3 (eval only; pooled unperturbed /1,920, TAKE 1,817).**
COH 1,816, NULL (p = 1.0), REGRESS on F4 both (403 vs 427, p = 0.043).
SHORT 1,783, REGRESS (p = 0.008). COH+SHORT 1,807, NULL. **None
selected; deploy setting unchanged** (one sample, execute 8).

**Handed to R8 (open):**
- The policy does not know it is finished (re-push / re-lift of a
  delivered object); R8 owns the definition of done.
- The wedge class (TAKE: 11 of 33 tile failures).
- Robustness under disturbance (TAKE 427/540 on F4 both).
- Never-trained pairings (R8 widens the instruction and object space).
- The 1 px/unit scale (push stop radius 1 u = one pixel): a
  world-constants amendment, with R8's retrain.

**Cost:** R7c ≈ $41 of its $60 line; program ≈ $257 of the $500 cap
(Phase 3 ≈ $1.4; box terminated).

## R7b — from-scratch retrain with recovery starts — **CLOSED: R3 (THE BUNDLE) IS THE DEMO CANDIDATE, IMITATION ONLY; RL DOES NOT EARN ITS PLACE; PHASE 3 NOT RUN** (2026-11-13)

**Records:**
- Design: research/2026-11-13_r7b_retrain_design.md (+ amendments
  #1–#5; #5 closes the rung).
- Reads in `research/artifacts/`: `r7b_p1.json`, `r7b_p2.json`
  (`r7b_p2_read.py`), `r7b_p2_stall.json`; `r7b_pert_jobs.py` (not run).

**Setup:** rebuild the R7 stack from scratch with recovery starts in
the corpus (R7 #12–#14) and a reduced deploy edit strength (R7 #9).
Reference B\*4b (heldout pooled): 104 / 72 / 96 / 597, recovery 330.

**Phase 1 (9 trainings, 3 seeds each; 0 exploits; G1 and G2 pass for
all arms).** R1 = + F4 recovery (172k steps); R2 = R1 + F2 recovery
(177k); R3 = the bundle (user directive, amendment #1): v2 teachers
(push stop radius 0.33 tol, v1 0.8), F4 pedestal recovery demos
(pedestal-on 59 + 142 = 201) and F2 recovery (207k steps).

| arm | F1 /108 | F2 /108 | F3 /108 | F4 /648 | recovery /624 |
|---|---|---|---|---|---|
| B\*4b | 104 | 72 | 96 | 597 | 330 |
| R1 | 106 | 70 | 105 | 601 | 539 |
| R2 | 107 | 86 | 100 | 604 | 519 |
| **R3** | 106 | **105** | 101 | 605 | **570** |

- R3 vs B\*4b: F2 +33 (p ≈ 1e-8); recovery p ≈ 3e-56. R3 is the
  Phase-2 base by amendment #1 (the sequenced fallback would have
  selected R2: R2 > R1 on F2, +27/−11, p = 0.014).
- F2 endgame class gone: C1/C2/C3 = 2/1/**0** (B\*4b 7/4/25); median
  final offset on F2 1.40 u vs 2.39 (B\*4b).
- Recovery suite: pedestal-on 106/108 (B\*4b 7), pedestal-beside
  82/84 (50), tile 382/432 (273); never-touched 18 of 624 (218).
- Not improved: the held-out combination, 68/108 vs 75 (p = 0.39).

**Phase 2 (joint RL over frozen R3; 3 runs of 2.5M env steps; 0
exploits; footholds went to the demo buffer, no BC).** Heldout vs R3
(F1 106, F2 105, F3 101, F4 605, recovery 570, TF1 3, TF2 0):

| deploy rule | F2 | F3 | F4 /648 | recovery /624 | TF1 |
|---|---|---|---|---|---|
| edit 0.5 (primary) | 107 | 106 | **589** (p = 0.014) | **547** (p = 0.011) | 8 |
| edit 1.0 | 105 | 104 | **563** (p < 0.001) | **535** (p < 0.001) | 8 |
| select-only | 106 | 107 (p = 0.031) | 609 (p = 0.59) | 563 (p = 0.39) | 8 |

- Q-g′(a) no cost: FAIL at the primary rule and at edit 1.0 (REGRESS
  on F4 and recovery); PASS at select-only.
- Q-g′(b): TF1 and TF2 NOT_ACQUIRED at every rule (TF1 per seed
  2 / 4 / 2 of 36 at the primary rule).
- **Verdict: RL does not earn its place.** K2′ did not fire (select-
  only passes (a)); Phase 3 was not run (judgment at the gate:
  Q-d′ retention is defined on ACQUIRED families and there are none).
- Halving the edit scale halves the F4 damage (losses 57 → 27), not
  removes it; `--timeout-terminal`, `--recovery-frac` did not help.
- Stall diagnostic (exploratory): not freezes; the gripper keeps
  moving and nets nothing; about a third end closed on nothing.

**Correction (#4):** 73 of R3's 97 F4 + recovery failures are the
never-trained pairing (o1 -> tile_b); on trained pairings R3 fails
3/540 and 21/516. The hover is mostly an untrained instruction, so
the perturbation lever has little headroom on unperturbed suites.

**Closure (#5):** #4's shake / burst / takeover test was not run on
R3 (user: settle the interface first); it moved to R7c Phase 2.

**Handed to R7c:** instruction tokens for the marker; the
perturbation test on that base.

**Cost:** R7b ≈ $19 of its $35 line; program ≈ $215 of the $500 cap
(both boxes terminated, outputs pulled).

## R7 — the recipe-complete generalist, end to end — **CLOSED: ENDGAME CLASS REMOVED BY JOINT RL (Q-e PASS, 32 of 34); Q-d (DISTIL) FAIL; RL COSTS F4 AT FULL EDIT STRENGTH; SELF-BOOTSTRAP BC DROPPED** (2026-11-13)

**Records:**
- Design: research/2026-11-10_r7_design.md (+ amendments #1–#15);
  plan: research/2026-11-10_r7_plan.md.
- Reads in `research/artifacts/`: `r7_idec.json`, `r7_p1.json`,
  `r7_p1b.json`, `r7_p2a_gate.json`, `r7_p2b_qg.json`,
  `r7_p3a_qd.json`, `r7_f4_timeout_ablation.json`
  (+ `r7_f4_ablate.py`), `r7_rec13.json`.

**Phase 0, I-dec (CPU):** H1_DEAD. Endgame error decodes from the
trained cond vectors no better than from a fresh trunk (band MAE
0.675 / 0.821 vs control 0.527 u; ratios 1.28 and 1.56, both < 2).
The per-frame position aux (B\*pos, SPEC A8) was not run.

**Phase 1, bases from scratch (3 seeds, heldout /108, F4 /648; A0 =
united_nt: F1 98, F2 66, F3 100).**
- B\* (aux trunk, F1–F3): 102 / 72 / 95; P1-PASS. C1/C2/C3 = 8/1/27.
- B\*4 (+ F4 marker corpus, 60k steps): F4 554 (non-inferior to the
  specialist's 568) but F2 56, REGRESS (p = 0.044 vs B\*). The
  confound was exposure: F4 took 61.5% of steps.
- **B\*4b (156k steps, equal F1–F3 exposure): base.** 104 / 72 / 96,
  F4 597 vs specialist 568 (p = 0.002); F2 72 vs B\*4 56 (p = 0.033).
  One network holds F1–F4. F4 marker corpus KEEP.

**Phase 2a:** self-bootstrap gave a foothold on every seed (TF1
43 / 45 / 19, TF2 31 / 37 / 36 clean successes per 3,000 rollouts).
The dev gate passed on 72 scenes.
- **Correction (#15):** heldout, base⁺ vs B\*4b: F2 63 vs 72, F4 574
  vs 597 (p = 0.002), both REGRESS. The gate was under-powered and
  the step bought no measurable TF rate. **Bootstrap BC: DROP as
  built**; footholds go to the RL buffer instead (R7b).

**Phase 2b, joint RL (3 x 2.5M env steps, paired vs base⁺ unless
noted; 0 exploits).**
- **Q-g(a) = CLOSE + REGRESS(F4).** F2 **96 vs 63** (closure 0.73,
  p = 5.6e-6; +11 on every seed). F1 103 vs 101, F3 99 vs 94. F4
  **509 vs 574** (p = 1.0e-7).
- **Q-e = PASS: 32 of base⁺'s 34 C3 (endgame) scenes solved, closure
  0.94** (bar 0.50; R6 A2 0.12). C1 8 -> 1, C2 3 -> 4, C3 34 -> 7.
- **Q-g(b) = PARTIAL on both TF families:** TF1 7 vs 0 (p = 0.016;
  per seed 4 / 2 / 1); TF2 28 vs 2 (p = 2e-7; per seed 26 / 0 / 2).
  Acquisition is a per-seed take-off, not a slope.
- F4 diagnosis (#9, corrects #8): the loss is the edit actor's steady
  motion bias ("hurry"), not selection, grip or the head pair.
  Select-only F4 568, F2 85; edit scale 0.5 F4 567, F2 94 (post-hoc,
  EXPLORATORY; R7b confirmed it).
- Near-miss census (#11): pedestal near-misses were corrected 1 of 50
  times across arms; the correction was outside the base's support.

**Phase 3a, distil (Q-d).** D¹ (critic-free) F1 102, F2 81, F3 88,
F4 573. **Q-d = FAIL on both clauses:** F2 retention 18/33 = 0.55 <
0.75; F3 Δ −6 REGRESS by the 5% rule. The critic and edit actor stay
at deploy. 3b (RL over D¹) was NOT launched.

**Recovery-demo lever (#12–#14).** `recovery_scene4` near-miss
starts; teacher recovers 600/600, base⁺ 862/1,800. REC (base⁺ + 300
teacher recovery demos, BC) vs CTL on near-miss starts 1,308 vs 858
(p ≈ 3e-86); pedestal-on recovery 0.53; heldout 103 / 87 / 105 / 598.
**LEVER**; F4 recovery starts KEEP. Against B\*4b (#15) the gains
are F2 87 vs 72 and F3 105 vs 96; F4 is flat.

**Handed to R7b:** from-scratch retrain with recovery corpora; edit
scale 0.5 as the primary deploy rule; footholds to the RL buffer.

**Cost:** R7 ≈ $105 of its $100 line (the 39.5 h idle incident is
about $79 of it); program ≈ $195 of the $500 cap.

## R6 — outcome-reward RL on the R5 base — **CLOSED: (a) CLOSE (A2, on the bar; beats SFT-on-own-successes, p = 0.009); (b) TF1 NOT ACQUIRED, TF2 PARTIAL (one seed); carry FORGETS F2** (2026-11-07)

**Records:**
- Design: research/2026-11-07_r6_design.md (+ amendments #1–#6).
- Pseudo-code diffs: `2026-11-07_pseudocode_diff_{expo_ft,accrue,qplanning}.md`.
- Reads in `research/artifacts/`: `r6_anchor.json`, `r6_gddim.json`,
  `r6_census_summary.txt`, `r6_qa_final.json` (A0–A3, binding),
  `r6_curves_a2a3.json`, `r6_qb_{tf1,tf2}.json`, `r6_throughput.json`.
- Archive: `toywm_runs_r0r5:v0` verified 18,492/18,492; R6 outputs `toywm_r6:v0`
  (runs/r6, r6_anchor, r6_census, r6_census_tf, r6_gddim; 9.33 GB) **verified
  38,082/38,082 files**, manifest sha256 `d9a5fa29…`, 2026-11-07 21:56Z.

**Setup:**
- Base: the archived `r3/united_nt` (token-free multitask dp), frozen.
- Sampler: DDIM-10 (G-DDIM adopted).
- Reward: sparse terminal success predicate (A7).
- Device: Lambda 1×A100 SXM4, torch 2.7.0.
- Budget: 500k env steps per run, 3 seeds, final checkpoint only.

**Step 0 instruments:**
- **Anchor: ANCHOR_PASS.** All 9,036 heldout episodes reproduce identical
  success at current code (dp 8,064 · l1 972), 48/48 cells, and the 3
  committed findings reproduce with byte-identical b/c/p. Amendment #3
  covers the declared v2→v3 hash.
- **G-DDIM: ADOPT.** A0 = F1 98, F2 66, F3 100 (/108).
- **Support census, F2 dev:** every scene has pass@16 > 0 on all seeds.
- **Base p0:** TF1 0.3–2.1%, TF2 0–3.6%.

**(a) Residual closure, F2** (exploit-excluded; 0 exploits in any arm):

| arm | F2 /108 | b/c vs A0 | p | closure | per seed (arm/A0) | F1 | F3 | verdict |
|---|---|---|---|---|---|---|---|---|
| A0 base (DDIM) | 66 | — | — | — | 21 · 26 · 19 | 98 | 100 | — |
| A1 SELECT (critic argmax over 32 base draws) | 78 | 24/12 | 0.065 | 0.29 | 26 · 28 · 24 | 101 | 101 | NULL |
| **A2 EDIT (critic + β = 0.1 edit actor, base frozen)** | **87** | **33/12** | **0.0025** | **0.50** | **27 · 29 · 31** | 101 | 102 | **CLOSE** |
| A3 SELF-SFT (BC on own successes, 5 rounds) | 68 | 18/16 | 0.86 | 0.05 | 21 · 23 · 24 | 102 | 94 | NULL + REGRESS(F3) |

**Findings:**
1. **Outcome-reward RL on a frozen BC base closes half the F2
   student–teacher gap** (66 → 87; the teacher is 108/108), with no
   regression on F1/F3 and every seed improving.
   - This is the first post-imitation gain in either project. The
     parent's seven post-imitation attempts were all offline BC
     variants.
   - Closure sits exactly on the pre-registered 0.50 bar, so it is
     recorded as fragile.
2. **Selection carries most of it, and edits add on top without
   separate significance:** A1 vs A0 p = 0.065; A2 vs A1 +9, p = 0.16.
   - **Mechanism control: reward-weighted beats SFT-on-own-successes.**
     A2 vs A3 87 vs 68, b/c 34/15, p = 0.009 at equal env steps.
     A3 (5 rounds × 100k steps, BC on its own successes) does not move
     F2 (68 vs 66, p = 0.86).
   - A3's F3 drop (94 vs 100; b/c 7/13, p = 0.26) is not significant.
     It trips REGRESS on the magnitude clause (Δ −6 < −5% of N), so A3
     is not adoptable. Eyes: genuine mis-set placements and drop-offs,
     not exploits; A3's F2 losses are the same endgame parks.
   - This replicates the Q-Planning ordering (own-success SFT stalls,
     value-weighting moves) at our scale, and extends the parent's
     offline-BC negatives to the online self-imitation case.
3. **The residual decomposes:**

   | class | A0 | A1 | A2 | A3 |
   |---|---|---|---|---|
   | C1 stage-1 | 16 | 5 | 1 | 7 |
   | C2 post-boundary | 9 | 6 | 5 | 7 |
   | C3 endgame-short | 17 | 19 | 15 | 26 |

   - RL removes the stage-1 and boundary-decision failures. **The
     endgame park "one nudge short" (R5 boundary 6, the inherited stop
     distribution) survives both arms.**
   - Eyes on A2's failures: parks at final_dist 3.3–3.9 against tol
     3.0, plus overshoot-without-recovery.
   - In-support (the census) is not the same as selectable at β = 0.1.
4. **Instrument note:** F2 outcomes are strongly noise-stochastic. 44/108
   scene outcomes flip under a sampler change at equal totals, so paired
   reads at n = 108 detect only large effects.
   - Dev-suite curves (I6, n = 24 per seed, never used for selection)
     move less than heldout: pooled F2 dev A2 50 → 55 /72, A3 50 → 49.
     Two peak-minus-final ≥ 10-point flags (a2_s1 21 → 18, a3_s0
     17 → 14) are 3 episodes of 24, inside the noise in finding 4.
     Reported per I6; no read changes.

**(b) Teacher-free acquisition**
- Arm: A2-carry, i.e. the phase-1 A2 actor+critic carried with the
  ACCRUE anchor (λ = 1, last 100 episodes per family), critic replay
  1:1, β = 0.3, no demos.

| family | carry /108 | A0 /108 | p | per seed | FORGET (F2 vs phase-1 A2 87) | verdict |
|---|---|---|---|---|---|---|
| TF1 compose | 3 | 1 | 0.63 | 3 · 0 · 0 | **56** (p = 2e-5) | NOT ACQUIRED + FORGET(F2) |
| TF2 stack | 8 | 0 | 0.008 | 0 · 0 · **8** | **63** (p = 2e-4) | PARTIAL + FORGET(F2) |

5. **Sparse reward from a near-zero base mostly does not acquire a
   teacher-free family** at 500k steps.
   - TF2's significant gain is one seed: the seed whose base p0 was
     highest (3.6%).
   - Eyes: those 8 are genuine stacks. Crane lift, place, release,
     withdraw; the tower settles; including side-grabs the base never
     showed.
   - The B11(ii) falsifier is not cleanly fired. Acquisition happened,
     narrowly, where the base already had a foothold. That is the
     "needs a foothold or bootstrap" shape, priced.
6. **The continual mechanism failed. Carrying onto a new family erased
   the F2 gains** (87 → 56 / 63, both below A0's 66) despite the ACCRUE
   actor anchor plus 1:1 critic replay.
   - F1/F3 did not move significantly.
   - The forgetting concentrates on the RL-acquired family.
   - Learning curves show no mid-run peak (I6).

**Cost:** ≈ $17 of the $50 R6 line (Lambda 1×A100 SXM4 @ $1.99/h,
8.65 box-h across 3 boxes, all torn down 21:05Z). Program ≈ $89 of the
$500 cap. Kills: none fired (K2 could not fire; K3 check never tripped).

## R5 — the step-up memo — **CLOSED: THE LADDER IS COMPLETE**
   (2026-08-22)

research/2026-08-22_r5_stepup_memo.md — the written recipe (trunk
with attribute-reconstruction aux as the non-negotiable ingredient;
head by demonstrator-ambiguity regime; goal-in-pixels with a
success-template cue; 10² pure-teacher demos; the instrument pair as
standing method), the seven measured boundaries, the frontier map as
this ladder reads it, and the pre-registered w2 step-up design
(S1 probes → S2 minimal flat retry with a ≥60%-where-G2-measured-0
bar → S3 compressed ladder). Program: ~$72 of $150–200; 2 falsifiers
fired, 1 resolved positive; every negative priced. R5 closes the
project per SPEC §2.

## R4.5 — the binding ladder — **CLOSED: B10 SUPPORTED (revised form)
   — supervised binding transforms variable binding (p≈0, +45 median
   scenes, clears R4's floor); availability alone is NULL; mechanism
   confirmed by the decodability instrument** (2026-08-22)

Design: research/2026-08-22_r45_design.md (+ amendments). Read:
research/artifacts/r45_read.json; probes: r45_probes.json. 27 dp runs:
{ssm control, ssm_feat (+0.13M per-keypoint descriptors), ssm_aux
(+0.01M attribute-reconstruction head, weight 0.1, discarded at
deploy)} x {T1 landmark, T2 static-convention, T3 = R4's marker task
on the SAME XL corpus} x 3 seeds. Teacher v3 (composite push/carry
with wall-pinned grab-and-move and near-miss re-engage; 72/72 smoke;
15% recovery-state spawns in T1/T2 corpora).

| cell (med) | T1 /36 | T2 /36 | T3 trained /180 | T3 held-out /36 |
|---|---|---|---|---|
| ssm | 25 | 28 | 113 (63%) | 18,29,26 |
| ssm_feat | 27 | 24 | 113 (63%) | 29,27,27 |
| **ssm_aux** | 27 | 23 | **158 (88%)** | 32,25,6 |

**Findings (paired exact McNemar, pooled 3 seeds):**
1. **The auxiliary transforms variable binding:** T3 aux vs control
   +194/−49 (p≈0); aux vs feat +184/−54 (p≈0); trained-cell medians
   63% → 88%, every aux seed 87–94% — clearing the 80% floor that
   killed R4, with 0.01M params discarded at deploy. Eyes: the
   wrong-object class is GONE; residue = near-misses + carry-stalls.
2. **Availability is NULL:** feat vs control p=0.32 on T3 despite the
   attributes sitting in its input descriptors. B10's verb is wrong as
   drafted — binding must be SUPERVISED, not merely supplied: action
   gradients do not select available information.
3. **The instrument confirms the mechanism exactly:** binding
   decodability from trunk features — ssm 0.59–0.62 (= chance),
   ssm_feat 0.62–0.68, **ssm_aux 1.00/1.00/1.00** — the
   pre-registered decodability↔success correlation in its sharpest
   possible form.
4. **T2 measured a different thing than designed** (recorded
   deviation): the fixed color convention is STATIC binding, solvable
   by color-selective keypoints — no trunk separation (aux trend
   −26/+14, p=0.08 = a mild supervision tax). The strict B10
   condition ("both binding tasks") is void; binding discrimination
   lives entirely in per-scene VARIABLE binding. Static vs variable
   binding is itself a finding.
5. **T1 missed its 80% floor for every trunk** (~70–80%, clustered):
   landmark goals cost ~20 points vs R1's self-binding marker, and
   the failure profile is a wall at 3.0–3.3 u (46/54 in (3,6]) — the
   marker's success-template (object nested in outline) was doing
   endgame-precision work; a floor-level tile gives no distinctive
   "delivered" appearance. Goal-CUE GEOMETRY is worth ~20 points of
   endgame precision before any binding enters. (An earlier occlusion
   hypothesis was geometrically wrong — user-caught; tiles live in
   the ground band, objects rest above it.)
6. **Honest caveat — the supervision's prior leaks:** aux held-out
   {32, 25, 6} is high-variance; aux labels only ever pair objects
   with commanded goals, and seed 2's trunk absorbed "o1 never goes
   to tile_b", collapsing exactly the novel combination. Supervised
   binding buys the trained distribution; its label statistics can
   constrain what "possible tasks" look like.
7. Sanity anchor: t3_ssm reproduced R4's marker_dp SCENE-FOR-SCENE in
   all three seeds (deterministic training) — the trunk was provably
   the only delta.

**THESIS consequences:** B10 SUPPORTED in revised form (supervision,
not availability); B4's objective family now has a measured +25-point
instance at 0.01M params; the scene-report convergence note
(2026-08-22) ties this to toy-cot's enumerate-then-reason and the
frontier's reasoning axis.

**Cost:** ≈ $9.75 (1×A100, 4.9 h, three concurrent trunk chains; both
prior ops pitfalls closed — .git shipped, sentinels observed). Program
spend ≈ $62 of $150–200.

## R4 — the channel rung — **CLOSED: RUNG KILL (pre-registered) with a
   located mechanism; B6 falsifier FIRED; compositional generalization
   CONFIRMED; the bottleneck probe-isolated to the TRUNK** (2026-08-22)

Design: research/2026-08-22_r4_design.md (+ amendments; #3 = the
mid-flight re-gate). Read: research/artifacts/r4_read.json. Probes:
research/artifacts/r4_probes.json (+ note 2026-08-22_perception_
binding_probes.md). World v3 (tiles; physics = v2 bit-exact). F4:
2 objects x 2 tiles x pedestal, instruction = (object, goal) — 6/scene,
held-out combination o1->tile_b excluded from ALL training. Wave 1
(l1, 100 demos/cell) was mooted by its own ceiling (marker 36%) and
re-gated mid-flight; wave 1' = dp + 300/cell (13 runs + guard).

| arm (dp/XL, /180 trained · /36 held-out) | trained (med) | held-out |
|---|---|---|
| marker (goal-in-pixels ceiling) | 98,118,113 → **63%** | 18,29,26 |
| tok-comp (object+goal tokens) | 42,46,48 → 26% | **9,7,13** |
| tape (8-frame demo prompt) | 44,46,47 → 26% | 4,5,5 |
| tok-flat (6-way id) | 43,44,42 → 24% | 3,4,8 |
| marker-l1-XL guard | 108/216 (50%) | — |

**Findings (paired exact McNemar):**
1. **RUNG KILL fired** (every channel arm < 40% trained): channel-borne
   tasking fails at this scale. All floors missed (ceiling 63% < 80%).
2. **Q1 — the price of the channel:** marker vs each channel ≈
   +230/−35, p≈0. Moving the task spec from pixels to ANY channel
   costs ~38 points.
3. **Q2 — B6's falsifier FIRED:** tape ≈ flat token on the never-
   trained combination (p=1.0) and LOSES to comp (p=0.0026); 14% «
   the 40% bar. In-context conditioning collapses into ordinary
   (weaker-than-compositional) conditioning at trainable toy scale.
4. **Q3 — compositional generalization CONFIRMED:** comp vs flat on
   the held-out combination +22/−8 (p=0.016) at trained-cell parity
   (p=0.55); comp's held-out rate ≈ its trained rate. Structure
   transfers; enumeration cannot. The marker ceiling does the held-out
   cell at ~72% of trained — goal-in-pixels composes for free.
5. **Q4 — dropout-trained NULLs degrade gracefully** (29–31/216 vs ~46
   channeled; R3's untrained NULL collapsed to 0/36): the delegation
   trap is closed by construction.
6. **Carrier: dp 63% vs l1 50% on identical data** — R2's expressive-
   head lever reappears under METHOD multimodality (the teacher's
   geometry-determined push-vs-carry choice), refining R1/R3 parity.
7. **PROBES (the mechanism):** (a) perception readout localizes
   object x to **0.15 u mean** from single 64 px frames — perception
   is NOT the constraint anywhere in the ladder (the R2/R3 "aliased at
   64 px" attribution is corrected on the record); (b) the commanded
   object is decodable from raw pixels at **100%** but from the
   trained trunk's cond vector at **60% = majority rate** — the
   SpatialSoftmax trunk extracts positions and DISCARDS attribute
   binding. R1–R3 succeeded on position proxies; F4 removed them.
   One result explains the wrong-object class, the ceiling, and the
   channel collapse. **The next lever is the trunk.**
8. Eyes: ceiling failures = wrong-object pick-places executed
   perfectly (argument-binding, the GEN-1.5 signature class); tape
   held-out successes are legitimate but mostly short-range geometry.

**Deviations:** wave-2 B7 rider skipped by user gate (R2 precedent —
few-shot-adapting a sub-floor recipe reads nothing); B7's shape
question remains open. Wave-1 (l1/500) seed-0 cells retained as
recorded diagnostics (marker 36%, tok-flat 9%).

**THESIS consequences:** B6 third family closed at toy scale
(falsifier); B1/B2 sharpened (head lever is regime-dependent on
DEMONSTRATOR-method multimodality); new representation-bottleneck
finding feeds the thesis revision (user-gated, in flight).

**Cost:** ≈ $16.70 (1×A100, ~8.4 h incl. ~$3.7 idle after a monitor
stall — RUNBOOK hourly-audit rule vindicated), cap $30. Program spend
≈ $52.

### R3 addendum — wave 3 (amendment #4a), closed 2026-08-22
Recovery-state lever on F2: spec_push2+rec vs twins +17/−14 (p=0.72,
nil); united+rec vs twins +18/−11 (p=0.26, positive trend); both
united-rec seeds clear the 18/36 F2 floor the twins missed (23, 22 vs
22, 16); no side-family regressions. Priced: targeted boundary-state
coverage joins uniform noise as a measured non-lever for F2's residual
— which probe 1 now re-attributes to BEHAVIOR (imitated disengagement
+ small-action floor), not perception.

## R3 — the breadth rung — **CLOSED: F2 floor missed; B5 CHALLENGED;
   first positive implicit-HL read; token-delegation finding**
   (2026-08-22)

Design: research/2026-08-21_r3_design.md (+ amendments). Read:
research/artifacts/r3_read.json. World v2 (owned bit-exact engine,
pymunk deleted — amendment #1). Families: F1 push / F2 push-push /
F3 pick-place, per-family heldout censuses (36 each). Corpora: 200
demos/family (plain + σ=0.05 noise sets). 24 runs across two waves
(dp carrier; l1 + noise arms wave 2). Carrier-arm cells, successes/36
(seeds 0/1/2, median bold in read JSON):

| cell | F1 | F2 | F3 |
|---|---|---|---|
| united-token (dp) | 33,30,34 · med 33 | 22,16,12 · med 16 | 34,31,31 · med 31 |
| specialists (dp) | 30,31,33 · med 31 | 25,20,22 · med 22 | 35,36,36 · med 36 |
| united no-token | 34,33,32 · med 33 | 23,20,19 · med 20 | 32,33,33 · med 33 |
| united iHL (null) | 32,34,31 · med 32 | 24,22,20 · med 22 | 35,33,33 · med 33 |
| united iHL (oracle) | 33,34,31 | 23,19,22 | 35,32,32 |
| l1-united | 35,33,34 · med 34 | 21,18,19 · med 19 | 30,32,32 · med 32 |
| united on noise corpora | 30,31,29 · med 30 | 20,17,22 · med 20 | 33,34,33 · med 33 |

**Findings (paired exact McNemar, 108 trials/contrast):**
1. **B5 CHALLENGED (Q1): specialists superior on 2 of 3 families at
   matched content.** F2: spec +32/−15 (p=0.019); F3: spec +12/−1
   (p=0.003, specialists near-ceiling 35–36/36); F1 parity (p=0.45).
   Breadth is NOT free at 600 demos / fixed capacity+steps —
   opposite sign to the parent's G1-(f). Underfit signature: united
   train loss ~0.0105 vs ~0.0066 single-family. Eyes localize the
   breadth tax: F2 = post-boundary idle/perseveration, incl. observed
   cross-family leakage (a LIFT at the stage boundary); F3 =
   place-point endgame fumbles (off-center release → re-grab
   oscillation). The tax lands on decision points and precision
   endgames, not on nominal-path control.
2. **Floors: F1 92% ✓, F2 44% ✗ (< 50%), F3 86% ✓.** No rung kill
   (no family < 40%). F2 remains the program's hard family — even
   specialists sit at 61%.
3. **First positive implicit-HL read (Q2):** iHL-null beats plain
   united on F2 +33/−17 (p=0.033); oracle ≈ null (p=0.86) → the gain
   is a TRAINING-TIME scaffold effect (π0.7 form: supervise stages,
   deploy null), not runtime stage information. Nil on F1/F3
   (p=1.0/0.30). Where R2 (2 stages, single task) measured nil, R3's
   richer stage structure pays on exactly the sequencing family —
   consistent with the structure-depth hypothesis. Modest
   significance; single family; B3 comes off notice but is not
   confirmed.
4. **The task token is redundant but TRUSTED (Q3 + confusion):**
   correct-token vs no-token ≈ parity everywhere (p≥0.11; no-token
   trends better on F2). But the confusion diagnostic shows
   delegation: wrong token collapses F2 to 2/36 (p=1e-05) and F3 to
   5/36 (p≈3e-09); eyes confirm right-skill-wrong-task in BOTH
   directions (push-servos into the pedestal base under tok0;
   latch-lift-hover on push scenes under tok2). F1 is immune (push =
   default behavior). Null-token cells are confounded — no task-token
   dropout was trained, so the NULL row is an untrained embedding
   (F3 0/36 overstates). Design rule exported to R4: channel dropout
   at train time is mandatory, or delegation is built in.
5. **Head regimes converge at multitask:** l1-united ≈ dp-united on
   all families (p≥0.18), with l1 far more stable on F2 ({21,18,19}
   vs {22,16,12}) and ~3× cheaper to train. R2's decisive dp lever
   does not transfer to the v2-world + teacher-v2 + pooled regime;
   attribution (capacity split vs reduced demo multimodality)
   unresolved — flagged as an open question, not a reversal of R2's
   within-regime record.
6. **DART noise lever (σ=0.05): nil everywhere** (p≥0.14) — the
   funded lever prices out as a clean negative at this scale.
7. **Stage-1 completion 31–35/36 across every F2 cell** — the failure
   mass stays post-boundary; multitasking did not change R2's
   mechanism, only its rate.

**THESIS consequences:** B5 annotated CHALLENGED at toy scale (the
central surprise of the rung); B3 annotated with its first positive
(training-time scaffold, structure-proportional); B1 gains the R3
regime-dependence wrinkle (l1 ≈ dp at multitask); B6 gains the
delegation mechanism note (redundant channels capture control).

**Cost:** ≈ $20.50 (1×A100 us-east-1, ~10.3 h, both waves; wave 2 run
as two concurrent chains — see RUNBOOK). Cap $50 (raised from $40
mid-flight, amendment #2). Program spend to date ≈ $35.

**Web:** https://toy-wm.alexlinde.com rebuilt for v2 — v1/R2 models
deleted (user directive); bit-exact TS engine replaces the approximate
browser physics; united dp (seed 1, median) + l1 (seed 2, median)
selectable across all three families; a token-override control
reproduces the delegation finding live in the browser.

## R2 — the sequencing rung — **CLOSED: bar missed, decisive ingredient
   read** (2026-08-21)

Design: research/2026-08-21_r2_design.md (+ amendments). Read:
research/artifacts/r2_read.json. Task: push_push_v1 (two-stage
conjunctive), suite_r2_heldout_v1 census (36), bar ≥25/36 each of 3
seeds. Corpora: 200 primary (deterministic order) + 200 secondary
(seeded-coin order). 21 runs across two pre-registered waves.

| cell | seeds (of 36) | med | stage-1 done |
|---|---|---|---|
| l1 × primary | 14, 16, 15 | 15 | 28–31 |
| l1 × secondary | 11, 21, 17 | 17 | 27–31 |
| **dp × primary** | 20, 26, 29 | **26** | 32–36 |
| **dp × secondary** | 26, 25, 23 | **25** | 31–34 |
| l1+stage-token × primary (null) | 21, 16, 13 | 16 | 29–34 |
| … same ckpts, oracle token | 17, 22, 20 | 20 | 30–34 |
| l1+stage-token × secondary (null) | 16, 17, 19 | 17 | 28–34 |
| … oracle | 18, 18, 18 | 18 | 31–33 |
| l1 chunk-32 × primary | 14, 13, 11 | 13 | 22–31 |

**Findings (paired exact McNemar, 108 trials/contrast):**
1. **G2-(ii) transfers, softened:** flat BC completes stage 1 at
   ~85% but converts only ~42% of episodes — the boundary is the
   binding failure, not perception or single-stage control. Eyes:
   the failure is a POST-BOUNDARY IDLE TRAP — after stage 1 the
   policy retreats (imitating the teacher's disengage) and parks, or
   leaves stage 2 one nudge short; at 64px/2 frames, "go start stage
   2" and "all done, hold" are nearly aliased.
2. **The expressive head is THE sequencing lever at this scale:**
   dp vs l1 +43/−13 (p=7e-05) primary, +34/−9 (p=2e-04) secondary.
   R1's head-parity inverts exactly where the theory says: the
   boundary reintroduces same-obs-different-action mass. dp's
   residual failures are endgame-precision parks, not boundary
   misses.
3. **Order ambiguity is a non-factor** (secondary ≈ primary for both
   heads, p=0.68): the episode-level order latent self-resolves once
   the effector commits.
4. **Implicit HL (π0.7-form stage token, l1 carrier) measured ≈ nil:**
   null-token ≈ plain l1 (p=0.51); oracle ≈ null (p=0.12 primary /
   0.80 secondary). The parent's Ln lift did NOT reproduce at this
   scale/form. Lever (d) commitment/hysteresis stayed unfunded per
   its pre-registered rule (oracle did not decisively beat null).
5. **Longer chunks hurt:** T_p=32/T_a=16 trends below plain (p=0.37)
   and damages stage-1 itself (22–31 vs 28–31) — the BID
   reactivity trade-off, measured.
6. **No cell passes the bar; kill condition clears easily** (dp
   medians 25–26 ≥ 18): R2 closes as a priced partial — end-to-end
   two-stage sequencing at 200 demos reaches ~70% with a diffusion
   head and no hierarchy machinery, and the deficit is concentrated
   in boundary re-engagement + second-goal endgame.

**THESIS consequences:** B2 sharpened (boundary confirmed binding;
but the resolving ingredient here is head expressivity, not the
hierarchy decomposition); B3 scoped (Ln/π0.7 form not reproduced at
toy scale); B1's expressivity claim re-enters at multi-stage
boundaries. Deviation recorded: the R1-deferred N=100 demo-scale read
was skipped (l1 washed in R2 — N-scaling a washing arm reads nothing;
re-registerable at R3).

**Cost:** $9.15 (1×A100 us-east-1, 4 h 35 m, both waves incl. oracle
rows), vs cap $30. Program spend to date ≈ $14.45.

**Observed anomaly (R1 viewer, user-found):** seed web/188619806/A/0 —
both R1 arms wedge-launch the target and fail recovery; replayed
byte-exactly from the browser seed into the lab (the seed contract
working as designed). Filed under the R1 overshoot/wrong-object
failure family.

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
**https://toy-wm.alexlinde.com** — l1_s2 (median seed) exported to ONNX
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
