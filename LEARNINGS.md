# LEARNINGS — what this project inherits from toy-jepa
(distilled 2026-08-20 from ~4 months / ~$2k+ of the parent program;
each item cost at least one real debug cycle or one real round. The
parent's full records: ~/dev/toy-jepa {RESULTS,LEARNINGS_LATEST}.md +
history/. Read THIS file before designing any rung.)

## A. Scientific findings that shape our rung designs

1. **Flat BC collapses at multi-stage horizon; the same weights work
   under external sequencing.** G2-(ii): flat arms ≈0, the identical
   checkpoints under plan-driven advance held 16/16. The scaffold's
   value is EXECUTION SEQUENCING. This is R2's founding fact.
2. **Runtime-predicted hierarchy fails through INSTABILITY, not
   inaccuracy.** G2-r2: predicted subtask stream oscillated 33× the
   oracle's; even the oracle stream hurt one family (−10); subtask
   identity was already decodable from the trunk (0.856/0.960) — the
   HL token added no information, only churn. Training-time subtask
   supervision with a NULL runtime token (Ln) recovered full
   performance. Consequence: any learned switching signal ships with
   commitment/hysteresis, and implicit-HL is the first hierarchy lever
   to reach for.
3. **The BC objective itself was the measured ceiling at trunk
   altitude** (G1-TA): conditioning/architecture tweaks above a fixed
   objective didn't move it. Consequence: R1/R2 vary the OBJECTIVE and
   HEAD CLASS (diffusion/ACT/chunking), not just inputs.
4. **Multitask breadth beat matched specialists on every seed-pair**
   (G1-(f): knock 16 vs 7, pile 26 vs 1). Also: per-seed rows, never
   medians alone — a dead seed hid inside the base's folklore band for
   weeks.
5. **Seven consolidation mechanisms excluded, including audited
   on-policy relabel** (e3b→p5 six off-policy; G4 the seventh:
   relabeler certified step-exact over 35k steps and the student still
   came out stable-but-worse). Populations hold capability that
   distillation does not absorb at this scale. The untested family is
   in-context/prompt conditioning (R4).
6. **No runtime world-model rollout ever improved a decision** (G3,
   two substrates, two loop forms, plus a matched-compute pixel WM
   that was near-perfect one-step and structureless in rollout).
   Prediction pays as a TRAINING objective (DYNA-2's ablation, our
   untested U4). Keep WMs off the control path here.
7. **Teacher-student observation mismatch caps imitation** (the
   retrieve ceiling → imitation gap / observation aliasing). R0's
   scripted teachers must act only on student-observable state.
8. **Val-split composition is part of the recipe** (the G4 kill's
   mechanism): corpus admixture + a seed-sorted val split made
   best-val selection optimize the wrong thing; three band cells
   collapsed; one flag (--val-demo-only) removed the instability and
   revealed the true (negative) effect. Print val composition on
   every run; pin it deliberately whenever corpora mix.
9. **Success-only data poisons; write rules and masks must agree with
   statistics** (the e3b trace-poison arc + the e3c
   statistics-follow-masks lesson). Any corpus filter is a
   distribution choice — name it, count it, and re-derive every pooled
   statistic under it.

## B. Operational rules (the immune system; every one was paid for)

1. **Inspect visual artifacts before trusting any cascade.** The 20+20
   sampled-video protocol with goal markers (here, since R7c: there is no
   marker; the sheet header gives the scene id and band),
   eyes-on before any downstream step. It caught data-gen pathologies stats never would
   (wrong-side spawns, zeroed det arrays, degenerate scenes). A run
   without videos is not gate-eligible.
2. **Audit the instrument before blaming the model.** Gates that
   surprise get an instrument audit first (the settle-readout,
   wm-rehearsal, and relabel-audit histories all vindicate this).
3. **Monitors lie in both directions.** Never pgrep alone (over ssh it
   self-matches and says "running" forever); never a stale log marker
   (says "done" when it isn't). Log-sentinel contract: truncate at
   start, dated stage markers, unique terminal sentinel; monitors grep
   the sentinel and watch mtime; hourly DIRECT audits (artifact
   mtimes + ps + both-direction load) while anything runs.
4. **Kill commands travel ALONE.** pkill -f self-matches through ANY
   text in its own command line (a pattern `[g]4\.sh` was killed by
   the literal `launch_g4.sh` later in the same compound command).
   One ssh, one pkill, nothing else. Bracket char-classes protect the
   pattern only.
5. **Per-item resume guards, not stage-granular ones.** Stage-level
   done-markers re-ran multi-hour captures on every relaunch (~$90)
   and, worse, a stale marker after a botched cleanup silently SKIPPED
   a stage. Every slow item skips on its own artifact; deleting the
   artifact is the re-run contract.
6. **Fail loudly on missing inputs.** No silent defaults outside
   argparse (a silent world_version=1 once evaluated a v2 encoder on
   v1 physics). Trainers refuse empty demo dirs (three orphaned
   trainings once ran base-only, silently, at full GPU). Guards that
   refuse are the reason defects cost dollars instead of wrong
   conclusions.
7. **Required-arg drift is a preflight class.** Chains that drive CLIs
   must diff each CLI's required args (from --help) against their
   invocations at preflight — three separate crash-relaunch cycles in
   one night came from args added after the chain was written.
8. **Never edit or rsync a script a remote bash is executing** (bash
   re-reads the file mid-run). Fixture-run every chain path (success,
   kill, audit-fail, resume, wind-down) BEFORE the box launches;
   set -euEo pipefail + ERR-trap sentinel; beware `ls glob | wc -l`
   (dies on success under pipefail) and `cmd | head -1` (SIGPIPE race
   — use `sed -n 1p`).
9. **Serialize artifact fetches; trust the verified-N/N line, not exit
   codes. GPU class is reproduction scope** (A100 evals reproduced
   50/50 where H100 went 24/50 in the parent) — pin the class per
   read-lane and record it.
10. **Pre-register everything that gates:** design-of-record before
    build, amendment log with dates, bars + kill conditions committed
    before launch, budget cap at the launch gate with wind-down armed
    at 90% (here, since 2026-11-07: a budget CHECK and a warning at
    90%, no automatic wind-down — SPEC §4), verdicts DERIVED from cells by a tested layer (fixture
    matrices include MIXED cases), and priced negatives honored as
    results. This is what made the parent's negatives findings.
11. **Grep the research folder before designing a probe** — the answer
    is often already written down. That rule is why this folder ships
    with the parent's mechanism docs on day one.

## C. What NOT to import

- The certification/monitor/adoption stack (parent product, not ours).
- Fine-perception machinery (256px, detectors, cm-level claims).
- The plan/scaffold/grammar seams — their absence is this project's
  premise; scripted logic only in R0 teachers and evaluation truth.
- The parent's schemas/checkpoints/code as dependencies. Copy IDEAS,
  reimplement small. (Determinism is per code version; cross-project
  artifact reuse is a provenance trap.)
