# research/ — provenance

The twelve `2026-07-*` / `2026-08-*` files were copied VERBATIM from
`~/dev/toy-jepa/research/` on 2026-08-20 (parent commit 5524398-era
tree) at toy-wm's founding. They are the mechanism/literature documents
that bear on this program — imitation gap & privileged teachers, policy
observation conditioning, the physical-AI landscape sweeps, the
pseudo-code diffs (RECAP, chunked-exec, π0.5 hierarchy, g1-f multitask,
WM-judge, DYNA-2), the π/1X claims verification, and the Generalist
GEN-0/1/1.5 sweep.

Internal references inside them (file paths, run dirs, round tags like
"G2-(ii)", "e3b") point at the PARENT repo's records — resolve them
there (`~/dev/toy-jepa`), not here.

Round-specific parent design docs (g2/g3/g4 designs, verdict audits,
confirmation passes) were deliberately NOT copied — their transferable
content is distilled in `../LEARNINGS.md`; their full text stays in the
parent as the record of truth.

New notes for THIS project start here, named `YYYY-MM-DD_<topic>.md`,
same conventions as the parent (full-text reads before design;
pseudo-code diff at design time; grep this folder before authoring any
probe).

**2026-11-07 (reopening):** six files copied VERBATIM from the parent's
`research/` at commit `8c8e5ef`: the three in-window literature sweeps
(`2026-11-07_sweep_{frontier_labs,world_models,policy_recipes}.md`),
the Traj-LeWM read, the parent's three-month review, and
`2026-11-07_toy_wm_review.md` — the first-principles review of THIS
project that reopened it (SPEC §7). Same rule as above: internal paths
resolve in the parent. The parent's `2026-11-07_code_inventory.md` was
not copied (parent-only cleanup map).

**This project's own records** (designs of record with their dated
amendment logs; each rung's headline numbers are in `../archive/vla/RESULTS.md`
for R0–R8 and `../RESULTS.md` from R9 on):
`2026-08-20_r0_design.md`, `…_r1_design.md`, `2026-08-21_r2_design.md`,
`…_r3_design.md`, `2026-08-22_r4_design.md`, `…_r45_design.md`,
`2026-08-22_r5_stepup_memo.md`, `2026-11-07_r6_design.md`,
`2026-11-10_r7_design.md` (+ `…_r7_plan.md`),
`2026-11-13_r7b_retrain_design.md`,
`2026-11-13_r7c_instruction_design.md`, `2026-11-14_r8_design.md`
(closes the VLA phase), `2026-11-17_r9_design.md` (world-model phase,
step 1; active); the web viewer's design is `2026-08-20_web_viewer_design.md`.
`artifacts/` holds each read's per-scene JSON with the script that
produced it, the job generators (`*_jobs.py`) and the box-side chain
scripts (`*.sh`).

**`artifacts/`** holds only the chains, job generators and readers of the
live system (`stku100_s0` + `r9t_lang_s2` + `r9t_slots_s0`): stage 1 of the
policy (`p4_*`, `r8_p4_*`), its data (`r9k_*`), the stacking round (`r9t_*`,
`r9u_replace_rule.py`) and what they import (`r9m_*`, `r9p_read.py`). Files
of closed rungs cited in the designs are at tag `wm-v2`
(`git show wm-v2:research/artifacts/<file>`), removed 2026-11-30.
`r0_sweep.json` is the record `toy_wm/world/constants.py` cites.
