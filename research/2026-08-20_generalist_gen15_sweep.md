# Generalist AI sweep — GEN-0 → GEN-1 → GEN-1.5 (2026-08-20)

Closes the coverage gap named in `research/2026-08-11_physical_ai_sweep.md`
("Generalist AI / Sunday Robotics: no hits — coverage gap, not absence";
"unswept in practice"). Prompted by the GEN-1.5 announcement (week of
2026-08-17). Sources: the company's own blog posts (primary), plus press
coverage; no peer-reviewed papers — these are lab reports with numbers,
read accordingly.

## The release trail

- **GEN-0 (2025-11-04, blog "Embodied Foundation Models That Scale with
  Physical Interaction"):** 10B+ param multimodal model; **270,000+ hours**
  real-world dexterous manipulation ("data engine": homes, warehouses,
  factories); "Harmonic Reasoning" — asynchronous continuous-time
  think-and-act (no plan-then-execute boundary; cf. our G3 runtime-reactive
  split, which is the same conclusion from the opposite direction).
  Claimed **scaling laws**: power-law in downstream POST-TRAINING error vs
  model size and pretraining data; a **phase transition ≈7B params** below
  which models "ossify" (stop absorbing data). Note the dependent variable:
  post-training error, not zero-shot success — the claim is that scale buys
  ADAPTABILITY.
- **GEN-1 (2026-04-02, blog "Scaling Embodied Foundation Models to
  Mastery"):** the commercialization release; speed benchmarks (box
  assembly 12.1 s vs ~34 s for GEN-0 and π0 on identical boxes).
- **GEN-1.5 (2026-08, blog "Embodied Foundation Models are One-Shot
  Learners"):** the **physical prompt** — a 3–12 s sensorimotor sequence
  (sensor data + action trajectories) inserted into a 30 s context window;
  the pretrained model attempts the demonstrated task with ZERO gradient
  updates. 100 Hz action output. Numbers: one-shot in-context **59% ±10**
  over 10 short-horizon tasks (jars, zippers, wallets); few-shot **83% ±9**
  after 10 gradient steps on ~5 min (~50 demos); one-step adaptation 66.5%
  from one minute. Demos transfer from SIMULATION (no sim in pretraining)
  and from BARE HUMAN HANDS watched through the robot's cameras. Emergence
  story: nothing trained for ICL (no meta-learning loop, no auxiliary
  objective) — hypothesized to emerge from burstiness/Zipfian structure of
  physical data at scale. Admitted limits: tasks simple/short-horizon;
  prompted skills "more brittle than finetuned"; "we do not yet see where
  that curve asymptotes."

## Mapping onto this program (assessment, not a design)

1. **A THIRD consolidation-mechanism family, untested here.** The distill
   saga excluded seven mechanisms across off-policy distillation and (G4)
   on-policy relabel; RL is parked. GEN-1.5's mechanism — the demo TAPE as
   a runtime conditioning input, no weight updates — is orthogonal to all
   seven. Toy-scale form: a prompt-conditioned policy consuming one
   winning-specialist tape per scene (the tapes exist; the router already
   picks the winner). It sidesteps exactly what killed G4: no corpus
   admixture, no val-split coupling, no per-task retraining.
2. **The emergence claim does NOT transfer to toy scale.** Their ICL
   emerged at 270k hours / 10B params; our corpora are ~10^3 episodes and
   trunks are h512. A toy version must TRAIN for prompt-conditioning
   explicitly (their few-shot mode is the honest analog, not the
   headline). That is a designed experiment with a real training bill —
   recorded, not scheduled.
3. **"Brittle vs finetuned" is our stabilizes-but-caps signature** (G1-(f)
   task-token arm; G2-(ii) scaffolding read) at frontier scale — worth
   citing if a prompt-conditioning round is ever designed: expect the
   variance-compression-with-ceiling shape.
4. **10-steps-on-5-minutes** is the sample-efficiency-curve open item
   (G1-(f) unfunded half) measured by a frontier lab; their result says
   the interesting regime is TINY (minutes, not hours).
5. **Human-hands-as-demo** is the UI correction-capture escalation channel
   (recorded-unscheduled since e3d) — frontier evidence the channel shape
   is right.
6. **Thesis-document status:** Generalist AI now swept; the frontier-stack
   list in SPEC §1 remains Skild/PI-Walden-shaped. Whether GEN-1.5's
   in-context form joins the replication targets is a USER decision at the
   next gate — it would re-open a consolidation-adjacent lane the program
   just closed as a priced negative, under a different mechanism.

## Sources

- https://generalistai.com/blog/gen-1.5 (primary, read in full via fetch)
- https://generalistai.com/blog/nov-04-2025-GEN-0
- https://generalistai.com/blog/apr-02-2026-GEN-1
- https://the-decoder.com/gen-1-5-generalist-ai-teaches-robots-new-tasks-from-a-single-demo/
- https://www.therobotreport.com/generalist-introduces-gen-1-general-purpose-model-for-physical-ai/
- https://www.humanoidsdaily.com/news/generalist-ai-unveils-gen-0-claims-scaling-laws-for-robotics-backed-by-270-000-hours-of-real-world-data
