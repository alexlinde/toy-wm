# Verification sweep — Physical Intelligence & 1X Technologies (2026-07-31)

Single-agent online sweep (WebSearch/WebFetch, primary sources
preferred) run to ground Theses 4–5 of `PHYSICAL_AI_THESES.md`.
Everything below is source-linked; items the sweep could NOT confirm
are flagged. Confidence discipline follows the 2026-07-27 sweep files.

## Physical Intelligence

**Model lineage (all CONFIRMED, primary sources):**
- π0 — blog Oct 31 2024; arXiv 2410.24164 ("A Vision-Language-Action
  Flow Model for General Robot Control").
- FAST — arXiv 2501.09747 (DCT action tokenizer; autoregressive VLA
  training up to 5× faster than diffusion).
- π0.5 — arXiv 2504.16054 (open-world generalization; Apr 2025).
- Knowledge insulation — arXiv 2505.23705; NeurIPS 2025 poster.
- Real-Time Chunking — arXiv 2506.07339 (Black, Galliker, Levine;
  rev. Dec 2025).
- **π\*0.6 (correct name: pi-STAR-0.6)** — Nov 17–18 2025, arXiv
  2511.14759, "a VLA That Learns From Experience." RL recipe =
  **RECAP** (RL with Experience and Corrections via
  Advantage-conditioned Policies): demonstrations + real-time teleop
  corrections during autonomous execution + RL on autonomous rollouts.
  Headlines: ≥2× throughput on hardest tasks, ≥2× failure-rate cut;
  18 h uninterrupted espresso; 50 novel laundry items in an unseen
  home; 59 real factory boxes.
- **2026 arc (don't-miss, all confirmed via pi.website/blog):**
  Feb 24 "The Physical Intelligence Layer" (infra-layer positioning);
  Mar 3 **MEM** (arXiv 2603.03596 — multi-scale embodied memory,
  short-term video + long-term text-summarized, ~15-minute task
  horizon); Mar 19 **RL Token** (arXiv 2604.23073 — compact RL
  interface extracted from the VLA; lightweight online RL adapts in
  hours, up to 3× precision-subtask speedup, sometimes beats human
  teleop); Apr 16 **π0.7** ("steerable model with emergent
  capabilities" — compositional generalization, zero-shot
  cross-embodiment laundry on bimanual UR5e, ~1.2–1.6× specialist
  throughput). No blog posts indexed May–Jul 2026 (absence not
  conclusively verified).
- openpi releases π0 / π0-FAST / π0.5 base ckpts + fine-tune code
  (10k+ robot-hours pretraining); NO evidence π\*0.6/π0.7 weights
  released (absence of evidence, not a confirmed statement).

**Business:** $400M @ $2.4B post (Nov 2024; Bezos/OpenAI/Thrive/Lux/
Bond; after a Mar 2024 $70M seed). **$600M Series B @ $5.6B (Nov
20–21 2025, CapitalG-led)** — CONFIRMED (Bloomberg). Jul 2026:
reportedly in talks for ~$1B at >$11B — **reporting-stage only, NOT
closed**. **Jul 21 2026:** TechCrunch covered an "Anthropic acquiring
PI" rumor; Hausman denied internally; per The Information, Anthropic
and PI held acquisition talks in spring 2026 but **no deal resulted**
— any "PI is being acquired" framing is false as of this date.
Founders: Hausman (CEO), Levine, Finn (Research Lead), Ichter, Groom,
Esmail, Vuong. Black and Zhilinsky are senior technical staff (paper
leads), NOT founders.

## 1X Technologies

**Product/stack (CONFIRMED):**
- NEO consumer launch Oct 28 2025 — $20,000 Early Access or $499/mo
  (+$200 deposit); 10,000+ pre-orders in 5 days (first-year allocation
  sold out). Hayward "NEO Factory" (58k sq ft) at full-scale
  production Apr 30 2026; 10k units/yr capacity, 100k/yr target
  end-2027 (San Carlos second site planned). **No independently
  verified customer delivery as of mid-July 2026** — company guidance
  is "some this year, some later"; shipped operation is NOT
  autonomous (autonomy-in-training or Expert Mode teleop per task).
- **Redwood** (Jun 10 2025, primary): **160M-parameter** transformer
  VLA — ViT vision tokens + pretrained language embeddings + proprio
  (position/force) embeddings → **diffusion-policy action decoder**;
  controls locomotion AND manipulation jointly (bracing/leaning);
  runs fully onboard NEO's embedded GPU at **~5 Hz**; voice intent
  via an off-board speech-to-speech LLM.
- **1X World Model**: Sep 19 2024 blog — action-conditioned
  generative video model trained on fleet data, used to
  EVALUATE/rank policies without physical deployment; 1X World Model
  Challenge (github.com/1x-technologies/1xgpt); technical report
  arXiv 2510.07092; NVIDIA Cosmos-tokenizer partnership; "Sampling"
  track live ($10k prize), an "Evaluation" track (rank policies via
  WM) planned. **Jan 13 2026** (TechCrunch): updated "physics-based"
  world model — NEO "learns new tasks from video and text prompts"
  (currently basic tasks: air-fryer basket, toast, high-fives).
  **Jun 4 2026** (Forbes): **World Model Lab** launched; Sam Sinha
  (ex-Luma founding researcher) as Head of World Models; Børnich:
  "You can't fine-tune your way to AGI"; human-shaped embodiment →
  human web video transfer; early results targeted before end-2026.
- **Expert Mode**: 1X-employed remote operators teleoperate NEO via
  VR in scheduled sessions; every session is recorded/labeled and
  fed back into Redwood training (teleop = deliberate data flywheel).
  Privacy safeguards (blurring, no-go zones, US-based vetted
  operators, session indicators, 1 supervisor per 8 operators) are
  **company claims, not independently audited**.
- **Jul 9–17 2026**: next-gen tendon-driven hand — **25 DoF**
  (22 actuated + 3 wrist), force-controlled/backdrivable, forearm
  motors, fingertip tactile (slip/pressure); 20 lb kettlebell to
  grape-off-stem range; dedicated line targeting 10k hand units this
  year.

**Business:** $100M Series B Jan 2024 (EQT-led; Samsung NEXT, OpenAI
Startup Fund, Tiger) at reported $820M post. Sept 2025 reporting (The
Information): seeking up to **$1B at ≥$10B** — **NOT publicly
confirmed closed as of Jun 2026**. CAVEAT flagged by the sweep: the
1X ($1B@$10B, Sep 2025) and PI ($1B@$11B, Jul 2026) raise stories
read near-identically in secondary press — re-check which-company-
which-number against primary sources before any external citation.

## Flags for the brief

- Funding claims rest on press, not filings (no substantive SEC
  paperwork surfaced for either; EDGAR full-text worth a pass if
  primary documentation is ever needed).
- 1X delivery volumes and privacy safeguards: company claims only.
- PI/Anthropic: talks confirmed (spring 2026), deal did NOT happen.
