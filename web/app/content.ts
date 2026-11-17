/**
 * ALL user-facing copy for the viewer. To show a different model later,
 * edit this data (and re-export the manifest), not the components.
 * Every lab number on the page lives in the LAB block below. The copy of
 * the /model write-up lives in app/model/content.ts (it reads LAB and the
 * moved DETAILS sentences from here).
 */

import { C, WORLD_VERSION } from "../lib/scenes";
import { NEVER_TRAINED, OBJ_COLOR_NAMES, Pairing, TILE_COLOR_NAMES }
  from "../lib/scenes4";

/* =========================================================================
 * LAB NUMBERS — the shipped pair (R8 Phase 4, the from-scratch retrain):
 * policy `p4_take_s0` (seed 0 of 3, the median) and System 2
 * `p4_lang_s0` (language seed 0, the median by SYS-2 trained rows).
 * 128 px world. Every figure below is the lab's measurement (R8 design
 * amendment #43); the sentences in DETAILS quote them. Nothing here is
 * computed by the page.
 * ======================================================================= */
export interface Frac { k: number; n: number }
export const fmtFrac = (f: Frac): string =>
  `${f.k.toLocaleString("en-US")} of ${f.n.toLocaleString("en-US")}`;
export const pct = (f: Frac): string => `${(100 * f.k / f.n).toFixed(1)}%`;
export const LAB = {
  // ---- the policy alone, instruction ids given directly ----------------
  /** this seed: trained instructions, 850 fresh scenes */
  singleTrained: { k: 848, n: 850 } as Frac,
  /** this seed: near-miss starts, trained instructions */
  nearMissTrained: { k: 173, n: 174 } as Frac,
  /** this seed: a tile colour never paired with that object in training */
  neverTile: { k: 128, n: 129 } as Frac,
  /** this seed: blue to the pedestal (never demonstrated; located in co-training) */
  neverBluePed: { k: 101, n: 101 } as Frac,
  /** this seed: shoved mid-episode, trained instructions */
  disturbedTrained: { k: 792, n: 850 } as Frac,
  /** three policy seeds pooled */
  pooledTrained: { k: 2544, n: 2550 } as Frac,
  pooledNearMiss: { k: 519, n: 522 } as Frac,
  pooledNeverTile: { k: 384, n: 387 } as Frac,
  pooledNeverBluePed: { k: 303, n: 303 } as Frac,
  // ---- the whole system (typed words -> System 2 -> policy) ------------
  /** shipped pair: trained instructions, fresh scenes + near-miss starts */
  systemSingle: { k: 1021, n: 1024 } as Frac,
  /** the same rows, the policy given the instruction ids directly */
  systemTok: { k: 1021, n: 1024 } as Frac,
  /** shipped pair, the same rows: said done when the lab's rule did not hold */
  systemFalseDone: { k: 1, n: 1024 } as Frac,
  /** two instructions in one sentence */
  systemTwo: { k: 255, n: 272 } as Frac,
  /** phrasings built from reference combinations never seen in training */
  systemNewPhrasing: { k: 691, n: 694 } as Frac,
  /** three language seeds pooled */
  pooledSystem: { k: 3062, n: 3072 } as Frac,
  pooledSystemTok: { k: 3063, n: 3072 } as Frac,
  pooledFalseDone: { k: 4, n: 3072 } as Frac,
  pooledTwo: { k: 765, n: 816 } as Frac,
  // ---- the language layer alone (shipped seed) -------------------------
  groundingTrained: { k: 2000, n: 2000 } as Frac,
  groundingHeldout: { k: 1986, n: 2000 } as Frac,
  /** done checks: 99.0% of 8,000 frames */
  doneAcc: "99.0%",
  doneN: 8000,
  questionAcc: { k: 2991, n: 3000 } as Frac,
  whatNow: { k: 2987, n: 3000 } as Frac,
};

export const SITE = {
  title: "toy-wm — policy viewer",
  heading: "toy-wm policy viewer",
  description:
    "Type an instruction and watch a learned robot policy carry it out "
    + "in a tiny 2D world, with a small language model deciding what you "
    + "meant and when the job is done, all running in your browser.",
  intro:
    "Two small learned models run live in your browser. A language model "
    + "reads one camera frame and your words: it works out which object "
    + "and which destination you mean, and later checks whether the job "
    + "is done. A controller then pushes, carries or places the object. "
    + "You can also ask questions about the scene. Nudge the object to "
    + "see how they cope.",
  modelLink: "How the model works",
};

/** The scene the page opens on: an EXAMPLE, labelled as such. Seed 35
 * (green block, pink ball; yellow and cyan tiles), pink -> cyan tile: a
 * pairing seen in training. Chosen for its colours only. */
export const EXAMPLE = {
  seed: "35",
  say: "put the pink ball on the cyan tile",
  note: "Example scene. Press New scene for a random one. Outcomes vary "
    + "from scene to scene; Details has the lab’s totals.",
};

export const TASK = {
  name: "Follow an instruction",
  code: "F4",
  goalLab: "System 2 grounds the words once (one or two clauses) into "
    + "(object colour, destination) pairs and writes them as a canonical "
    + "instruction; it names the next pair (the policy’s two instruction "
    + "tokens) and checks `is <colour> on <destination>` every 8 steps; "
    + "two yes answers in a row count, then it names the next pair or "
    + "`done`. After `done` the gripper holds still; success = the lab’s "
    + `tracker fires within ${2 * C.holdSteps} still steps (object within `
    + `${C.tolSuccess} u of the destination’s centre, settled, on top for `
    + `the pedestal, held ${C.holdSteps} steps; both pairs for two `
    + `clauses); budget ${C.tMax} steps (${C.tMaxTwoStage} for two)`,
};

/** A pair as the page writes it: `red → cyan`, `green → pedestal`. */
export const pairText = (oc: string, dw: string) => `${oc} → ${dw}`;
const pairingText = ([o, d]: Pairing) => pairText(OBJ_COLOR_NAMES[o],
  d < TILE_COLOR_NAMES.length ? TILE_COLOR_NAMES[d] : "pedestal");
export const NEVER_TRAINED_TEXT = NEVER_TRAINED.map(pairingText).join(", ");

/** The text box, the chips and the language-layer panel. */
export const LANG = {
  boxLabel: "Tell the robot what to do, or ask about the scene",
  boxPlaceholder: "put the red block on the cyan tile",
  run: "Run",
  chipsLabel: "Examples for this scene",
  chipKinds: { instruction: "Do", two: "Two steps", question: "Ask" },
  readAs: "Read as",
  unknownWords: (ws: string[]) => ws.length === 1
    ? `The language model does not know the word “${ws[0]}”. It only `
      + "knows the words of this world (about 130: colours, shapes, "
      + "tile, pedestal, left, right, put, move, place, push, and a few "
      + "question words), so nothing was run. Try one of the examples."
    : `The language model does not know these words: ${ws.map((w) =>
        `“${w}”`).join(", ")}. It only knows the words of this world, so `
      + "nothing was run. Try one of the examples.",
  unrouted: "Start an instruction with put, move, place or push, or a "
    + "question with is, can, what, where, how or which. Nothing was run.",
  routingNote: "An instruction starts with put, move, place or push; a "
    + "question with is, can, what, where, how or which. The language model has no separate switch for this: "
    + "the form of the sentence is the signal it was trained on.",
  panelTitle: "Language layer",
  understood: "Understood",
  understoodNone: "Nothing it can act on",
  trace: "Its working (the scene as it read it, step by step)",
  working: (p: string) => `Working on ${p}`,
  thinking: "Reading the scene…",
  doneChecks: "Done checks (every 8 steps)",
  doneCheckYes: "yes",
  doneCheckNo: "no",
  doneCheckHint: "Each mark is one check of “is it there yet?”. Two yes "
    + "answers in a row count; then it decides the next step.",
  endDone: "Done",
  endNone: "I can’t find that in this scene",
  endMalformed: "I could not make sense of that",
  endTimeout: "Ran out of time",
  truthTitle: "Lab rule check",
  truthDelivered: (yes: boolean) => yes
    ? "Delivered by the lab’s rule: yes"
    : "Delivered by the lab’s rule: no",
  truthTimeoutDone: "The lab’s rule held at some point during the run, "
    + "but the language layer never said done.",
  truthHint: "Computed from the simulator, not by either model: each "
    + `object within ${C.tolSuccess} u of its destination, settled (on top, `
    + `for the pedestal), for ${C.holdSteps} steps after it said done.`,
  truthAgainst: (p: string) => `Checked against what your words mean in `
    + `this scene: ${p}.`,
  truthAgainstGrounded: "Your words are outside the phrasings this page "
    + "can check by itself, so this checks what the model understood.",
  truthMismatch: (meant: string, got: string) => `Your words mean ${meant} `
    + `in this scene; the language model understood ${got}.`,
  truthNoCheck: "Nothing to check: it named something this scene does "
    + "not contain.",
  answer: "Answer",
  questionNoRun: "Questions are answered from the current frame; the "
    + "robot does not move.",
  heldout: "Never demonstrated in training",
  heldoutHint: "Training never included this pairing of object colour and "
    + `destination. The lab holds out four (${NEVER_TRAINED_TEXT}) to test `
    + "whether the policy can combine what it learned. See Details for how "
    + "often it manages.",
  nearMiss: "Start from a near miss",
  nearMissHint: "The object of the first instruction starts 7 to 12 units "
    + "from its destination (beside the pedestal, for the pedestal) "
    + "instead of far away.",
  nearMissNone: "No near-miss start here (it needs an instruction this "
    + "page can read in this scene, with a legal start), so the normal "
    + "scene is shown.",
  waiting: "Type an instruction or a question, or pick an example.",
  s2ms: (ms: number) => `last language call ${ms.toFixed(0)} ms`,
};

export const UI = {
  loadingModel: "Loading model…",
  loadingFiles: (done: number, total: number) =>
    `Loading model files (${done} of ${total})`,
  loadingLang: "Loading the language model…",
  running: "Running",
  paused: "Paused",
  timedOut: "Timed out",
  thinking: "Language model working",
  declared: (n: number) => `Said done at step ${n}`,
  refused: "Did not start",
  answered: "Answered",
  waiting: "Waiting for text",
  failed: "Error",
  retry: "Retry",
  newScene: "New scene",
  replay: "Replay",
  pause: "Pause",
  resume: "Resume",
  nudge: "Nudge it",
  nudgeHint: (lo: number, hi: number) => `Moves the object it is working `
    + `on ${lo} to ${hi} units off its destination (success needs it within `
    + `${C.tolSuccess}); the language layer then asks what to do next, `
    + "with the same instruction and a fresh time budget.",
  timeBar: "Time used",
  timeText: (t: number, max: number) => `step ${t} of ${max}`,
  advanced: "Advanced",
  seed: "Seed",
  load: "Load",
  seedHint: "The same seed always gives the same scene: layout, object "
    + "and tile colours.",
  distance: "Distance",
  loadError: "Could not load or run the model",
};

export const LEGEND = {
  heading: "What you are looking at",
  sideView: "A side view of a tiny world, 64 units wide; gravity pulls "
    + "things down.",
  items: {
    gripper: "Gripper: a white circle when open, an orange circle when "
      + "closed (gripping).",
    objects: "Objects: two per scene, each red, green, blue or pink (no "
      + "two alike), each a ball (circle) or a block (square).",
    pedestal: "Pedestal: a raised grey platform; an object sent there "
      + "must rest on top of it.",
    tiles: "Tiles: two strips painted on the ground, each yellow, "
      + "magenta, cyan or brown (no two alike). With the pedestal they "
      + "are the possible destinations; nothing in the scene marks which "
      + "one the instruction means.",
    ground: "Ground and side walls: grey. The background is near-black.",
  },
};

export const DETAILS = {
  heading: "Details for the curious",
  headline: "In the lab this model carries out a trained instruction on "
    + `${fmtFrac(LAB.singleTrained)} fresh scenes, and typed instructions `
    + `end to end on ${fmtFrac(LAB.systemSingle)}.`,
  modelLink: "How the model works: architecture, training and full results",
  contract: "Scenes, rendering and physics are bit-exact with the Python "
    + `lab (owned engine, PCG32 seed contract, world version ${WORLD_VERSION}), `
    + "and the success check is a tested twin of the lab’s. Policy "
    + "rollouts can diverge from the lab at NN-inference float level "
    + "(~1e-6 per call) at contact bifurcations — physics replay of "
    + "identical actions cannot.",
  resultsTitle: "How often it succeeds.",
  results: "The policy alone, given the instruction directly, is the "
    + "median of three training seeds. On "
    + `${LAB.singleTrained.n} fresh scenes with trained instructions it `
    + `succeeds ${fmtFrac(LAB.singleTrained)}; from near-miss starts `
    + `${fmtFrac(LAB.nearMissTrained)}. Pooled over the three seeds: `
    + `${fmtFrac(LAB.pooledTrained)} and ${fmtFrac(LAB.pooledNearMiss)} `
    + "near-miss.",
  heldoutTitle: "The never-demonstrated pairings",
  heldoutResults: ` (${NEVER_TRAINED_TEXT}). A tile colour never paired `
    + `with that object in a demonstration: ${fmtFrac(LAB.neverTile)} (three `
    + `seeds pooled: ${fmtFrac(LAB.pooledNeverTile)}). Blue to the pedestal: `
    + `${fmtFrac(LAB.neverBluePed)} (three seeds pooled: `
    + `${fmtFrac(LAB.pooledNeverBluePed)}). No demonstration shows any of `
    + "these four tasks. They are not unseen in every sense, though: "
    + "during training the policy is asked to locate the object and the "
    + "destination of every pairing in the scene, these four included, "
    + "without being shown the actions. The previous model on this page, "
    + "trained without that step, managed blue to the pedestal on 15 of "
    + "101.",
  robustTitle: "Disturbance.",
  robust: "Shoved mid-episode (objects shaken and the gripper’s actions "
    + "briefly overridden), trained instructions: "
    + `${fmtFrac(LAB.disturbedTrained)}, against ${fmtFrac(LAB.singleTrained)} `
    + "undisturbed. “Nudge it” is a milder version of the same test.",
  seedTitle: "This page’s model.",
  seed: "The policy is the median of three training seeds, on "
    + "128-pixel observations; the numbers above are that seed’s.",
  langTitle: "The language layer.",
  lang: "A small vision-language model (about 5 million parameters, "
    + "trained from scratch in the lab) reads one 128-pixel frame and a "
    + "short prompt, writes out its working (the objects, tiles and "
    + "pedestal it sees, with positions in whole units) and then an "
    + "answer. It knows only this world’s words. It is asked four kinds "
    + "of thing: which object and destination your words mean (once, at "
    + "the start), what to do next, whether an object is on its "
    + "destination yet, and your questions.",
  langResultsTitle: "How often it is right.",
  langResults: "On frames from the policy’s own evaluation episodes "
    + "(shipped language seed): words to object and destination "
    + `${fmtFrac(LAB.groundingTrained)} (phrasings like those in training), `
    + `${fmtFrac(LAB.groundingHeldout)} (combinations of phrasings never `
    + `trained); “is it done?” correct on ${LAB.doneAcc} of `
    + `${LAB.doneN.toLocaleString("en-US")} frames; questions about the `
    + `scene ${fmtFrac(LAB.questionAcc)}; “what now?” `
    + `${fmtFrac(LAB.whatNow)}.`,
  systemTitle: "The two together.",
  system: "The shipped pair, typed instruction to language layer to "
    + "policy, with the language layer also deciding when to stop. "
    + `Trained instructions, fresh scenes plus near-miss starts: `
    + `${fmtFrac(LAB.systemSingle)}, the same as feeding the policy the `
    + `instruction ids directly (${fmtFrac(LAB.systemTok)}). Said done when `
    + `the lab’s rule did not hold: ${fmtFrac(LAB.systemFalseDone)}; never said done when it held: 0; `
    + "wrong object or destination: 0. Two instructions in one sentence "
    + `(“… then …”): ${fmtFrac(LAB.systemTwo)} (${pct(LAB.systemTwo)}). `
    + "Phrasings built from reference combinations never seen in training: "
    + `${fmtFrac(LAB.systemNewPhrasing)}. Pooled over three language `
    + `seeds: ${fmtFrac(LAB.pooledSystem)} against `
    + `${fmtFrac(LAB.pooledSystemTok)} for direct instruction ids; false `
    + `done ${fmtFrac(LAB.pooledFalseDone)}, missed done 0 of `
    + `${LAB.pooledFalseDone.n.toLocaleString("en-US")}, wrong pair 0 of `
    + `${LAB.pooledFalseDone.n.toLocaleString("en-US")}; two instructions `
    + `${fmtFrac(LAB.pooledTwo)} (${pct(LAB.pooledTwo)}).`,
  langModel: "The language layer is the median of three language seeds "
    + "by trained rows of the whole-system test, final checkpoint.",
  routingTitle: "Instruction or question?",
  langCompute: "Browser compute: the language model writes one word per "
    + "pass and keeps what it has already read in a cache, so a done "
    + "check (three short passes) is quick; understanding an instruction "
    + "writes out the whole scene first and takes longer.",
  langHonest: "The lab rule check under the language panel comes from "
    + "the simulator, not from either model, so a wrong “done” shows up "
    + "as such. For instructions the page reads your words itself with "
    + "the same phrasing rules the training data used; words outside "
    + "them are checked against what the model understood.",
  tokens: "The instruction reaches the policy only as two token ids (the "
    + "object’s colour; the destination, a tile colour or the pedestal). "
    + "They steer the image encoder and the action decoder; nothing about "
    + "the goal is drawn in the image.",
  compute: "Browser compute: the policy replans every 8 steps with 10 "
    + "denoising passes (expect a short pause on phones). The sampling "
    + "noise uses the browser’s own random stream, so per-scene outcomes "
    + "differ from the lab census; the numbers above are the lab’s.",
  interactive: "“Nudge it”, the near-miss start and typed text are "
    + "interactive features of this page. Near-miss scenes use the lab’s "
    + "recovery-start construction (twinned and tested), but nudges, "
    + "this page’s random seeds and your own words are not part of any "
    + "lab census. After a nudge the language layer does not re-read "
    + "your words; it asks what to do next with the instruction it "
    + "already understood.",
  goalLab: "Lab wording of the task",
  provenance: "Checkpoint",
  langProvenance: "Language model",
  liveReadout: "Live readout",
};
