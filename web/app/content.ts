/**
 * ALL user-facing copy for the viewer. To show a different model later,
 * edit this data (and re-export the manifest), not the components.
 * Every lab number on the page lives in the LAB block below.
 */

import { C, WORLD_VERSION } from "../lib/scenes";
import { NEVER_TRAINED, OBJ_COLOR_NAMES, Pairing, TILE_COLOR_NAMES }
  from "../lib/scenes4";

/* =========================================================================
 * LAB NUMBERS — PLACEHOLDERS (world v5).
 *
 * No world-v5 model has been trained yet: web/public/model holds a
 * throwaway smoke checkpoint that only pins the I/O contract. When the
 * deployed checkpoint has its census, fill every `null` below (k of n
 * from suite_f5_heldout_v1 / suite_f5_recovery_v1, 10-step sampler) and
 * the sentences in DETAILS pick them up. A `null` renders as PENDING.
 * ======================================================================= */
export interface Frac { k: number; n: number }
export const PENDING = "[pending]";
export const LAB = {
  /** one instruction, pairings seen in training (held-out census) */
  singleTrained: null as Frac | null,
  /** one instruction, the four never-trained pairings */
  singleHeldout: null as Frac | null,
  /** near-miss starts, pairings seen in training (recovery census) */
  nearMissTrained: null as Frac | null,
  /** near-miss starts, never-trained pairings */
  nearMissHeldout: null as Frac | null,
  /** one instruction under deliberate disturbance, trained pairings */
  disturbedTrained: null as Frac | null,
  /** one sentence on which checkpoint the page shows and its own totals */
  pageModel: null as string | null,
  // ---- System 2, the language layer (R8 amendments #9, #11-#13) --------
  /** grounding exact match, trained reference combinations (G-i) */
  groundingTrained: null as Frac | null,
  /** grounding exact match, held-out reference combinations (G-ii) */
  groundingHeldout: null as Frac | null,
  /** done accuracy (D-i) */
  doneAcc: null as Frac | null,
  /** question exact match (Q-i) */
  questionAcc: null as Frac | null,
  /** the system (language layer driving the policy), single instructions,
   * trained pairings (SYS-2, K = 2) */
  systemSingle: null as Frac | null,
  /** the same rows run by the policy alone with the instruction tokens */
  systemTok: null as Frac | null,
  /** two-step instructions, trained cells (S-iv) */
  systemTwo: null as Frac | null,
  /** episodes that ended on "done" without the lab's rule holding (S-ii) */
  systemFalseDone: null as Frac | null,
  /** one sentence on which System 2 checkpoint the page shows */
  langModel: null as string | null,
};

export function fmtFrac(f: Frac | null): string {
  return f === null ? PENDING : `${f.k} of ${f.n}`;
}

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
};

/** The scene the page opens on: an EXAMPLE, labelled as such. Seed 35
 * (green block, pink ball; yellow and cyan tiles), pink -> cyan tile: a
 * pairing seen in training, in two of the colours world v5 added. Chosen
 * for its colours only — re-pick it (and say why here) once the deployed
 * models are trained. */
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
const NEVER_TRAINED_TEXT = NEVER_TRAINED.map(pairingText).join(", ");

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
  contract: "Scenes, rendering and physics are bit-exact with the Python "
    + `lab (owned engine, PCG32 seed contract, world version ${WORLD_VERSION}), `
    + "and the success check is a tested twin of the lab’s. Policy "
    + "rollouts can diverge from the lab at NN-inference float level "
    + "(~1e-6 per call) at contact bifurcations — physics replay of "
    + "identical actions cannot.",
  resultsTitle: "How often it succeeds.",
  results: "The lab’s held-out scenes, 10-step sampler. One instruction, "
    + `on pairings seen in training: ${fmtFrac(LAB.singleTrained)}; from a `
    + `near-miss start: ${fmtFrac(LAB.nearMissTrained)}.`,
  heldoutTitle: "The never-demonstrated pairings",
  heldoutResults: `(${NEVER_TRAINED_TEXT}): ${fmtFrac(LAB.singleHeldout)} `
    + `as a single instruction, ${fmtFrac(LAB.nearMissHeldout)} from a near `
    + "miss.",
  robustTitle: "Disturbance.",
  robust: "Under deliberate disturbance (objects shaken and the "
    + "gripper’s actions briefly overridden), one instruction on trained "
    + `pairings: ${fmtFrac(LAB.disturbedTrained)}, against `
    + `${fmtFrac(LAB.singleTrained)} undisturbed. “Nudge it” is a milder `
    + "version of the same test.",
  seedTitle: "This page’s model.",
  seed: LAB.pageModel ?? PENDING,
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
  langResults: "On the lab’s held-out frames: words to object and "
    + `destination ${fmtFrac(LAB.groundingTrained)} (phrasings like those `
    + `in training), ${fmtFrac(LAB.groundingHeldout)} (combinations of `
    + `phrasings never trained); done checks ${fmtFrac(LAB.doneAcc)}; `
    + `questions ${fmtFrac(LAB.questionAcc)}.`,
  systemTitle: "The two together.",
  system: "The lab’s held-out scenes, single instructions on trained "
    + `pairings: ${fmtFrac(LAB.systemSingle)} with the language layer in `
    + `charge, against ${fmtFrac(LAB.systemTok)} for the policy alone `
    + "given the instruction tokens directly. Two-step instructions: "
    + `${fmtFrac(LAB.systemTwo)}. Said done when the lab’s rule did not `
    + `hold: ${fmtFrac(LAB.systemFalseDone)}.`,
  langModel: LAB.langModel ?? PENDING,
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
