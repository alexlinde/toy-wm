/**
 * ALL user-facing copy for the viewer. To show a different model later,
 * edit this data (and re-export the manifest), not the components.
 * Every lab number on the page lives in the LAB block below. The copy of
 * the /model write-up lives in app/model/content.ts (it reads LAB and the
 * moved DETAILS sentences from here).
 */

import { C, WORLD_VERSION } from "../lib/scenes";
import { PAGE_TIME_FACTOR } from "../lib/loop";
import {
  DEST_OBJ, NEVER_TRAINED, OBJ_COLOR_NAMES, Pairing, TILE_COLOR_NAMES,
} from "../lib/scenes4";

/* =========================================================================
 * LAB NUMBERS — the shipped models: policy `stku100_s0` (seed 0 of 3, the
 * median by trained rows; R8 Phase 4's stage 1, then a 100,000-step
 * stage 2 with the takeover, pedestal-start, stack and unstacking sets:
 * R9 design amendments #44, #45, #48, #50, #52; lab directory
 * runs/r9u/{pol,census}/stk100_s0), language layer `r9t_lang_s2` (seed 2
 * of 3; chosen in #50 as the only seed meeting every bar of #44, and it
 * meets every bar again on this policy's episodes: R9 #46, #50, #53) and
 * predictor `r9t_slots_s0` (R9 #46, #47). 128 px world v6. Every figure
 * below is the lab's measurement (policy alone: R9 #52,
 * runs/r9u/page_policy_numbers.json; language layer alone: R9 #53,
 * runs/r9t/fin/read_lang.json; whole system: R9 #53,
 * runs/r9t/fin/read_system.json); the sentences in DETAILS quote them.
 * Nothing here is computed by the page.
 * ======================================================================= */
export interface Frac { k: number; n: number }
export const fmtFrac = (f: Frac): string =>
  `${f.k.toLocaleString("en-US")} of ${f.n.toLocaleString("en-US")}`;
export const pct = (f: Frac): string => `${(100 * f.k / f.n).toFixed(1)}%`;
export const LAB = {
  // ---- the policy alone, instruction ids given directly ----------------
  /** this seed: trained instructions, 850 fresh scenes */
  singleTrained: { k: 845, n: 850 } as Frac,
  /** this seed: near-miss starts, trained instructions */
  nearMissTrained: { k: 174, n: 174 } as Frac,
  /** this seed: a tile colour never paired with that object in training */
  neverTile: { k: 128, n: 129 } as Frac,
  /** this seed: blue to the pedestal (never demonstrated; located in co-training) */
  neverBluePed: { k: 101, n: 101 } as Frac,
  /** this seed: shoved mid-episode, trained instructions */
  disturbedTrained: { k: 787, n: 850 } as Frac,
  /** three policy seeds pooled */
  pooledTrained: { k: 2538, n: 2550 } as Frac,
  pooledNearMiss: { k: 522, n: 522 } as Frac,
  pooledNeverTile: { k: 383, n: 387 } as Frac,
  pooledNeverBluePed: { k: 301, n: 303 } as Frac,
  pooledDisturbed: { k: 2364, n: 2550 } as Frac,
  /** this seed: the instructed object starts on top of the pedestal, a
   * tile as destination (every pairing, trained or not) */
  pedStart: { k: 691, n: 720 } as Frac,
  pooledPedStart: { k: 2092, n: 2160 } as Frac,
  // ---- stacking, the policy alone (R9 #52, this seed) -------------------
  /** put the object on the other one (a block), 600 fresh scenes */
  stack: { k: 592, n: 600 } as Frac,
  /** the same instructions, shoved mid-episode */
  stackDisturbed: { k: 462, n: 600 } as Frac,
  /** stacking with the base parked on a tile or the pedestal */
  stackParked: { k: 512, n: 542 } as Frac,
  /** stacking with the object to move against a side wall */
  stackWall: { k: 336, n: 348 } as Frac,
  /** stacking with the object to move on the pedestal */
  stackOnPed: { k: 532, n: 600 } as Frac,
  pooledStack: { k: 1782, n: 1800 } as Frac,
  pooledStackDisturbed: { k: 1472, n: 1800 } as Frac,
  pooledStackParked: { k: 1563, n: 1626 } as Frac,
  pooledStackWall: { k: 1017, n: 1044 } as Frac,
  pooledStackOnPed: { k: 1633, n: 1800 } as Frac,
  // ---- the whole system (typed words -> System 2 -> policy) ------------
  // runs/r9t/fin/read_system.json (R9 #53), both sides on the GPU box;
  // this pair = language seed 2 with policy seed 0.
  /** this pair: trained instructions, fresh scenes + near-miss starts */
  systemSingle: { k: 1018, n: 1024 } as Frac,
  /** the same rows, the policy given the instruction ids directly
   * (singleTrained + nearMissTrained above) */
  systemTok: { k: 1019, n: 1024 } as Frac,
  /** this pair, the same rows: said done when the lab's rule did not hold */
  systemFalseDone: { k: 1, n: 1024 } as Frac,
  /** two instructions in one sentence */
  systemTwo: { k: 249, n: 272 } as Frac,
  /** phrasings built from reference combinations never seen in training */
  systemNewPhrasing: { k: 687, n: 694 } as Frac,
  /** a stack instruction typed, 600 fresh stack scenes (the policy given
   * the ids directly: the same 592) */
  systemStack: { k: 592, n: 600 } as Frac,
  /** the same, phrasings never seen in training */
  systemStackNewPhrasing: { k: 592, n: 600 } as Frac,
  /** three language seeds pooled */
  pooledSystem: { k: 3054, n: 3072 } as Frac,
  pooledSystemTok: { k: 3057, n: 3072 } as Frac,
  pooledFalseDone: { k: 3, n: 3072 } as Frac,
  pooledTwo: { k: 750, n: 816 } as Frac,
  pooledNewPhrasing: { k: 2055, n: 2082 } as Frac,
  pooledSystemStack: { k: 1776, n: 1800 } as Frac,
  // ---- harder starts, the policy alone (R9 #52, this seed) --------------
  /** the instructed object starts against a side wall */
  wallStart: { k: 577, n: 606 } as Frac,
  /** unstacking: the instructed object starts resting on top of the other
   * one, a tile or the pedestal as destination */
  stackedStart: { k: 1053, n: 1080 } as Frac,
  pooledStackedStart: { k: 3172, n: 3240 } as Frac,
  /** the other object starts resting on top of the instructed one */
  underStart: { k: 911, n: 1080 } as Frac,
  // ---- the language layer alone (shipped seed; R9 #53,
  //      runs/r9t/fin/read_lang.json: frames from the census episodes of
  //      the shipped policy's three seeds and two teacher test sets of
  //      two-instruction episodes) ----
  groundingTrained: { k: 1999, n: 2000 } as Frac,
  groundingHeldout: { k: 1980, n: 2000 } as Frac,
  /** done checks: 7,912 of 8,000 frames */
  doneAcc: "98.9%",
  doneN: 8000,
  questionAcc: { k: 2982, n: 3000 } as Frac,
  whatNow: { k: 2990, n: 3000 } as Frac,
  /** instructions whose destination is the other object (some of them
   * must be refused, some name something absent): trained phrasings */
  stackGroundTrained: { k: 1969, n: 2000 } as Frac,
  /** the same, combinations of phrasings never trained */
  stackGroundHeldout: { k: 1961, n: 2000 } as Frac,
  /** of those, the ones that must be refused: said `cannot` */
  refusals: { k: 839, n: 855 } as Frac,
  /** "is it done?" for a stack */
  stackDone: { k: 4000, n: 4000 } as Frac,
  /** "what now?" with stack instructions */
  stackWhatNow: { k: 2999, n: 3000 } as Frac,
  /** "where is" asked of an object resting on the other one */
  whereOnObject: { k: 1000, n: 1000 } as Frac,
  /** "what is on the pedestal / the tile / the object" */
  whatOn: { k: 1503, n: 1503 } as Frac,
  /** "is the … on …" */
  isOn: { k: 1497, n: 1497 } as Frac,
  // ---- the forecast (R9 #46, #47: world model `slots` seed 0, from pixels)
  /** the predictor the page runs (its manifest id) */
  wmId: "r9t_slots_s0",
};

export const SITE = {
  title: "toy-wm — policy viewer",
  heading: "toy-wm policy viewer",
  description:
    "Type an instruction and watch a learned robot policy carry it out "
    + "in a tiny 2D world, with a small language model deciding what you "
    + "meant and when the job is done, all running in your browser.",
  modelLink: "How the model works",
};

/** The scene the page opens on. Seed 35 (green block, pink ball; yellow
 * and cyan tiles), pink -> cyan tile: a pairing seen in training. Chosen
 * for its colours only. */
export const EXAMPLE = {
  seed: "35",
  say: "put the pink ball on the cyan tile",
};

export const TASK = {
  name: "Follow an instruction",
  code: "F4",
  goalLab: "System 2 grounds the words once (one or two clauses) into "
    + "(object colour, destination) pairs and writes them as a canonical "
    + "instruction; it names the next pair (the policy’s two instruction "
    + "tokens) and checks `is <colour> on <destination>` every 8 steps; "
    + "two yes answers in a row count, then it names the next pair or "
    + "`done` (or refuses: `none`, or `cannot` for a stack that is not "
    + "allowed). After `done` the gripper holds still; success = the lab’s "
    + `tracker fires within ${2 * C.holdSteps} still steps (object within `
    + `${C.tolSuccess} u of the destination’s centre, settled, on top for `
    + `the pedestal; on the other object: centre within ${C.blockHalf} u of `
    + "the block’s, resting on its top, both horizontally settled; held "
    + `${C.holdSteps} steps; both pairs for two clauses); budget on this page `
    + `${PAGE_TIME_FACTOR * C.tMax} steps (${PAGE_TIME_FACTOR * C.tMaxTwoStage} for two); `
    + `the lab’s tests allow ${C.tMax} (${C.tMaxTwoStage})`,
};

/** A pair as the page writes it: `red → cyan`, `green → pedestal`, and a
 * stack `green → on red`. */
export const pairText = (oc: string, dw: string) =>
  (OBJ_COLOR_NAMES as readonly string[]).includes(dw) ? `${oc} → on ${dw}`
    : `${oc} → ${dw}`;
const pairingText = ([o, d]: Pairing) => pairText(OBJ_COLOR_NAMES[o],
  d < TILE_COLOR_NAMES.length ? TILE_COLOR_NAMES[d] : "pedestal");
export const NEVER_TRAINED_TEXT = NEVER_TRAINED.map(pairingText).join(", ");

/** The conversation with the language layer: transcript, text box and
 * chips. */
export const LANG = {
  boxLabel: "Tell the robot what to do, or ask about the scene",
  boxPlaceholder: "put the red block on the cyan tile",
  run: "Send",
  chipsLabel: "Examples for this scene",
  chipKinds: { instruction: "Do", two: "Two steps", question: "Ask" },
  you: "You (as the language model read it)",
  model: "Language model",
  queued: "Waiting",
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
  panelTitle: "Language layer",
  logLabel: "Conversation with the language layer",
  understoodNone: "Nothing it can act on",
  /** under a call that answered `cannot`: the reason step the model wrote
   * in its working, quoted, then a plain line on the rule */
  cannotSaid: (step: string) => `Its reason: “${step}”.`,
  cannotNoReason: "Its working gives no reason.",
  cannotWhy: {
    twice: "An object can’t be put on top of itself.",
    ball: "Nothing can rest on a ball; only a block has a flat top.",
    order: "In two steps, a block goes somewhere first, then the other "
      + "object goes on top of it.",
  },
  working: (p: string) => `Working on ${p}`,
  thinking: "Reading the scene…",
  callTitles: {
    grounding: "Reading your instruction",
    whatnow: "Choosing what to do next",
    question: "Answering your question",
    /** a typed `is <colour> on <destination>`: the done check's form */
    questionDone: "Answering: is it there? (the done check)",
  },
  callDone: "Checking: is it there yet?",
  checkStep: (t: number) => `step ${t}`,
  input: "In",
  output: "Out",
  frameAlt: "The camera frame the language model was given",
  endDone: "Model: done",
  endNone: "Model: can’t find that in this scene",
  endCannot: "Model: that can’t be done",
  endMalformed: "Model: could not make sense of that",
  endTimeout: "Ran out of time",
  endReplaced: "Stopped: a new instruction took over from here",
  endMoved: "Stopped: you moved an object (below)",
  endTookOver: "Stopped: you took over",
  moved: (oc: string, shape: string) => `You moved the ${oc} ${shape}.`,
  movedRestart: "Same instruction, fresh time budget.",
  /** a demonstration: its first line, its end line, where it was kept */
  tookOver: (p: string) => `You took over: ${p}`,
  demoEnd: (n: number) => `Demonstration: ${n} ${n === 1 ? "step" : "steps"}`,
  demoSaved: (n: number) => `Saved (${n} in this browser)`,
  demoSavedVisit: (n: number) => `Saved (${n}, for this visit only)`,
  demoDiscarded: "Demonstration discarded",
  /** after the end line: the model's claim against the simulator */
  verdict: {
    verified: "Verified",
    notDelivered: "Not delivered",
    pending: "Verifying…",
    cut: "Not verified: you moved an object first",
    cutTookOver: "Not verified: you took over first",
    uncheckable: "Can’t be verified: it named something this scene does "
      + "not contain",
    lateDone: "Delivered, but the model never said done",
  },
  verdictHint: "Checked against the simulator’s true positions, not by "
    + "either model.",
  truthMismatch: (meant: string, got: string) => `Your words mean ${meant} `
    + `in this scene; the language model understood ${got}.`,
  waiting: "Type an instruction or a question, or pick an example. Each "
    + "message acts on the scene as it is now.",
  s2ms: (ms: number) => `last language call ${ms.toFixed(0)} ms`,
};

export const UI = {
  loadingModel: "Loading model…",
  loadingFiles: (done: number, total: number) =>
    `Loading model files (${done} of ${total})`,
  running: "Running",
  paused: "Paused",
  timedOut: "Timed out",
  thinking: "Language model working",
  declared: (n: number) => `Said done at step ${n}`,
  refused: "Did not start",
  answered: "Answered",
  held: "Object held",
  settling: "Settling",
  waiting: "Waiting for text",
  failed: "Error",
  retry: "Retry",
  newScene: "New scene",
  resetScene: "Reset scene",
  pause: "Pause",
  resume: "Resume",
  takeOver: "Take over",
  finish: "Finish",
  discard: "Discard",
  gripClose: "Close grip",
  gripOpen: "Open grip",
  /** the demonstration buttons' accessible group name */
  demoGroup: "Demonstration",
  demonstrating: "Demonstrating",
  demoLabel: (p: string) => `Demonstrating ${p}`,
  gripClosed: "Grip closed",
  gripOpened: "Grip open",
  downloadDemos: (n: number) => `Download demonstrations (${n})`,
  clearDemos: "Clear demonstrations",
  clearDemosConfirm: (n: number) => `Delete the ${n} saved `
    + `${n === 1 ? "demonstration" : "demonstrations"} from this browser?`,
  timeBar: "Time used",
  timeText: (t: number, max: number) => `step ${t} of ${max}`,
  advanced: "Advanced",
  seed: "Seed",
  load: "Load",
  seedHint: "The same seed always gives the same scene: layout, object "
    + "and tile colours.",
  sceneRole: "scene",
  sceneHelp: "Drag an object to move it. With the keyboard: Space picks "
    + "up an object (press it again for the other one), the arrow keys "
    + "move it (hold Shift for bigger steps), Enter puts it down.",
  sceneHelpDemo: "You are driving the gripper. Press and hold on the "
    + "scene to move it toward that point. With the keyboard: the arrow "
    + "keys move it (hold Shift to go slowly), Space closes or opens the "
    + "grip.",
  pickedUp: (oc: string, shape: string) => `Picked up the ${oc} ${shape}.`,
  putDown: (oc: string, shape: string) => `Put down the ${oc} ${shape}.`,
  loadError: "Could not load or run the model",
  worldModel: "World model",
  /** the small label before the live line under the scene */
  worldModelTag: "World model",
  forecastUnavailable: "The world model could not be loaded.",
  /** the live line at each re-plan; dest is a tile colour id, DEST_PED or
   * DEST_OBJ (a stack: `base` names the base, e.g. "green block"); the
   * distance is horizontal (recipe/stack_goal.md) */
  worldModelLive: (k: number, chosen: number, dist: number, dest: number,
                   base: string | null) =>
    `${k} plans · chose plan ${chosen + 1} · predicted ${dist.toFixed(1)} `
    + `units from ${dest < TILE_COLOR_NAMES.length
      ? `the ${TILE_COLOR_NAMES[dest]} tile`
      : dest === DEST_OBJ ? `the ${base}` : "the pedestal"}`,
};

export const LEGEND = {
  /** the label of the collapsed section */
  heading: "What’s in the scene",
  items: {
    gripper: "Gripper: a white circle when open, an orange circle when "
      + "closed (gripping).",
    objects: "Objects: two per scene, each red, green, blue or pink (no "
      + "two alike), each a ball (circle) or a block (square). A block has "
      + "a flat top, so either object can rest on a block; nothing rests "
      + "on a ball. Drag one to move it, or put it down on a block.",
    pedestal: "Pedestal: a raised grey platform; an object sent there "
      + "must rest on top of it.",
    tiles: "Tiles: two strips painted on the ground, each yellow, "
      + "magenta, cyan or brown (no two alike). With the pedestal they "
      + "are the possible destinations; nothing in the scene marks which "
      + "one the instruction means.",
    ground: "Ground and side walls: grey. The background is near-black.",
  },
};

/** Sentences the /model write-up uses (app/model/content.ts), and the
 * labels of the readout at the bottom of the main page. */
export const DETAILS = {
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
    + "without being shown the actions.",
  pedStartTitle: "Starting on the pedestal.",
  pedStart: "With the object to move starting on top of the pedestal and "
    + `a tile as its destination: ${fmtFrac(LAB.pedStart)} (three seeds `
    + `pooled: ${fmtFrac(LAB.pooledPedStart)}).`,
  robustTitle: "Disturbance.",
  robust: "Shoved mid-episode (objects shaken and the gripper’s actions "
    + "briefly overridden), trained instructions: "
    + `${fmtFrac(LAB.disturbedTrained)}, against ${fmtFrac(LAB.singleTrained)} `
    + `undisturbed (three seeds pooled: ${fmtFrac(LAB.pooledDisturbed)}). `
    + "Dragging an object on the main page while the robot works is a "
    + "hands-on version of the same test.",
  stackTitle: "Stacking.",
  stack: "Putting the object on the other one (a block), on "
    + `${LAB.stack.n} fresh scenes: ${fmtFrac(LAB.stack)} (three seeds pooled: `
    + `${fmtFrac(LAB.pooledStack)}). It is weaker when shoved mid-episode, `
    + `${fmtFrac(LAB.stackDisturbed)} (pooled ${fmtFrac(LAB.pooledStackDisturbed)}), `
    + "and from awkward starts: with the block it goes on parked on a tile "
    + `or the pedestal ${fmtFrac(LAB.stackParked)} (pooled `
    + `${fmtFrac(LAB.pooledStackParked)}), with the object against a side `
    + `wall ${fmtFrac(LAB.stackWall)} (pooled ${fmtFrac(LAB.pooledStackWall)}), `
    + `with the object on the pedestal ${fmtFrac(LAB.stackOnPed)} (pooled `
    + `${fmtFrac(LAB.pooledStackOnPed)}).`,
  unstackTitle: "Taking a stack apart.",
  unstack: "With the object to move resting on top of the other one and a "
    + `tile or the pedestal as its destination: ${fmtFrac(LAB.stackedStart)} `
    + `(three seeds pooled: ${fmtFrac(LAB.pooledStackedStart)}). With the `
    + "other object resting on top of the one to move: "
    + `${fmtFrac(LAB.underStart)}.`,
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
    + "the start; or that what they ask cannot be done), what to do next, "
    + "whether an object is on its destination yet, and your questions.",
  langResultsTitle: "How often it is right.",
  langResults: "On frames from the policy’s own evaluation episodes "
    + "(shipped language seed): words to object and destination "
    + `${fmtFrac(LAB.groundingTrained)} (phrasings like those in training), `
    + `${fmtFrac(LAB.groundingHeldout)} (combinations of phrasings never `
    + `trained); “is it done?” correct on ${LAB.doneAcc} of `
    + `${LAB.doneN.toLocaleString("en-US")} frames; questions about the `
    + `scene ${fmtFrac(LAB.questionAcc)}; “what now?” `
    + `${fmtFrac(LAB.whatNow)}. Instructions that put one object on the `
    + "other (including ones it must refuse and ones that name something "
    + `the scene lacks): ${fmtFrac(LAB.stackGroundTrained)} (trained `
    + `phrasings), ${fmtFrac(LAB.stackGroundHeldout)} (combinations never `
    + "trained); of the ones that must be refused (a ball as the base, the "
    + "same object twice, two steps not in the form “A somewhere, then B "
    + `on A”), refused ${fmtFrac(LAB.refusals)}. For stacks: “is it done?” `
    + `${fmtFrac(LAB.stackDone)}, “what now?” ${fmtFrac(LAB.stackWhatNow)}. `
    + `“What is on …?” ${fmtFrac(LAB.whatOn)}; “is the … on …?” `
    + `${fmtFrac(LAB.isOn)}; “where is” for an object resting on the other `
    + `${fmtFrac(LAB.whereOnObject)}.`,
  systemTitle: "The two together.",
  system: "The shipped pair, typed instruction to language layer to "
    + "policy, with the language layer also deciding when to stop. "
    + `Trained instructions, fresh scenes plus near-miss starts: `
    + `${fmtFrac(LAB.systemSingle)}, against ${fmtFrac(LAB.systemTok)} `
    + "when the policy is fed the instruction ids directly (the "
    + "policy-alone figures above); the one scene of difference is a false "
    + "done. Said done when "
    + `the lab’s rule did not hold: ${fmtFrac(LAB.systemFalseDone)}; never said done when it held: 0; `
    + "wrong object or destination: 0. Two instructions in one sentence "
    + `(“… then …”): ${fmtFrac(LAB.systemTwo)} (${pct(LAB.systemTwo)}). `
    + "Phrasings built from reference combinations never seen in training: "
    + `${fmtFrac(LAB.systemNewPhrasing)}. A typed stack instruction: `
    + `${fmtFrac(LAB.systemStack)}, the same as with direct ids, and `
    + `${fmtFrac(LAB.systemStackNewPhrasing)} with unfamiliar phrasings; no `
    + "false done, wrong pair or refusal on those scenes. Pooled over three "
    + `language seeds: ${fmtFrac(LAB.pooledSystem)} against `
    + `${fmtFrac(LAB.pooledSystemTok)} for direct instruction ids; false `
    + `done ${fmtFrac(LAB.pooledFalseDone)}, missed done 0 of `
    + `${LAB.pooledFalseDone.n.toLocaleString("en-US")}, wrong pair 0 of `
    + `${LAB.pooledFalseDone.n.toLocaleString("en-US")}; two instructions `
    + `${fmtFrac(LAB.pooledTwo)} (${pct(LAB.pooledTwo)}); unfamiliar `
    + `phrasings ${fmtFrac(LAB.pooledNewPhrasing)}; stacking `
    + `${fmtFrac(LAB.pooledSystemStack)}.`,
  langModel: "The language layer is one of three language seeds and "
    + "meets every accuracy bar the lab set before testing (final "
    + "checkpoint).",
  langCompute: "Browser compute: the language model writes one word per "
    + "pass and keeps what it has already read in a cache, so a done "
    + "check (three short passes) is quick; understanding an instruction "
    + "writes out the whole scene first and takes longer.",
  tokens: "The instruction reaches the policy only as two token ids (the "
    + "object’s colour; the destination, a tile colour, the pedestal or "
    + "the other object). "
    + "They steer the image encoder and the action decoder; nothing about "
    + "the goal is drawn in the image.",
  compute: "Browser compute: the policy replans every 8 steps with 10 "
    + "denoising passes (expect a short pause on phones). The sampling "
    + "noise uses the browser’s own random stream, so per-scene outcomes "
    + "differ from the lab census; the numbers above are the lab’s.",
  goalLab: "Lab wording of the task",
  provenance: "Checkpoint",
  langProvenance: "Language model",
  liveReadout: "Live readout",
  worldModelProvenance: "World model",
  /** the world model's configuration, from its manifest */
  worldModelConfig: (k: number, horizon: number) =>
    `${k} plans per re-plan, scored ${horizon} steps ahead`,
  worldModelNotLoaded: "not loaded (switch off)",
};
