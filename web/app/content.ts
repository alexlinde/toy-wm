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
};

export function fmtFrac(f: Frac | null): string {
  return f === null ? PENDING : `${f.k} of ${f.n}`;
}

export const SITE = {
  title: "toy-wm — policy viewer",
  heading: "toy-wm policy viewer",
  description:
    "Watch a learned robot policy follow an instruction in a tiny 2D "
    + "world, running live in your browser: put an object on a "
    + "destination.",
  intro:
    "A small learned controller moves a gripper in a tiny 2D world, "
    + "running live in your browser. You pick which object goes where; it "
    + "pushes, carries and places the object to carry that out. It "
    + "learned by imitating demonstrations. Nudge the object to see how "
    + "it copes.",
};

/** The scene the page opens on: an EXAMPLE, labelled as such. Seed 35
 * (green block, pink ball; yellow and cyan tiles), pink -> cyan tile: a
 * pairing seen in training, in two of the colours world v5 added. Chosen
 * for its colours only — no model has run it yet; re-pick it (and say
 * why here) once the world-v5 model is trained. */
export const EXAMPLE = {
  seed: "35",
  obj: "pink",
  dest: "cyan",
  note: "Example scene. Press New scene for a random one. Outcomes vary "
    + "from scene to scene; Details has the lab’s totals.",
};

export const TASK = {
  name: "Follow an instruction",
  code: "F4",
  goalLab: "carry out one bound instruction (object × destination), "
    + "given to the policy as two instruction tokens [object colour, "
    + `destination]; success = the object within ${C.tolSuccess} u of the `
    + "destination’s centre, settled (and resting on top, for the "
    + `pedestal), held for ${C.holdSteps} steps; budget ${C.tMax} steps`,
};

const pairText = ([o, d]: Pairing) => `${OBJ_COLOR_NAMES[o]} → `
  + (d < TILE_COLOR_NAMES.length ? TILE_COLOR_NAMES[d] : "pedestal");
const NEVER_TRAINED_TEXT = NEVER_TRAINED.map(pairText).join(", ");

/** Instruction vocabulary. The pickers list only what the current scene
 * contains: its two objects, its two tiles and the pedestal. */
export const INSTR = {
  objLegend: "Object",
  goalLegend: "Destination",
  objLabel: (colour: string, shape: string) => `${colour} ${shape}`,
  tileLabel: (colour: string) => `${colour} tile`,
  pedLabel: "pedestal",
  heldout: "Never demonstrated in training",
  heldoutHint: "Training never included this pairing of object colour and "
    + `destination. The lab holds out four (${NEVER_TRAINED_TEXT}) to test `
    + "whether the model can combine what it learned. See Details for how "
    + "often it manages.",
  missingObj: (asked: string, used: string) =>
    `This scene has no “${asked}” object, so the ${used} one is used.`,
  missingDest: (asked: string, used: string) =>
    `This scene has no “${asked}” destination, so the ${used} is used.`,
  tokensLine: "The policy is given the instruction as tokens (which "
    + "colour of object, which destination), not as a picture: no goal "
    + "marker is drawn, so it has to find both in the scene itself.",
  nearMiss: "Start from a near miss",
  nearMissHint: "The object starts 7 to 12 units from its destination "
    + "(beside the pedestal, for the pedestal) instead of far away.",
  nearMissNone: "This seed has no legal near-miss start for this "
    + "instruction, so the normal scene is shown.",
};

/** The instruction as a sentence (the Goal box). */
export function instructionSentence(obj: string, dest: string): string {
  return `Put the ${obj} object on the ${dest}.`;
}

export const UI = {
  loadingModel: "Loading model…",
  loadingFiles: (done: number, total: number) =>
    `Loading model files (${done} of ${total})`,
  running: "Running",
  paused: "Paused",
  ready: "Ready",
  succeeded: (n: number) => `Succeeded in ${n} steps`,
  timedOut: "Timed out",
  failed: "Error",
  retry: "Retry",
  newScene: "New scene",
  replay: "Replay",
  pause: "Pause",
  resume: "Resume",
  nudge: "Nudge it",
  nudgeHint: (lo: number, hi: number) => `Moves the object ${lo} to ${hi} `
    + `units off its destination (success needs it within ${C.tolSuccess}), `
    + "then the model carries on from there with a fresh time budget.",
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
  tokens: "The instruction reaches the policy only as two token ids (the "
    + "object’s colour; the destination, a tile colour or the pedestal). "
    + "They steer the image encoder and the action decoder; nothing about "
    + "the goal is drawn in the image.",
  compute: "Browser compute: the policy replans every 8 steps with 10 "
    + "denoising passes (expect a short pause on phones). The sampling "
    + "noise uses the browser’s own random stream, so per-scene outcomes "
    + "differ from the lab census; the numbers above are the lab’s.",
  interactive: "“Nudge it” and the near-miss start are interactive "
    + "features of this page. Near-miss scenes use the lab’s "
    + "recovery-start construction (twinned and tested), but nudges and "
    + "this page’s random seeds are not part of any lab census.",
  goalLab: "Lab wording of the task",
  provenance: "Checkpoint",
  liveReadout: "Live readout",
};
