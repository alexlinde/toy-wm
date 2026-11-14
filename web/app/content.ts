/**
 * ALL user-facing copy for the viewer. To show a different model later,
 * edit this data (and re-export the manifest), not the components.
 * Every number on the page comes from the lab's held-out census and lives
 * here.
 */

import { Goal4, Pair } from "../lib/scenes4";

export const SITE = {
  title: "toy-wm — policy viewer",
  heading: "toy-wm policy viewer",
  description:
    "Watch a learned robot policy follow instructions in a tiny 2D world, "
    + "running live in your browser: put an object on a destination, or "
    + "two objects on two destinations in order.",
  intro:
    "A small learned controller moves a gripper in a tiny 2D world, "
    + "running live in your browser. You pick which object goes where; it "
    + "pushes, carries and places objects to carry that out, one "
    + "instruction or two in a row. It learned by imitating "
    + "demonstrations. Nudge an object to see how it copes.",
};

/** The scene the page opens on: a hand-picked EXAMPLE, labelled as such.
 * Seed 35 with red -> pedestal, then green -> yellow tile (both trained
 * pairings): of seeds 1-40 run headless with web/tests/episodes.test.ts
 * (browser build, onnxruntime-node), it succeeds under the page's noise
 * seed in 87 steps, under four other noise seeds in 87-88, and in the
 * Python lab (collect, ddim10, CPU) in 87. The note states the
 * lab's held-out total so one scene is not mistaken for the result. */
export const EXAMPLE = {
  task: "commanded2",
  seed: "35",
  pairs: [[0, "ped"], [1, "tile_a"]] as [Pair, Pair],
  note: "Example scene, picked because the model solves it here. Press New "
    + "scene for a random one. Outcomes vary from scene to scene: over the "
    + "lab’s held-out scenes, two instructions on pairings seen in "
    + "training succeed 822 times out of 864.",
};

export interface TaskCopy {
  /** plain name */
  name: string;
  /** lab code, shown as a small secondary label */
  code: string;
  /** the lab's wording of the task (kept in Details) */
  goalLab: string;
}

export const TASK_ORDER = ["commanded", "commanded2"];

export const TASKS: Record<string, TaskCopy> = {
  commanded: {
    name: "Follow an instruction", code: "F4",
    goalLab: "carry out one bound instruction (object × destination), "
      + "given to the policy as instruction tokens [obj, goal, NULL, "
      + "NULL]; success = the object within 3 u of the destination, "
      + "settled (and resting on top, for the pedestal), held for 10 "
      + "steps; budget 150 steps",
  },
  commanded2: {
    name: "Two instructions, in order", code: "F4x2",
    goalLab: "carry out two bound instructions in order (different "
      + "objects, different destinations), given as instruction tokens "
      + "[obj1, goal1, obj2, goal2]; success = both conditions at once, "
      + "held for 10 steps (completion order is not scored); budget 300 "
      + "steps",
  },
};

export function taskCopy(id: string): TaskCopy {
  return TASKS[id] ?? { name: id, code: id, goalLab: "" };
}

/** Instruction vocabulary (slot order = the lab's: object slot IS the
 * object colour; tile A is yellow, tile B magenta, as drawn in raster.ts). */
export const INSTR = {
  objLegend: "Object",
  goalLegend: "Destination",
  rowLegends: [
    { obj: "First: object", goal: "First: destination" },
    { obj: "Then: object", goal: "Then: destination" },
  ],
  objects: [
    { value: "0", label: "red object", noun: "red object" },
    { value: "1", label: "green object", noun: "green object" },
  ],
  goals: [
    { value: "tile_a", label: "yellow tile", where: "on the yellow tile" },
    { value: "tile_b", label: "magenta tile", where: "on the magenta tile" },
    { value: "ped", label: "pedestal", where: "on the pedestal" },
  ],
  twoRule: "The two instructions use different objects and different "
    + "destinations; picking one the other row already uses swaps them.",
  heldout: "Never demonstrated in training",
  heldoutHint: "Training never included the green object going to the "
    + "magenta tile; the lab held this pairing out to test whether the "
    + "model can combine what it learned. See Details for how often it "
    + "manages.",
  tokensLine: "The policy is given the instruction as tokens (which "
    + "object, which destination), not as a picture: no goal marker is "
    + "drawn, so it has to find the destination in the scene itself.",
  nearMiss: "Start from a near miss",
  nearMissHint: "The object starts a few units from its destination "
    + "instead of far away.",
  nearMissNone: "This seed has no legal near-miss start for this "
    + "instruction, so the normal scene is shown.",
};

function objNoun(o: number): string {
  return INSTR.objects.find((x) => x.value === String(o))?.noun ?? "object";
}

function goalWhere(g: Goal4): string {
  return INSTR.goals.find((x) => x.value === g)?.where ?? "on the target";
}

/** The instruction(s) as a sentence (the Goal box). */
export function instructionSentence(pairs: Pair[]): string {
  if (pairs.length === 1) {
    return `Put the ${objNoun(pairs[0][0])} ${goalWhere(pairs[0][1])}.`;
  }
  return `Put the ${objNoun(pairs[0][0])} ${goalWhere(pairs[0][1])}, `
    + `then the ${objNoun(pairs[1][0])} ${goalWhere(pairs[1][1])}.`;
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
  nudgeHint: "Moves an object 4 to 7 units off its destination (success "
    + "needs it within 3), then the model carries on from there with a "
    + "fresh time budget. The model is not yet robust to being knocked "
    + "about, so a nudge can defeat it.",
  timeBar: "Time used",
  timeText: (t: number, max: number) => `step ${t} of ${max}`,
  advanced: "Advanced",
  taskPicker: "Task",
  seed: "Seed",
  load: "Load",
  seedHint: "The same seed always gives the same scene layout, for both "
    + "tasks.",
  distance: "Distance",
  distances: (d: number[]) =>
    `1st ${d[0].toFixed(1)} u · 2nd ${d[1].toFixed(1)} u`,
  loadError: "Could not load or run the model",
};

export const LEGEND = {
  heading: "What you are looking at",
  sideView: "A side view of a tiny world, 64 units wide; gravity pulls "
    + "things down.",
  items: {
    gripper: "Gripper: a white circle when open, an orange circle when "
      + "closed (gripping).",
    objects: "Objects: one red and one green, each a ball (circle) or a "
      + "block (square).",
    pedestal: "Pedestal: a raised grey platform; an object sent there "
      + "must rest on top of it.",
    tiles: "Tiles: a yellow and a magenta strip painted on the ground. "
      + "With the pedestal they are the possible destinations; nothing in "
      + "the scene marks which one the instruction means.",
    ground: "Ground and side walls: grey. The background is near-black.",
  },
};

export const DETAILS = {
  heading: "Details for the curious",
  contract: "Scenes, rendering and physics are bit-exact with the Python "
    + "lab (owned engine, PCG32 seed contract, world version 3), and the "
    + "success check is a tested twin of the lab’s. Policy rollouts can "
    + "diverge from the lab at NN-inference float level (~1e-6 per call) "
    + "at contact bifurcations — physics replay of identical actions "
    + "cannot.",
  resultsTitle: "How often it succeeds.",
  results: "The lab’s held-out scenes, three training seeds pooled, "
    + "10-step sampler. One instruction, on pairings seen in training: "
    + "527 of 540; from a near-miss start: 470 of 516. Two instructions "
    + "in order, on pairings seen in training: 822 of 864.",
  heldoutTitle: "The never-demonstrated pairing",
  heldoutResults: "(green object to the magenta tile): 68 of 108 as a "
    + "single instruction, 71 of 108 from a near miss. Inside a "
    + "two-instruction task: 140 of 432 — 135 of 216 when it is the "
    + "second instruction, 5 of 216 when it is the first.",
  robustTitle: "Not yet robust.",
  robust: "Under deliberate disturbance (objects shaken and the "
    + "gripper’s actions briefly overridden) the single-instruction score "
    + "falls from 527 to 396 of 540: the model is not yet robust to being "
    + "knocked about. That is why “Nudge it” can defeat it.",
  seedTitle: "This page’s model.",
  seed: "The page shows one training seed (seed 0, the median of the "
    + "three). Its own totals: one instruction 171 of 180 on trained "
    + "pairings and 11 of 36 on the never-demonstrated one; from a near "
    + "miss 158 of 172 and 19 of 36; two instructions 277 of 288 and 54 "
    + "of 144.",
  tokens: "The instruction reaches the policy only as four token ids "
    + "(first object, first destination, second object, second "
    + "destination; the second pair is empty for a single instruction). "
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
