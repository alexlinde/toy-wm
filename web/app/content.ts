/**
 * ALL user-facing copy for the viewer, keyed by the manifest's task and
 * arm ids. To show a different model later, edit this data (and the
 * manifest), not the components. Unknown ids fall back to the raw id.
 */

export const SITE = {
  title: "toy-wm — policy viewer",
  heading: "toy-wm policy viewer",
  description:
    "Watch a learned policy push, place and follow instructions in a tiny "
    + "2D robot world, running live in your browser, and compare a "
    + "reference imitation model with a retrained one on the identical "
    + "scene.",
  intro:
    "A small learned robot controller moves a gripper to push, place and "
    + "follow instructions in a tiny 2D world, running live in your "
    + "browser. Both policies here were trained by imitation. The "
    + "retrained one learned from a more precise demonstrator and from "
    + "demonstrations that start at a near miss. Compare them on exactly "
    + "the same scene, and nudge the object to see how each recovers.",
};

/** The scene the page opens on: a hand-picked EXAMPLE (found by running
 * seeds 1-20 of this task in the browser build), labelled as such. The
 * note states the lab's held-out totals so one scene is not mistaken
 * for the result. */
export const EXAMPLE = {
  task: "push_push", seed: "5", band: "B",
  note: "Example scene, picked because the two models differ here: the "
    + "reference model times out and the retrained model succeeds. Press "
    + "New scene for a random one. Outcomes vary scene to scene; over the "
    + "lab's 108 held-out two-object scenes the totals are 72 (reference) "
    + "and 105 (retrained).",
};

export interface TaskCopy {
  /** plain name */
  name: string;
  /** lab code, shown as a small secondary label */
  code: string;
  /** one prominent goal sentence */
  goal: string;
  /** the lab's original wording of the goal (kept in Details) */
  goalLab: string;
  /** the lab's distance-readout label (kept in Details) */
  distLabel: string;
  /** plain name for the distance readout */
  distPlain: string;
  /** what a band means for this task (from the scene generators) */
  bandHint: string;
  /** legend: is a goal marker drawn / is there a pedestal / are there tiles */
  hasMarker: boolean;
  hasPedestal: boolean;
  hasTiles: boolean;
}

export const TASK_ORDER = ["push", "push_push", "pick_place", "commanded"];

export const TASKS: Record<string, TaskCopy> = {
  push: {
    name: "Push one object", code: "F1",
    goal: "Push the object into its hollow marker.",
    goalLab: "push the object into its hollow marker",
    distLabel: "|target−goal|", distPlain: "Object to goal",
    bandHint: "How far the object starts from its goal marker: A is "
      + "8–16 units, B is 16–28, C is 28–38 (the scene is "
      + "64 units wide).",
    hasMarker: true, hasPedestal: false, hasTiles: false,
  },
  push_push: {
    name: "Push two objects", code: "F2",
    goal: "Push BOTH objects into their markers, in either order.",
    goalLab: "push BOTH objects into their markers (either order)",
    distLabel: "max |target−goal|", distPlain: "Farthest object to goal",
    bandHint: "How far the two objects have to travel in total: A is "
      + "16–19 units, B is 19–22, C is 22–24 (the scene is "
      + "64 units wide).",
    hasMarker: true, hasPedestal: false, hasTiles: false,
  },
  pick_place: {
    name: "Pick and place", code: "F3",
    goal: "Grip the object, carry it and set it down ON the pedestal.",
    goalLab: "grip, carry and place the object ON the pedestal",
    distLabel: "|target−ped|", distPlain: "Object to pedestal",
    bandHint: "How far the object starts from the pedestal: A is "
      + "8–16 units, B is 16–28, C is 28–38 (the scene is "
      + "64 units wide).",
    hasMarker: true, hasPedestal: true, hasTiles: false,
  },
  commanded: {
    name: "Follow an instruction", code: "F4",
    // the live sentence comes from instructionSentence()
    goal: "Carry out the instruction.",
    goalLab: "carry out the bound instruction (object × destination); it "
      + "reaches the policy only as the goal marker drawn in the scene",
    distLabel: "|target−goal|", distPlain: "Object to destination",
    bandHint: "",
    hasMarker: true, hasPedestal: true, hasTiles: true,
  },
};

export function taskCopy(id: string): TaskCopy {
  return TASKS[id] ?? {
    name: id, code: id, goal: "", goalLab: "", distLabel: "distance",
    distPlain: "Distance", bandHint: "", hasMarker: true, hasPedestal: false,
    hasTiles: false,
  };
}

export interface ArmCopy {
  label: string;
  /** the lab's one-line description of the arm (kept in Details) */
  blurb: string;
}

export const ARMS: Record<string, ArmCopy> = {
  r7b_before: {
    label: "Before: reference model",
    blurb: "the reference imitation model (a diffusion policy trained on "
      + "teacher demonstrations; one 10-step DDIM draw per replan)",
  },
  r7b_after: {
    label: "After: retrained model",
    blurb: "the retrained imitation model: the same architecture, trained "
      + "on demonstrations from a more precise demonstrator (it parks "
      + "objects near the goal centre instead of at the tolerance edge) "
      + "plus demonstrations that start at a near miss",
  },
};

/** Label for an arm id; unknown ids render as the raw id. */
export function armCopy(id: string): ArmCopy {
  return ARMS[id] ?? { label: id, blurb: "" };
}

/** F4 instruction vocabulary (slot order = the lab's: object slot IS the
 * object colour; tile A is yellow, tile B magenta, as drawn in raster.ts). */
export const F4 = {
  objLegend: "Object",
  goalLegend: "Destination",
  objects: [
    { value: "0", label: "red object", noun: "red object" },
    { value: "1", label: "green object", noun: "green object" },
  ],
  goals: [
    { value: "tile_a", label: "yellow tile", where: "on the yellow tile" },
    { value: "tile_b", label: "magenta tile", where: "on the magenta tile" },
    { value: "ped", label: "pedestal", where: "on the pedestal" },
  ],
  heldout: "Never demonstrated in training",
  heldoutHint: "Training never included this object-and-destination "
    + "combination; the lab held it out to test generalisation.",
  markerLine: "The policy is never given the instruction as text: it "
    + "learns it only from the goal marker drawn in the scene.",
  nearMiss: "Start from a near miss",
  nearMissHint: "The object starts a few units from its destination "
    + "instead of far away.",
  nearMissNone: "This seed has no legal near-miss start for this "
    + "instruction, so the normal scene is shown.",
};

/** The F4 instruction as a sentence (the Goal box). */
export function instructionSentence(obj: string, goal: string): string {
  const o = F4.objects.find((x) => x.value === obj)?.noun ?? "object";
  const g = F4.goals.find((x) => x.value === goal)?.where ?? "on the target";
  return `Put the ${o} ${g}.`;
}

/** The one instruction the lab never demonstrated: green -> magenta tile
 * (toy_wm/world/scenes4.py HELDOUT_COMBO = (1, "tile_b")). */
export function isHeldoutInstruction(obj: string, goal: string): boolean {
  return obj === "1" && goal === "tile_b";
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
  nudgeHint: "Moves the object 4 to 7 units off its goal (success needs "
    + "it within 3), then both models carry on from there with a fresh "
    + "time budget.",
  timeBar: "Time used",
  timeText: (t: number, max: number) => `step ${t} of ${max}`,
  show: "Show",
  showCompare: "Compare both",
  advanced: "Advanced",
  details: "Details",
  taskPicker: "Task",
  seed: "Seed",
  load: "Load",
  band: "Band",
  policy: "Policy (single view)",
  fast: "Fast sampling (DDIM-10)",
  ddpmWarn: "DDPM-100 selected: the lab’s numbers are for DDIM-10.",
  seedHint: "The same seed, band and task always give the same scene.",
  criticLabel: "Critic’s estimate of success",
  criticHint: "Value the critic assigns to the chosen action window "
    + "(clamped to 0–1 for display).",
  criticWaiting: "Waiting for the first decision (the critic reads out "
    + "every 8 steps).",
  edited: "Latest choice: an edited draw (the edit actor’s nudged "
    + "version of a base proposal).",
  unedited: "Latest choice: an unedited draw straight from the base "
    + "policy.",
  distance: "Distance",
  loadError: "Could not load or run the model",
  canvasPlaying: "playing",
  sceneWord: "Scene",
};

export const LEGEND = {
  heading: "What you are looking at",
  sideView: "A side view of a tiny world, 64 units wide; gravity pulls "
    + "things down.",
  items: {
    gripper: "Gripper: a white circle when open, an orange circle when "
      + "closed (gripping).",
    objects: "Objects: balls (circles) and blocks (squares) in red, "
      + "green or blue.",
    marker: "Goal marker: a hollow ring (for a ball) or hollow square (for "
      + "a block), drawn in the colour of the object that belongs there.",
    markerNone: "No goal marker is drawn in this task: the policy has to "
      + "work out what counts as success.",
    pedestal: "Pedestal: a raised grey platform; the object must rest on "
      + "top of it.",
    tiles: "Tiles: a yellow and a magenta strip painted on the ground, "
      + "candidate destinations. Only the instruction’s destination gets "
      + "a goal marker.",
    ground: "Ground and side walls: grey. The background is near-black.",
  },
};

export const DETAILS = {
  heading: "Details for the curious",
  contract: "Scenes, rendering and physics are bit-exact with the Python "
    + "lab (owned engine v2, PCG32 seed contract). Policy rollouts can "
    + "diverge from the lab at NN-inference float level (~1e-6/call) at "
    + "contact bifurcations — physics replay of identical actions "
    + "cannot.",
  resultsTitle: "Reference model vs retrained model",
  results: "Totals are the lab’s held-out scenes with the three training "
    + "seeds pooled. Reference vs retrained: one object (F1) 104 vs 106 of "
    + "108; two objects (F2) 72 vs 105 of 108; pick and place (F3) 96 vs "
    + "101 of 108; follow an instruction (F4) 597 vs 605 of 648. Starting "
    + "from a near miss: 330 vs 570 of 624 (starting off-centre on the pedestal: "
    + "7 vs 106 of 108). The retrained model’s pushes finish a median 1.4 "
    + "units from the goal centre on F2 (reference 2.4) and 0.6 on F1 "
    + "(reference 2.0); success means within 3 units. The held-out "
    + "instruction (green object, magenta tile) did not improve: 75 vs 68 "
    + "of 108, not a significant difference. This page shows one training "
    + "seed of each model (seed 2, the median of three); that seed’s own "
    + "totals are listed under each policy below.",
  compute: "Browser compute: each policy replans every 8 steps with 10 "
    + "denoising passes (expect a short pause on phones). The sampling "
    + "noise uses the browser’s own RNG, so per-scene outcomes differ from "
    + "the lab census; the held-out numbers are the lab’s.",
  interactive: "“Nudge it” and the near-miss start are interactive "
    + "features of this page. The near-miss scenes use the lab’s "
    + "recovery-start construction (twinned and tested), but nudges and "
    + "this page’s random draws are not part of any lab census.",
  goalLab: "Lab wording of the goal",
  armsHeading: "Policies for this task",
  heldout: "held-out",
  provenance: "Checkpoint provenance",
  liveReadout: "Live readout",
  readoutWaiting: "Critic readout appears after the first replan (Q = "
    + "min-2 target-ensemble value of the chosen 8-step window; the "
    + "success reward is 1, γ = 0.99).",
  sameScene: "Same seed + same arm replays the same scene; switch arms to "
    + "compare on an identical scene.",
};
