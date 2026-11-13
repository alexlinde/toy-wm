/**
 * ALL user-facing copy for the viewer, keyed by the manifest's task and
 * arm ids. To show a different model later, edit this data (and the
 * manifest), not the components. Unknown ids fall back to the raw id.
 */

export const SITE = {
  title: "toy-wm — policy viewer",
  heading: "toy-wm policy viewer",
  description:
    "Watch a learned policy push, pick and stack objects in a tiny 2D "
    + "robot world, running live in your browser, and compare an "
    + "imitation-only policy with one improved by reinforcement learning "
    + "on the identical scene.",
  intro:
    "A small learned robot controller moves a gripper to push, place and "
    + "stack objects in a tiny 2D world, running live in your browser. "
    + "Compare the imitation-only policy with the reinforcement-learning "
    + "policy on exactly the same scene.",
};

/** The scene the page opens on: a hand-picked EXAMPLE (found by running
 * seeds 1-20 of this task in the browser build), labelled as such. The
 * note states the lab's held-out totals so one scene is not mistaken
 * for the result. */
export const EXAMPLE = {
  task: "push_push", seed: "16", band: "B",
  note: "Example scene, picked because the two policies differ here: "
    + "imitation alone leaves a push unfinished, reinforcement learning "
    + "completes it. Press New scene for a random one. Outcomes vary scene "
    + "to scene; over the lab's 108 held-out scenes the totals are 66 "
    + "(imitation only) and 87 (with reinforcement learning).",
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
  /** legend: is a goal marker drawn / is there a pedestal */
  hasMarker: boolean;
  hasPedestal: boolean;
}

export const TASK_ORDER = ["push", "push_push", "pick_place", "tf2_stack"];

export const TASKS: Record<string, TaskCopy> = {
  push: {
    name: "Push one object", code: "F1",
    goal: "Push the object into its hollow marker.",
    goalLab: "push the object into its hollow marker",
    distLabel: "|target−goal|", distPlain: "Object to goal",
    bandHint: "How far the object starts from its goal marker: A is "
      + "8–16 units, B is 16–28, C is 28–38 (the scene is "
      + "64 units wide).",
    hasMarker: true, hasPedestal: false,
  },
  push_push: {
    name: "Push two objects", code: "F2",
    goal: "Push BOTH objects into their markers, in either order.",
    goalLab: "push BOTH objects into their markers (either order)",
    distLabel: "max |target−goal|", distPlain: "Farthest object to goal",
    bandHint: "How far the two objects have to travel in total: A is "
      + "16–19 units, B is 19–22, C is 22–24 (the scene is "
      + "64 units wide).",
    hasMarker: true, hasPedestal: false,
  },
  pick_place: {
    name: "Pick and place", code: "F3",
    goal: "Grip the object, carry it and set it down ON the pedestal.",
    goalLab: "grip, carry and place the object ON the pedestal",
    distLabel: "|target−ped|", distPlain: "Object to pedestal",
    bandHint: "How far the object starts from the pedestal: A is "
      + "8–16 units, B is 16–28, C is 28–38 (the scene is "
      + "64 units wide).",
    hasMarker: true, hasPedestal: true,
  },
  tf2_stack: {
    name: "Stack two blocks (learned without a teacher)", code: "TF2",
    goal: "Stack one block on top of the other and let the tower settle, "
      + "in either order.",
    goalLab: "stack one block on the other and let the tower settle "
      + "(either order; no goal cue is drawn and no scripted teacher "
      + "exists — success is a symmetric predicate)",
    distLabel: "|x₀−x₁|", distPlain: "Gap between the blocks",
    bandHint: "This task has a single band, T.",
    hasMarker: false, hasPedestal: false,
  },
};

export function taskCopy(id: string): TaskCopy {
  return TASKS[id] ?? {
    name: id, code: id, goal: "", goalLab: "", distLabel: "distance",
    distPlain: "Distance", bandHint: "", hasMarker: true, hasPedestal: false,
  };
}

export interface ArmCopy {
  label: string;
  /** the lab's one-line description of the arm (kept in Details) */
  blurb: string;
}

export const ARMS: Record<string, ArmCopy> = {
  r6_base: {
    label: "Imitation only",
    blurb: "A0: the frozen base alone — R3 token-free united "
      + "Diffusion Policy, one DDIM-10 draw per replan",
  },
  r6_rl: {
    label: "With reinforcement learning",
    blurb: "A2: the SAME frozen base proposes 32 draws per replan; a "
      + "β=0.1 edit actor nudges each; the critic (10-head target "
      + "ensemble, min of a random pair) picks the best of 64; 8 steps "
      + "execute",
  },
  r6_base_tf2: {
    label: "Imitation only",
    blurb: "the frozen base of the TF2 seed (R3 token-free united dp, "
      + "seed 2) — it never saw a stack",
  },
  r6_rl_tf2: {
    label: "With reinforcement learning",
    blurb: "A2-carry on TF2 (β=0.3, no demos, sparse success reward "
      + "only) — seed 2, the one seed that acquired stacking",
  },
};

/** Label for an arm id; unknown ids render as the raw id. */
export function armCopy(id: string): ArmCopy {
  return ARMS[id] ?? { label: id, blurb: "" };
}

// the lab's 8 heldout TF2 successes (seed 2): typed into the seed box
// they load that exact suite scene (the browser noise stream differs, so
// the outcome may too)
export const TF2_LAB_WINS = [5, 7, 12, 14, 15, 18, 31, 32];
export const TF2_SUITE_PREFIX = "suite/tf2_heldout_v1/T/";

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
  ddpmWarn: "DDPM-100 selected: the R6 numbers are for DDIM-10 "
    + "(G-DDIM adopted).",
  tf2Chips: "Lab’s listed winning scenes",
  tf2ChipsHint: "The lab’s held-out TF2 successes (seed 2). Each "
    + "button loads that exact suite scene; the browser’s own noise "
    + "stream stacks on some of them, not all.",
  seedHint: "The same seed, band and task always give the same scene. "
    + "A TF2 seed may be a full suite path such as ",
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
  tf2Short: "Only 1 of 3 training seeds learned this task — this is "
    + "that seed. See Details for the caveats.",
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
  r6Title: "Outcome-reward RL on a frozen imitation base",
  r6: "(R6, closed 2026-11-07). Reward was only the sparse success "
    + "predicate. The base never changes; the RL arm learns a critic and "
    + "a small edit actor around it. Held-out F2: base 66 → RL 87 "
    + "/108 (half the gap to the teacher closed, p = 0.0025), F1/F3 "
    + "unchanged. Same seed + switch arm = the identical scene.",
  compute: "Browser compute: one RL replan = 10 batched denoiser calls "
    + "over 32 draws + one critic call, every 8 steps (expect a pause "
    + "there on phones). The draw noise and head pair use the "
    + "browser’s own RNG, so per-scene outcomes differ from the lab "
    + "census; the held-out numbers are the lab’s.",
  tf2: (first: number, rest: string) =>
    `1 of 3 seeds acquired TF2 (8/36 heldout); this is that seed — `
    + `the other two seeds and TF1 stayed at ~0. Base 0/108. This panel `
    + `deliberately departs from the median-seed rule every other panel `
    + `follows. Acquisition happened only where the base had a foothold `
    + `(highest base rate, 3.6%), and the TF2 carry runs forgot their F2 `
    + `gains (pooled 87 → 63). The lab’s wins on this seed are `
    + `suite scenes — e.g. ${TF2_SUITE_PREFIX}${first} (others: `
    + `…/T/${rest}); the browser’s own noise stream stacks on `
    + `some of them, not all.`,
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
