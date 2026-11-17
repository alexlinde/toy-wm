/**
 * ALL copy for the /model write-up. Fixed architecture and training
 * numbers live once in RECIPE; results come from LAB (../content), never
 * retyped here. The sentences about the main page's Details block that
 * moved here stay in DETAILS (../content) and are used by the page.
 */

import { C } from "../../lib/scenes";
import {
  DETAILS, Frac, LAB, NEVER_TRAINED_TEXT, TASK, fmtFrac, pct,
} from "../content";

/* =========================================================================
 * RECIPE — every fixed number of the architecture and the training recipe.
 * ======================================================================= */
const frac = (k: number, n: number): Frac => ({ k, n });
const num = (n: number): string => n.toLocaleString("en-US");

export const RECIPE = {
  world: { units: 64, px: 128, pxPerUnit: 2, pairings: 20, neverTrained: 4 },
  policyParams: {
    vision: 93_696,
    film: 124_032,
    keypointsAndSummary: 77_408,
    embeddings: 352,
    locationHead: 9_881,
    denoiser: 1_601_027,
  },
  policyParamsTotal: 1_906_396,
  langParamsM: 5.2,
  vision: { blocks: 4, channels: "32, 64, 64 and 64", halving: "first three",
            map: 16, keypoints: 32, summary: 128, embedDim: 32 },
  denoiser: { channels: "64, 128 and 256", horizon: 16, ddimSteps: 10,
              executed: 8 },
  train: {
    stage1: { episodes: 3_000, frames: 161_000, nearMiss: 600,
              steps: 274_000, lr: "1e-4", hours: 3.5, seeds: 3 },
    stage2: { takeover: 1_200, steps: 40_000, lr: "5e-5" },
    batch: 64, warmup: 500, nearMissLo: 7, nearMissHi: 12,
    takeoverSteps: 100, groundBatch: 16, aux: 0.1,
  },
  evidence: {
    jointBluePed: frac(126, 303),
    separateBluePed: frac(275, 303),
    groundedBluePed: frac(302, 303),
    groundedTrained: frac(3_055, 3_072),
    ungroundedTrained: frac(3_038, 3_072),
    staleLabelTrained: frac(3_008, 3_072),
    shovedBefore: frac(2_164, 2_550),
    shovedAfter: frac(2_386, 2_550),
    calmBefore: frac(3_055, 3_072),
    calmAfter: frac(3_063, 3_072),
  },
  lang: {
    vocab: 143, words: 130, imageTokens: 64, grid: 8, layers: 6, heads: 4,
    width: 256, steps: 40_000, batch: 64, lr: "5e-4", twoInstr: 2_400,
    frames: "half a million",
    share: { grounding: 35, done: 30, questions: 15, whatNow: 20 },
  },
};

const R = RECIPE;
const T = R.train;
const L = R.lang;
export const policyParamsSum = Object.values(R.policyParams)
  .reduce((a, b) => a + b, 0);

export const PAGE = {
  title: "How the model works",
  description:
    "The architecture, training and measured results of the two small "
    + "neural networks that run the robot in the live demo.",
  h1: "How the model works",
  lede:
    "Two small neural networks, trained from scratch on demonstrations "
    + "from a scripted teacher, run the robot on the main page. A language "
    + "model reads your words and one camera frame. A controller turns "
    + "pixels into motion. This page describes what each one is, how it "
    + "was trained, and how well it works.",
  back: "← Back to the live demo",
  toc: "On this page",
  inDetail: "In detail",
};

export interface Section { id: string; title: string }
export const SECTIONS: Section[] = [
  { id: "system", title: "The system in one picture" },
  { id: "world", title: "The world and the task" },
  { id: "policy", title: "The policy" },
  { id: "training", title: "How the policy is trained" },
  { id: "language", title: "The language layer" },
  { id: "measured", title: "How it is measured" },
  { id: "browser", title: "Running in your browser" },
  { id: "limits", title: "Limits" },
];

/* ---- 1. the system ---------------------------------------------------- */
export const SYSTEM = {
  figCaption: "How the two models and the world pass information around.",
  alt: "Diagram of the system: your words and a camera frame go to the "
    + "language layer, which gives the policy two tokens; the policy sends "
    + "eight actions to the simulated world, which sends a new frame back "
    + "to both models.",
  paragraphs: [
    "The language layer runs once at the start to work out which object "
    + "and which destination the words mean, and hands the policy those "
    + "two tokens. The policy never sees the words. While the policy "
    + `works, the language layer looks at a fresh frame every ${R.denoiser.executed} steps and `
    + "answers one question: is that object on that destination yet? Two "
    + "yes answers in a row end the episode. Nothing about the goal is "
    + "drawn in the image.",
  ],
};

export const SYSTEM_DIAGRAM = {
  words: ["Your words"],
  frame: ["Camera frame,", `${R.world.px} × ${R.world.px}`],
  lang: ["Language layer", `(${R.langParamsM} M parameters)`],
  policy: ["Policy", `(${(R.policyParamsTotal / 1e6).toFixed(1)} M parameters)`],
  world: ["Simulated", "world"],
  lastFrames: ["Last two frames"],
  gripper: ["Gripper state", "(4 numbers)"],
  tokens: ["object colour,", "destination", "(two tokens)"],
  actions: [`next ${R.denoiser.executed} actions`],
  newFrame: ["new frame"],
  doneCheck: ["is it done?", `(every ${R.denoiser.executed} steps)`],
};

/* ---- 2. the world ----------------------------------------------------- */
export const WORLD = {
  paragraphs: [
    `A side view of a world ${R.world.units} units wide, rendered at `
    + `${R.world.px} × ${R.world.px} pixels (${R.world.pxPerUnit} pixels per unit), `
    + "with gravity. Each scene has two objects (each red, green, blue or "
    + "pink; each a ball or a block), two coloured floor tiles (yellow, "
    + "magenta, cyan or brown) and a raised grey pedestal. An instruction "
    + "names one object colour and one destination, so a scene has six "
    + `possible instructions and the whole world has ${R.world.pairings} `
    + "colour-and-destination pairings.",
    "The robot is a gripper that moves in two dimensions and can close on "
    + "an object. Each control step it outputs three numbers: horizontal "
    + "motion, vertical motion and grip. To get an object onto a tile it "
    + "can push it along the floor or lift and carry it; onto the "
    + "pedestal it must lift and place. An episode has a budget of "
    + `${C.tMax} steps (${C.tMaxTwoStage} for two instructions). The lab counts a success when `
    + `the object rests within ${C.tolSuccess} units of the destination’s centre, on `
    + `top for the pedestal, and stays there for ${C.holdSteps} steps.`,
    `${R.world.neverTrained} of the ${R.world.pairings} pairings are never demonstrated in training `
    + `(${NEVER_TRAINED_TEXT}). They test whether the policy can combine `
    + "an object and a destination it has only seen separately.",
  ],
};

/* ---- 3. the policy ---------------------------------------------------- */
export const POLICY = {
  intro:
    `A diffusion policy with ${(R.policyParamsTotal / 1e6).toFixed(1)} million parameters. It maps the last `
    + "two camera frames, the gripper’s state and the two instruction "
    + `tokens to the next ${R.denoiser.horizon} actions.`,
  figCaption: "The policy network. Dashed: used only during training.",
  alt: "Diagram of the policy network: two frames pass through a shared "
    + "convolutional network and a spatial softmax into 32 keypoints per "
    + "frame; these join the gripper state in a 128-number summary, which "
    + "feeds a 1-D U-Net denoiser that outputs 16 actions. Instruction "
    + "tokens steer the convolutional network and join the denoiser input. "
    + "A training-only location head reads the summary.",
  subsections: [
    { title: "Seeing", text:
      `Each frame passes through a four-block convolutional network `
      + `(${R.vision.channels} channels; the ${R.vision.halving} blocks halve the `
      + `resolution), which leaves a ${R.vision.map} × ${R.vision.map} feature map. A spatial softmax `
      + `turns that map into ${R.vision.keypoints} keypoints: each is the average image `
      + `position of one learned feature, so the network summarises a `
      + `frame as ${R.vision.keypoints} (x, y) points. The keypoints of both frames and a small `
      + "encoding of the gripper state (position, last grip command, "
      + "whether it is holding something) are combined into a "
      + `${R.vision.summary}-number summary of the scene.` },
    { title: "Being told what to do", text:
      "The instruction is two tokens: an object colour and a destination. "
      + `Each has a ${R.vision.embedDim}-number learned embedding. The embeddings modulate the `
      + "vision network directly: after every convolutional block, each "
      + "channel is scaled and shifted by amounts computed from the "
      + "instruction (FiLM conditioning). The object token and the "
      + "destination token each drive their own modulation and the two "
      + "are added, which pushes the vision network to treat “which "
      + "object” and “which destination” as separate questions. That is "
      + "part of what lets it carry out pairings it was never shown. The "
      + "modulation starts at zero, so at the start of training the "
      + "network ignores the instruction and has to learn to use it." },
    { title: "Acting", text:
      "Actions come from a diffusion model. Training takes the teacher’s "
      + `next ${R.denoiser.horizon} actions, adds noise, and trains a small 1-D U-Net `
      + `(${R.denoiser.channels} channels) to predict the noise, given the scene `
      + "summary and the instruction embeddings. At run time the policy "
      + `starts from pure noise and denoises it in ${R.denoiser.ddimSteps} steps into a `
      + `${R.denoiser.horizon}-action plan, executes the first ${R.denoiser.executed}, then plans again from `
      + "a fresh frame. A diffusion model can represent more than one way "
      + "of doing a task (push or carry) without averaging them into "
      + "something that does neither." },
    { title: "Knowing where things are (training only)", text:
      `A small extra head reads the same ${R.vision.summary}-number summary and must `
      + "report where every object, tile and the pedestal is, and, for "
      + "the current instruction, where the commanded object and its "
      + "destination are. It is discarded after training. Its job is to "
      + "force the summary to contain the right object’s position, not "
      + "just enough to imitate the teacher’s most common motion." },
  ],
};

export const POLICY_DIAGRAM = {
  frames: ["2 frames,", `${R.world.px} × ${R.world.px} × 3`],
  cnn: [`CNN, ${R.vision.blocks} blocks`, "(shared between frames)"],
  keypoints: [`${R.vision.keypoints} keypoints per frame`, "(spatial softmax)"],
  gripper: ["Gripper state,", "small MLP"],
  summary: [`${R.vision.summary}-number summary`],
  denoiser: ["1-D U-Net denoiser"],
  actions: [`${R.denoiser.horizon} actions`],
  tokens: ["Instruction tokens", "(object, destination)"],
  film: ["FiLM: scales and shifts", "every block"],
  concat: ["concatenated to", "the summary"],
  head: ["location head:", "where is everything?"],
  trainingOnly: "training only",
};

export interface Table {
  caption: string;
  head: string[];
  rows: string[][];
  /** columns right-aligned as numbers */
  numeric: number[];
  /** the last row is a total */
  total?: boolean;
}

export const PARAM_TABLE: Table = {
  caption: `Where the ${(R.policyParamsTotal / 1e6).toFixed(1)} million parameters are`,
  head: ["Part", "Parameters"],
  rows: [
    [`Vision network (${R.vision.blocks} conv blocks)`, num(R.policyParams.vision)],
    ["Instruction modulation (FiLM)", num(R.policyParams.film)],
    ["Keypoints, gripper encoder, summary",
     num(R.policyParams.keypointsAndSummary)],
    ["Instruction embeddings", num(R.policyParams.embeddings)],
    ["Location head (training only)", num(R.policyParams.locationHead)],
    ["Diffusion denoiser", num(R.policyParams.denoiser)],
    ["Total", num(R.policyParamsTotal)],
  ],
  numeric: [1],
  total: true,
};

/* ---- 4. training ------------------------------------------------------ */
const E = R.evidence;
const cos = (lr: string) =>
  `${lr}, cosine decay, ${T.warmup} warm-up steps`;

export const TRAINING = {
  intro:
    "The policy learns only by imitation. A scripted teacher solves each "
    + "scene, using only what could be read off the camera image plus the "
    + "instruction, and the policy is trained to reproduce its actions "
    + "from pixels.",
  stageTable: {
    caption: "The two training stages",
    head: ["", "Stage 1: from scratch", "Stage 2: learning to recover"],
    rows: [
      ["Starts from", "random weights", "the stage 1 model"],
      ["Demonstrations",
       `${num(T.stage1.episodes)} standard episodes (${num(T.stage1.frames)} frames) and `
       + `${num(T.stage1.nearMiss)} that start from a near miss`,
       `stage 1’s data plus ${num(T.stage2.takeover)} takeover episodes`],
      ["Steps", num(T.stage1.steps), num(T.stage2.steps)],
      ["Batch", `${T.batch} frames`, `${T.batch} frames`],
      ["Learning rate", cos(T.stage1.lr), cos(T.stage2.lr)],
    ],
    numeric: [],
  } as Table,
  paragraphs: [
    `Stage 1 takes about ${T.stage1.hours} hours on one A100 GPU with three seeds training side by side.`,
    `Near-miss episodes start with the object ${T.nearMissLo} to ${T.nearMissHi} units from its `
    + "destination, so the policy sees what finishing a nearly done job "
    + "looks like.",
    "Takeover episodes are the recovery data. The stage 1 policy drives "
    + `for the first part of the episode (up to ${T.takeoverSteps} steps), in half of `
    + "them while the scene is shaken and its actions are briefly "
    + "overridden; then the teacher takes over from wherever things "
    + "ended up and finishes the job. Only the teacher’s part is kept. "
    + "The policy therefore learns from states its own mistakes lead to, "
    + "which pure teacher demonstrations never visit.",
  ],
  optimisedTitle: "What is optimised",
  optimised: [
    "Three terms are added. The main one is the diffusion loss on the "
    + `teacher’s actions. The second, weighted ${T.aux}, is the location head’s `
    + `error. The third, also weighted ${T.aux}, is grounding co-training: ${T.groundBatch} `
    + `of the ${T.batch} frames in each batch are run a second time under a `
    + "different instruction that is valid in the same scene, and the "
    + "network must report where that instruction’s object and "
    + "destination are. No action is trained on that second pass. It "
    + "teaches the instruction pathway to find any object under any "
    + "instruction, including pairings with no demonstrations. Every "
    + "location label is the object’s position at that frame, including "
    + "while it is being carried. The labels are read from the simulator "
    + "and are used only as training targets; no model ever receives them "
    + "as an input.",
    "The optimiser is AdamW. The weights that ship are an exponential "
    + `moving average of the training weights. Three seeds are trained and the median one is shipped.`,
  ],
  evidenceTitle: "What made the difference",
  evidence: [
    "Instruction tokens instead of a marker drawn in the image: the "
    + "language layer needs a channel it can write to.",
    "Separate modulation for object and destination: with one joint "
    + "modulation the never-demonstrated task blue → pedestal succeeded "
    + `on ${num(E.jointBluePed.k)} of ${num(E.jointBluePed.n)} scenes across three seeds; with separate ones, ${num(E.separateBluePed.k)}.`,
    `Grounding co-training on top of that: ${num(E.groundedBluePed.k)} of ${num(E.groundedBluePed.n)}, with trained tasks at ${num(E.groundedTrained.k)} of ${num(E.groundedTrained.n)} (${num(E.ungroundedTrained.k)} without it).`,
    "Truthful location labels: an earlier version labelled every frame "
    + "with the object’s starting position, which was wrong once it had "
    + `moved and cost trained tasks (${fmtFrac(E.staleLabelTrained)}).`,
    "Takeover fine-tuning buys robustness, not everyday success: shoved "
    + `mid-episode, trained tasks went from ${num(E.shovedBefore.k)} to ${num(E.shovedAfter.k)} of ${num(E.shovedAfter.n)} across three seeds; `
    + `left alone, from ${num(E.calmBefore.k)} to ${num(E.calmAfter.k)} of ${num(E.calmAfter.n)}, which is within noise.`,
  ],
};

/* ---- 5. the language layer -------------------------------------------- */
const S = L.share;
export const LANGUAGE = {
  intro:
    `A vision-language model with ${R.langParamsM} million parameters, trained from `
    + `scratch on this world only. Its vocabulary is ${L.vocab} tokens: about `
    + `${L.words} words (the colours, shapes and places of this world, a few `
    + "verbs and question words) and some markers.",
  architecture:
    `A convolutional encoder turns one ${R.world.px} × ${R.world.px} frame into ${L.imageTokens} image `
    + `tokens on an ${L.grid} × ${L.grid} grid. They are placed at the front of the `
    + `sequence of a ${L.layers}-layer transformer (${L.heads} heads, ${L.width} wide), `
    + "followed by the prompt. The model then writes its working, a list "
    + "of what it sees with positions in whole units, and after that a "
    + "short answer. Writing the scene down first means every answer is "
    + "derived from a description you can read.",
  /* examples checked against fixtures/lang_io.json and lib/phrases.ts */
  taskTable: {
    caption: "The four things it is asked",
    head: ["Task", "Example prompt", "Example answer", "Share of training"],
    rows: [
      ["Grounding", "put the leftmost block on the cyan tile", "red cyan",
       `${S.grounding}%`],
      ["Done check", "is red on cyan", "yes", `${S.done}%`],
      ["Questions", "what shape is the red one", "ball", `${S.questions}%`],
      ["What now", "red on cyan then green on yellow, and a frame "
       + "mid-episode", "green yellow, or done", `${S.whatNow}%`],
    ],
    numeric: [3],
  } as Table,
  training: [
    `Training: ${num(L.steps)} steps, batch ${L.batch}, learning rate ${L.lr} with cosine `
    + "decay, on frames from the teacher’s demonstrations (including "
    + `${num(L.twoInstr)} two-instruction episodes) and from the policy’s takeover `
    + `episodes, more than ${L.frames} frames in all. The loss is next-token `
    + "prediction on the working and the answer, plus a small auxiliary "
    + "loss on which colours are present. The done check is trained with "
    + "extra weight on frames where the object is close to the "
    + "destination or in contact with it, because those are the frames "
    + "that decide when to stop.",
    "The language layer is shown teacher demonstrations of the four "
    + "never-demonstrated pairings; the policy is not. So when you type "
    + "one of those pairings, the words are understood by a model that "
    + "has seen it and carried out by one that has not.",
  ],
};

/* ---- 6. measured ------------------------------------------------------ */
export const MEASURED = {
  intro:
    "Every number comes from a census: a fixed list of scenes the model "
    + "has never seen, each run once, with the simulator deciding "
    + "success. The same scenes are used for every model, so two models "
    + "are compared scene by scene. Three seeds of every model are "
    + "trained and tested.",
  tableHead: ["Test", "This model", "Three seeds pooled"],
  caption: "The model on this page",
};

/** The results table: every cell is read from LAB. */
export function resultsTable(): Table {
  const row = (test: string, v: Frac | string, pooled?: Frac) =>
    [test, typeof v === "string" ? v : fmtFrac(v),
     pooled ? fmtFrac(pooled) : ""];
  return {
    caption: MEASURED.caption,
    head: MEASURED.tableHead,
    numeric: [1, 2],
    rows: [
      row("Trained instructions, fresh scenes", LAB.singleTrained,
          LAB.pooledTrained),
      row("Near-miss starts", LAB.nearMissTrained, LAB.pooledNearMiss),
      row("Never-demonstrated tile pairings", LAB.neverTile,
          LAB.pooledNeverTile),
      row("Never-demonstrated blue → pedestal", LAB.neverBluePed,
          LAB.pooledNeverBluePed),
      row("Shoved mid-episode", LAB.disturbedTrained),
      row("Whole system: typed instruction", LAB.systemSingle,
          LAB.pooledSystem),
      row("Whole system: two instructions in one sentence", LAB.systemTwo,
          LAB.pooledTwo),
      row("Whole system: unfamiliar phrasings", LAB.systemNewPhrasing),
      row("Language layer: words to object and destination",
          LAB.groundingTrained),
      row("Language layer: same, unfamiliar phrasings",
          LAB.groundingHeldout),
      row("Language layer: “is it done?”",
          `${LAB.doneAcc} of ${num(LAB.doneN)} frames`),
      row("Language layer: questions", LAB.questionAcc),
    ],
  };
}

/** The main page's result paragraphs, moved here unchanged. */
export const MEASURED_DETAIL: { lead: string; text: string }[] = [
  { lead: DETAILS.resultsTitle, text: DETAILS.results },
  { lead: DETAILS.heldoutTitle, text: DETAILS.heldoutResults },
  { lead: DETAILS.robustTitle, text: DETAILS.robust },
  { lead: DETAILS.langResultsTitle, text: DETAILS.langResults },
  { lead: DETAILS.systemTitle, text: DETAILS.system },
  { lead: DETAILS.seedTitle, text: `${DETAILS.seed} ${DETAILS.langModel}` },
];

/* ---- 7. browser ------------------------------------------------------- */
export const BROWSER = {
  intro:
    "Both models are exported to ONNX and run on your device. The world, "
    + "its physics and its renderer are reimplemented in TypeScript and "
    + "tested to match the Python lab bit for bit, so a seed gives the "
    + "same scene in both.",
  paragraphs: [
    { lead: "", text: DETAILS.contract },
    { lead: "", text: DETAILS.compute },
    { lead: "", text: DETAILS.langCompute },
    { lead: "", text: DETAILS.tokens },
    { lead: DETAILS.langTitle, text: DETAILS.lang },
    { lead: `${DETAILS.goalLab}:`, text: `${TASK.goalLab}.` },
  ],
};

/* ---- 8. limits -------------------------------------------------------- */
export const LIMITS: string[] = [
  "The world is tiny: two objects, five kinds of destination, one "
  + "camera, no clutter. Nothing here shows the recipe scales.",
  "Two instructions in one sentence work less often than one "
  + `(${fmtFrac(LAB.systemTwo)}, ${pct(LAB.systemTwo)}).`,
  "When an object starts against a side wall the policy sometimes "
  + "pushes it the wrong way; most of the remaining failures are of "
  + "this kind.",
  "The language model only knows this world’s words and fixed sentence "
  + "forms.",
  "All training data comes from a scripted teacher. No human "
  + "demonstrations and no reinforcement learning are used.",
  "Training uses more than demonstrations: the location labels come from "
  + "the simulator. On a real robot they would have to come from a "
  + "tracker or from annotation. At run time the policy sees only "
  + "pixels, its gripper state and the instruction.",
  "The four never-demonstrated tasks are never shown as actions, but the "
  + "policy is asked to locate their objects and destinations during "
  + "training, so they are not unseen in every sense.",
];
