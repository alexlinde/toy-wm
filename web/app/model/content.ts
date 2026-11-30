/**
 * ALL copy for the /model write-up. Fixed architecture and training
 * numbers live once in RECIPE; results come from LAB (../content), never
 * retyped here. The sentences about the main page's Details block that
 * moved here stay in DETAILS (../content) and are used by the page. A
 * machine-learning term is marked [[id|words]] at its first use; the page
 * opens its explanation from ./glossary.
 */

import { C } from "../../lib/scenes";
import { PAGE_TIME_FACTOR } from "../../lib/loop";
import {
  DETAILS, Frac, LAB, NEVER_TRAINED_TEXT, TASK, fmtFrac, pct,
} from "../content";

/* =========================================================================
 * RECIPE — every fixed number of the architecture and the training recipe.
 * ======================================================================= */
const frac = (k: number, n: number): Frac => ({ k, n });
const num = (n: number): string => n.toLocaleString("en-US");

export const RECIPE = {
  world: { units: 64, px: 128, pxPerUnit: 2, pairings: 24, neverTrained: 4 },
  policyParams: {
    vision: 93_696,
    film: 124_032,
    keypointsAndSummary: 77_408,
    embeddings: 384,
    locationHead: 9_881,
    denoiser: 1_601_027,
  },
  policyParamsTotal: 1_906_428,
  langParamsM: 5.2,
  vision: { blocks: 4, channels: "32, 64, 64 and 64", halving: "first three",
            map: 16, keypoints: 32, summary: 128, embedDim: 32 },
  denoiser: { channels: "64, 128 and 256", horizon: 16, ddimSteps: 10,
              executed: 8 },
  train: {
    stage1: { episodes: 3_000, frames: 161_000, nearMiss: 600,
              steps: 274_000, lr: "1e-4", hours: 3.5, seeds: 3 },
    /* `pedStart`: demonstrations that start with the object on the
       pedestal; `pedStartCost`: what adding them costs, three
       seeds pooled, in points, on starts with the object underneath the
       other one, against a wall, and with the other object parked;
       `stack` / `stackAwkward`: stack demonstrations from fresh scenes
       and from awkward starts (`awkward`: the base parked on a tile or
       the pedestal, the object against a wall, the object on the
       pedestal; R9 #44, #45); `unstack`: demonstrations that start with
       the object to move resting on the other one and send it to a tile
       or the pedestal (runs/r9t/set_top); 100,000 steps
       */
    stage2: { takeover: 1_200, pedStart: 400, stack: 1_200,
              stackAwkward: 400, unstack: 400,
              awkward: { parked: 134, wall: 133, onPed: 133 },
              steps: 100_000, lr: "5e-5", pedStartCost: "about 2" },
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
    /* R9 #37, seed 0: the pedestal-start set with and without */
    pedStartWith: frac(689, 720),
    pedStartWithout: frac(482, 720),
    /* R9 #52 (runs/r9u/replace_rule.json): the recipe with the unstacking
       demonstrations against the same recipe without them, both 100,000
       steps, three seeds pooled; `with` is this recipe's three seeds */
    unstack: {
      top: { with: frac(3_172, 3_240), without: frac(2_706, 3_240) },
      stackShoved: { with: frac(1_472, 1_800), without: frac(1_534, 1_800) },
      under: { with: frac(2_826, 3_240), without: frac(2_880, 3_240) },
      shoved: { with: frac(2_986, 3_240), without: frac(3_030, 3_240) },
      stack: { with: frac(1_782, 1_800), without: frac(1_791, 1_800) },
    },
    /* R9 #50, #52 (runs/r9u/read_stk40.json, read_stk100.json): stage 2
       at 40,000 steps against 100,000, both with the unstacking
       demonstrations, three seeds pooled */
    longStage2: {
      stackParked: { short: frac(1_236, 1_626), long: frac(1_563, 1_626) },
      stackOnPed: { short: frac(1_337, 1_800), long: frac(1_633, 1_800) },
      stackShoved: { short: frac(1_305, 1_800), long: frac(1_472, 1_800) },
      stack: { short: frac(1_740, 1_800), long: frac(1_782, 1_800) },
      top: { short: frac(3_089, 3_240), long: frac(3_172, 3_240) },
    },
  },
  lang: {
    vocab: 146, words: 133, imageTokens: 64, grid: 8, layers: 6, heads: 4,
    width: 256, steps: 40_000, batch: 64, lr: "5e-4",
    /* runs/r9t/lang_s2/composition.json: 13,559 episodes, 784,507 frames;
       two-instruction sets 2,400 + 600 (never-demonstrated pairings) +
       800 stacking ("A somewhere, then B on A"); stack episodes 2,400 */
    episodes: 13_559, twoInstr: 3_800, stackTwo: 800, stackEpisodes: 2_400,
    frames: "more than three quarters of a million",
    share: { grounding: 35, done: 30, questions: 15, whatNow: 20 },
  },
  /* the predictor (`slots`, R9 #29's recipe, trained on R9 #47's corpus;
     its accuracy on the shipped policy's episodes and the look-ahead's
     test with the shipped policy's three seeds and this predictor: R9 #53,
     runs/r9t/fin/read_disp.json, read_switch.json) */
  forecast: {
    params: 965_034, entities: 6, colours: 4, rounds: 2,
    episodes: 8_250, frames: 652_378, steps: 120_000,
    within: 2, ordinaryPct: "94.9", arrangedPct: "68.4",
    stackMoved: frac(3_300, 3_302),
    plans: 8, filesMB: 3.8,
    test: {
      policies: 3,
      // `own`: the page's policy seed alone (seed 0)
      disturbed: {
        scenes: 1_080,
        learned: { points: 2.8, gained: 188, lost: 96 },
        sim: { points: 4.2, gained: 193, lost: 56 },
        sharePct: 67, own: { gained: 62, lost: 47 },
      },
      stacked: {
        scenes: 1_080,
        learned: { points: 1.6, gained: 65, lost: 13 },
        sim: { points: 1.7, gained: 67, lost: 12 },
        sharePct: 95, own: { gained: 25, lost: 4 },
      },
      stackShoved: {
        scenes: 600,
        learned: { points: 5.6, gained: 219, lost: 118 },
        sim: { points: 6.9, gained: 222, lost: 97 },
        sharePct: 81, own: { gained: 89, lost: 52 },
      },
    },
  },
};

const R = RECIPE;
const T = R.train;
const L = R.lang;
const F = R.forecast;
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
    + "pixels into motion. A third, optional network forecasts where the "
    + "objects will be and can help the controller choose between plans. "
    + "This page describes what each one is, how it was trained, and how "
    + "well it works.",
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
  { id: "forecast", title: "The forecast and the look-ahead" },
  { id: "measured", title: "How it is measured" },
  { id: "browser", title: "Running in your browser" },
  { id: "limits", title: "Limits" },
];

/* ---- 1. the system ---------------------------------------------------- */
export const SYSTEM = {
  figCaption: "How the two models and the world pass information around. "
    + "The dashed box is the optional third network, used only with the "
    + "“World model” switch on.",
  alt: "Diagram of the system: your words and a camera frame go to the "
    + "language layer, which gives the policy two tokens; the policy sends "
    + "eight actions to the simulated world, which sends a new frame back "
    + "to both models. Optionally, with the World model switch on, the policy "
    + `hands ${F.plans} candidate plans to a third network, the predictor, `
    + "which forecasts each and passes the best plan’s actions to the world.",
  paragraphs: [
    "The language layer runs once at the start to work out which object "
    + "and which destination the words mean, and hands the policy those "
    + "two tokens. The policy never sees the words. While the policy "
    + `works, the language layer looks at a fresh frame every ${R.denoiser.executed} steps and `
    + "answers one question: is that object on that destination yet? Two "
    + "yes answers in a row end the episode. Nothing about the goal is "
    + "drawn in the image.",
    "With the “[[worldmodel|World model]]” switch on, a third network joins the loop. At "
    + `each re-plan the policy proposes ${F.plans} candidate plans instead of one. `
    + "The predictor, which sees the same frames and gripper state as the "
    + "policy, forecasts where everything would end up under each plan, and "
    + "the plan that leaves the instructed object nearest its destination is "
    + `the one whose ${R.denoiser.executed} actions go to the world. With the switch off, this `
    + "third network is not used at all.",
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
  predictor: ["World model (predictor)", `(${(F.params / 1e6).toFixed(1)} M parameters)`,
              "forecasts each candidate plan", "reads the same inputs as the policy"],
  optional: ["optional: only with the", "“World model” switch on"],
  plans: [`${F.plans} candidate`, "plans"],
  chosen: ["best plan’s", `${R.denoiser.executed} actions`],
};

/* ---- 2. the world ----------------------------------------------------- */
export const WORLD = {
  paragraphs: [
    `A side view of a world ${R.world.units} units wide, rendered at `
    + `${R.world.px} × ${R.world.px} pixels (${R.world.pxPerUnit} pixels per unit), `
    + "with gravity. Each scene has two objects (each red, green, blue or "
    + "pink; each a ball or a block), two coloured floor tiles (yellow, "
    + "magenta, cyan or brown) and a raised grey pedestal. A block has a "
    + "flat top, so an object can be stacked on a block; a ball cannot "
    + "hold anything. An instruction names one object colour and one "
    + "destination: a tile, the pedestal, or the other object (only when "
    + "that object is a block). So a scene has six placing instructions "
    + "and up to two stacking ones, and the whole world has "
    + `${R.world.pairings} colour-and-destination pairings.`,
    "On the main page an instruction acts on the scene as it stands, and "
    + "you can drag the objects. So the robot can be asked to start from "
    + "arrangements a freshly generated scene never has: an object "
    + "already on the pedestal, on top of the other one, or against a "
    + "wall.",
    "The robot is a gripper that moves in two dimensions and can close on "
    + "an object. Each control step it outputs three numbers: horizontal "
    + "motion, vertical motion and grip. To get an object onto a tile it "
    + "can push it along the floor or lift and carry it; onto the "
    + "pedestal or the other object it must lift and place. An episode "
    + `has a budget of ${C.tMax} steps (${C.tMaxTwoStage} for two instructions) in the `
    + `lab’s tests, which every figure here uses; the main page allows `
    + `${PAGE_TIME_FACTOR * C.tMax} (${PAGE_TIME_FACTOR * C.tMaxTwoStage}). The lab counts `
    + `a success when the object rests within ${C.tolSuccess} units of the destination’s `
    + "centre, on top for the pedestal, and stays there for "
    + `${C.holdSteps} steps; on the other object, when it rests on top with `
    + `its centre within ${C.blockHalf} units of the block’s and neither moves sideways.`,
    `${R.world.neverTrained} of the ${R.world.pairings} pairings are never demonstrated in training `
    + `(${NEVER_TRAINED_TEXT}). They test whether the policy can combine `
    + "an object and a destination it has only seen separately.",
  ],
};

/* ---- 3. the policy ---------------------------------------------------- */
export const POLICY = {
  intro:
    `A [[diffusion|diffusion policy]] with ${(R.policyParamsTotal / 1e6).toFixed(1)} million parameters. It maps the last `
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
      `Each frame passes through a four-block [[cnn|convolutional network]] `
      + `(${R.vision.channels} channels; the ${R.vision.halving} blocks halve the `
      + `resolution), which leaves a ${R.vision.map} × ${R.vision.map} feature map. A [[softmax|spatial softmax]] `
      + `turns that map into ${R.vision.keypoints} keypoints: each is the average image `
      + `position of one learned feature, so the network summarises a `
      + `frame as ${R.vision.keypoints} (x, y) points. The keypoints of both frames and a small `
      + "encoding of the gripper state (position, last grip command, "
      + "whether it is holding something) are combined into a "
      + `${R.vision.summary}-number summary of the scene.` },
    { title: "Being told what to do", text:
      "The instruction is two tokens: an object colour and a destination "
      + "(a tile colour, the pedestal, or “on the other object”). "
      + `Each has a ${R.vision.embedDim}-number learned [[embedding|embedding]]. The embeddings modulate the `
      + "vision network directly: after every convolutional block, each "
      + "channel is scaled and shifted by amounts computed from the "
      + "instruction ([[film|FiLM conditioning]]). The object token and the "
      + "destination token each drive their own modulation and the two "
      + "are added, which pushes the vision network to treat “which "
      + "object” and “which destination” as separate questions. That is "
      + "part of what lets it carry out pairings it was never shown. The "
      + "modulation starts at zero, so at the start of training the "
      + "network ignores the instruction and has to learn to use it." },
    { title: "Acting", text:
      "Actions come from a diffusion model. Training takes the teacher’s "
      + `next ${R.denoiser.horizon} actions, adds noise, and trains a small [[unet|1-D U-Net]] `
      + `(${R.denoiser.channels} channels) to predict the noise, given the scene `
      + "summary and the instruction embeddings. At run time the policy "
      + `starts from pure noise and [[ddim|denoises it in ${R.denoiser.ddimSteps} steps]] into a `
      + `${R.denoiser.horizon}-action plan, executes the first ${R.denoiser.executed}, then plans again from `
      + "a fresh frame. A diffusion model can represent more than one way "
      + "of doing a task (push or carry) without averaging them into "
      + "something that does neither." },
    { title: "Knowing where things are (training only)", text:
      `A small extra [[auxiliary|head]] reads the same ${R.vision.summary}-number summary and must `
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
  gripper: ["Gripper state,", "small encoder"],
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
  /** few, short columns: let the table shrink to the page on phones */
  fit?: boolean;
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
    "The policy learns only by [[imitation|imitation]]. A scripted teacher solves each "
    + "scene, using only what could be read off the camera image plus the "
    + "instruction, and the policy is trained to reproduce its actions "
    + "from pixels.",
  stageTable: {
    caption: "The two training stages",
    head: ["", "Stage 1: from scratch", "Stage 2: recovery and stacking"],
    rows: [
      ["Starts from", "random weights",
     "the stage 1 model, with a token added for “on the other object”"],
      ["Demonstrations",
       `${num(T.stage1.episodes)} standard episodes (${num(T.stage1.frames)} frames) and `
       + `${num(T.stage1.nearMiss)} that start from a near miss`,
       `stage 1’s data plus ${num(T.stage2.takeover)} takeover episodes, `
       + `${num(T.stage2.pedStart)} that start with the object on the pedestal, `
       + `${num(T.stage2.stack)} stack demonstrations, `
       + `${num(T.stage2.stackAwkward)} stack demonstrations from awkward starts `
       + `and ${num(T.stage2.unstack)} that take a stack apart`],
      ["Steps", num(T.stage1.steps), num(T.stage2.steps)],
      ["Batch", `${T.batch} frames`, `${T.batch} frames`],
      ["[[schedule|Learning rate]]", cos(T.stage1.lr), cos(T.stage2.lr)],
    ],
    numeric: [],
  } as Table,
  paragraphs: [
    `Stage 1 takes about ${T.stage1.hours} hours on one A100 GPU with three [[seed|seeds]] training side by side.`,
    `Near-miss episodes start with the object ${T.nearMissLo} to ${T.nearMissHi} units from its `
    + "destination, so the policy sees what finishing a nearly done job "
    + "looks like.",
    "Takeover episodes are the [[takeover|recovery data]]. The stage 1 policy drives "
    + `for the first part of the episode (up to ${T.takeoverSteps} steps), in half of `
    + "them while the scene is shaken and its actions are briefly "
    + "overridden; then the teacher takes over from wherever things "
    + "ended up and finishes the job. Only the teacher’s part is kept. "
    + "The policy therefore learns from states its own mistakes lead to, "
    + "which pure teacher demonstrations never visit.",
    "Pedestal-start episodes begin with the object to move resting on top "
    + "of the pedestal and send it to a tile. No other demonstration "
    + "starts that way, yet on the main page it happens whenever an "
    + "instruction moves an object that an earlier one put on the "
    + "pedestal, or a visitor drags it there. The teacher pushes the "
    + "object off the pedestal toward the tiles and on to its tile, or "
    + "lifts and carries it when the other object is in the way.",
    "Stack demonstrations teach the third kind of destination, the other "
    + "object. The teacher lifts the object, carries it high enough to "
    + "clear the block wherever the block stands, and lets go only with it "
    + `within 1 unit of the block’s centre. ${num(T.stage2.stack)} start from `
    + `fresh scenes and ${num(T.stage2.stackAwkward)} from awkward starts: `
    + `${num(T.stage2.awkward.parked)} with the block parked on a tile or the `
    + `pedestal, ${num(T.stage2.awkward.wall)} with the object against a side `
    + `wall and ${num(T.stage2.awkward.onPed)} with it on the pedestal. The `
    + "stage 1 model has no token for this destination; stage 2 adds one, "
    + "starting as a copy of the pedestal’s.",
    `Unstacking demonstrations (${num(T.stage2.unstack)}) start with the `
    + "object to move resting on top of the other one and send it to a tile "
    + "or the pedestal. After “put A on B”, the next instruction on the main "
    + "page often moves A again, and every stack demonstration ends with one "
    + "object on the other; these episodes show the teacher taking the pile "
    + "apart.",
  ],
  optimisedTitle: "What is optimised",
  optimised: [
    "Three terms are added. The main one is the diffusion [[loss|loss]] on the "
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
    "The optimiser is [[adamw|AdamW]]. The weights that ship are an "
    + `[[ema|exponential moving average]] of the training weights. Three seeds are trained and the median one is shipped.`,
  ],
  evidenceTitle: "What made the difference",
  evidenceIntro:
    "Each of these was checked in the lab by training with and without "
    + "it. The counts are from those comparison runs, so they differ a "
    + "little from the shipped model’s results below.",
  evidence: [
    "Instruction tokens instead of a marker drawn in the image: the "
    + "language layer needs a channel it can write to.",
    "Separate modulation for object and destination: with one joint "
    + "modulation the never-demonstrated task blue → pedestal succeeded "
    + `on ${num(E.jointBluePed.k)} of ${num(E.jointBluePed.n)} scenes across three seeds; with separate ones, ${num(E.separateBluePed.k)}.`,
    `Grounding co-training on top of that: ${num(E.groundedBluePed.k)} of ${num(E.groundedBluePed.n)}, with trained tasks at ${num(E.groundedTrained.k)} of ${num(E.groundedTrained.n)} (${num(E.ungroundedTrained.k)} without it).`,
    "Location labels that follow the object: labelling every frame "
    + "with the object’s starting position, which is wrong once it has "
    + `moved, costs trained tasks (${num(E.staleLabelTrained.k)} of ${num(E.staleLabelTrained.n)} against ${num(E.groundedTrained.k)}).`,
    "Takeover episodes buy robustness, not everyday success: shoved "
    + `mid-episode, trained tasks succeed on ${num(E.shovedAfter.k)} of ${num(E.shovedAfter.n)} with them and ${num(E.shovedBefore.k)} without, across three seeds; `
    + `left alone, ${num(E.calmAfter.k)} against ${num(E.calmBefore.k)} of ${num(E.calmAfter.n)}, which is within noise.`,
    "Pedestal-start episodes: on scenes that start with the object on "
    + `the pedestal a policy trained with them succeeds on ${fmtFrac(E.pedStartWith)}; trained `
    + `the same way without them, on ${num(E.pedStartWithout.k)}. Across three seeds they cost ${T.stage2.pedStartCost} `
    + "points on three other awkward starts (the object underneath the "
    + "other one, the object against a wall, the other object parked on a "
    + "destination); the seed compared above shows no significant drop on "
    + "any test.",
    "Unstacking demonstrations: with the object to move resting on top of "
    + "the other one, the policy succeeds on "
    + `${fmtFrac(E.unstack.top.with)} scenes across three seeds; trained the `
    + `same way without them, on ${num(E.unstack.top.without.k)}. They cost a `
    + "little elsewhere: stacking while shoved "
    + `${num(E.unstack.stackShoved.with.k)} against ${fmtFrac(E.unstack.stackShoved.without)}, `
    + "starts with the other object on top "
    + `${num(E.unstack.under.with.k)} against ${fmtFrac(E.unstack.under.without)}, `
    + `shoved mid-episode (every pairing) ${num(E.unstack.shoved.with.k)} against `
    + `${fmtFrac(E.unstack.shoved.without)}, fresh stacking `
    + `${num(E.unstack.stack.with.k)} against ${fmtFrac(E.unstack.stack.without)}.`,
    `A long second stage, ${num(T.stage2.steps)} steps rather than ${num(40_000)} `
    + "(both with the unstacking demonstrations). Stacking from awkward "
    + "starts gains most: the block parked on a tile or the pedestal "
    + `${num(E.longStage2.stackParked.long.k)} against ${fmtFrac(E.longStage2.stackParked.short)}, `
    + `the object on the pedestal ${num(E.longStage2.stackOnPed.long.k)} against `
    + `${fmtFrac(E.longStage2.stackOnPed.short)}; stacking while shoved `
    + `${num(E.longStage2.stackShoved.long.k)} against ${fmtFrac(E.longStage2.stackShoved.short)}; `
    + `fresh stacking ${num(E.longStage2.stack.long.k)} against `
    + `${fmtFrac(E.longStage2.stack.short)}; starts with the object on top of `
    + `the other ${num(E.longStage2.top.long.k)} against ${fmtFrac(E.longStage2.top.short)}.`,
  ],
};

/* ---- 5. the language layer -------------------------------------------- */
const S = L.share;
export const LANGUAGE = {
  intro:
    `A [[vlm|vision-language model]] with ${R.langParamsM} million parameters, trained from `
    + `scratch on this world only. Its vocabulary is ${L.vocab} tokens: about `
    + `${L.words} words (the colours, shapes and places of this world, a few `
    + "verbs and question words) and some markers.",
  architecture:
    `A convolutional encoder turns one ${R.world.px} × ${R.world.px} frame into ${L.imageTokens} image `
    + `tokens on an ${L.grid} × ${L.grid} grid. They are placed at the front of the `
    + `sequence of a ${L.layers}-layer [[transformer|transformer]] (${L.heads} heads, ${L.width} wide), `
    + "followed by the prompt. The model then [[working|writes its working]], a list "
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
  stackingTitle: "Stacking in words",
  stacking: [
    "A destination can name the other object: “move the green ball onto "
    + "the red one” gives green red. When the words ask for something the "
    + "world does not allow, the answer is cannot, and the working ends in "
    + "one reason step: the base is a ball (“put the red one on the green "
    + "ball”: green is a ball), the same object twice, or two steps not in "
    + "the form “A on a tile or the pedestal, then B on A”. The page shows "
    + "that reason.",
    "“Where is” answers with the object something rests on (for a green "
    + "ball on the red block: red block). Two kinds of question are about "
    + "what rests where: “what is on the pedestal / the cyan tile / the red "
    + "block” (an object, nothing, or none when the thing named is not in "
    + "the scene) and “is the green ball on the red block” (yes or no).",
    "In training, a quarter of the instructions it reads have a stack in "
    + "them (a quarter of those must be refused), a fifth of the done "
    + "checks and a quarter of the what-now prompts are about a stack, and "
    + "three in ten questions are of the two kinds above.",
  ],
  training: [
    `Training: ${num(L.steps)} steps, batch ${L.batch}, learning rate ${L.lr} with cosine `
    + `decay, on ${num(L.episodes)} episodes: the teacher’s demonstrations `
    + `(including ${num(L.stackEpisodes)} stacking episodes and ${num(L.twoInstr)} `
    + `two-instruction episodes, ${num(L.stackTwo)} of them “A somewhere, then `
    + "B on A”) and the policy’s takeover episodes, "
    + `${L.frames} frames in all. The loss is `
    + "[[nexttoken|next-token prediction]] on the working and the answer, plus a small auxiliary "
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

/* ---- 6. the forecast and the look-ahead ------------------------------ */
const WORD = ["zero", "one", "two", "three", "four", "five", "six",
              "seven", "eight", "nine"];
const FT = F.test;
const gain = (g: { points: number; gained: number; lost: number }) =>
  `+${g.points.toFixed(1)} points (${num(g.gained)} gained, ${num(g.lost)} lost)`;

export const FORECAST = {
  intro:
    `A third small network, the predictor, has about ${(F.params / 1e6).toFixed(1)} million `
    + "parameters. It sees what the policy sees, the last two camera frames "
    + "and the gripper state, and is never given the simulator’s internal "
    + `state. From those it forms ${WORD[F.entities]} [[entity|entity tokens]]: the gripper, one for each `
    + `of the ${WORD[F.colours]} object colours, and the pedestal. Each entity’s position is `
    + "read off its token, along with whether each colour is present in "
    + "the scene. It then steps the entities forward one control step at a "
    + `time given the action, with ${WORD[F.rounds]} rounds of [[messages|message passing]] between `
    + `entities per step, and is rolled ${R.denoiser.executed} steps: exactly the `
    + `${R.denoiser.executed} actions the policy is about to execute. It was trained for `
    + `${num(F.steps)} steps on ${num(F.episodes)} recorded episodes (${num(F.frames)} frames): `
    + "the teacher’s demonstrations, random play including shaken scenes, "
    + "scenes that start stacked, against a wall or with a destination "
    + "taken, and stacking episodes by the teacher and by a policy. Its training "
    + "targets are the positions of the gripper and the objects, which a "
    + "camera frame shows.",
  detail: [
    { lead: "How well it forecasts.", text:
      `Measured ${R.denoiser.executed} steps ahead on the policy’s own episodes, which it `
      + "was not trained on. In ordinary scenes an object that moved is "
      + `forecast within ${F.within} units ${F.ordinaryPct}% of the time (the world is `
      + `${R.world.units} units wide). In scenes that start awkwardly (one object on `
      + "top of the other, against a wall, or with the destination taken), "
      + `${F.arrangedPct}%. In the policy’s stacking episodes an object that `
      + `moved was forecast within ${F.within} units ${pct(F.stackMoved)} of the time `
      + `(${fmtFrac(F.stackMoved)}). `
      + "With the “World model” switch on, the page draws, at each re-plan, "
      + "a hollow outline where the predictor expects each object after the "
      + `${R.denoiser.executed} steps about to run. The outline stays until the next re-plan, `
      + "so forecast and outcome can be compared." },
    { lead: "The look-ahead.", text:
      `With the “World model” switch on, at each re-plan the policy [[lookahead|samples ${F.plans} plans]] `
      + "instead of one: the same diffusion sampler, started from "
      + `${F.plans} different noise draws. The predictor forecasts the outcome of `
      + "each, and the plan whose forecast leaves the instructed object "
      + "nearest its resting place at the destination (for a stack, on top "
      + "of the other object where the forecast puts it) is executed; ties go "
      + "to the plan that ends with the gripper nearest the object. The page "
      + `draws the instructed object’s forecast under each of the ${F.plans} plans, `
      + "faint for the ones not chosen, and a line under the scene says "
      + "which plan was chosen and how far from the destination the "
      + "predictor expects it to end." },
    { lead: "What it gains.", text:
      "The look-ahead was measured by a test whose rule was written down "
      + `before it was run: ${WORD[FT.policies]} independently trained policies (the `
      + "page’s and two other seeds of the same recipe), with the look-ahead "
      + "on and off on the same scenes, using the predictor the page runs. "
      + "The table gives the change in the share of scenes solved, in "
      + "percentage points (“points”), and how many scene runs the "
      + "look-ahead gained and lost against the plain policy." },
  ],
  table: {
    caption: `Look-ahead against the plain policy, ${WORD[FT.policies]} policies pooled`,
    head: ["Scenes", "Learned forecast", "The simulator as forecaster"],
    rows: [
      [`Disturbed mid-episode (${num(FT.policies * FT.disturbed.scenes)} runs)`,
       gain(FT.disturbed.learned), gain(FT.disturbed.sim)],
      [`Instructed object starts on top of the other (${num(FT.policies * FT.stacked.scenes)} runs)`,
       gain(FT.stacked.learned), gain(FT.stacked.sim)],
      [`Stacking, disturbed mid-episode (${num(FT.policies * FT.stackShoved.scenes)} runs)`,
       gain(FT.stackShoved.learned), gain(FT.stackShoved.sim)],
    ],
    numeric: [],
    fit: true,
  } as Table,
  after:
    "The second column is the same look-ahead with the real simulator "
    + "doing the forecasting, which the browser page does not offer; it is "
    + "the ceiling for a perfect forecast. The learned predictor gets "
    + `${FT.disturbed.sharePct}% of that gain on disturbed scenes, `
    + `${FT.stacked.sharePct}% from stacked starts and ${FT.stackShoved.sharePct}% when `
    + "stacking while disturbed. The look-ahead also loses scenes the plain "
    + "policy solves (the “lost” counts). With the one policy this page "
    + `runs, it gained ${FT.stackShoved.own.gained} and lost ${FT.stackShoved.own.lost} `
    + `stacking while disturbed and gained ${FT.stacked.own.gained} and lost `
    + `${FT.stacked.own.lost} from stacked starts; on disturbed scenes it gained `
    + `${FT.disturbed.own.gained} and lost ${FT.disturbed.own.lost}, not a clear gain `
    + "on one policy alone.",
  browser: { lead: "In the browser.", text:
    `The predictor is two files, ${F.filesMB} MB together, fetched only when `
    + "the switch is first turned on. With it on, each re-plan "
    + `runs the policy’s sampler on ${F.plans} plans and then the predictor, so `
    + `re-plan steps (every ${R.denoiser.executed}th step) take noticeably longer.` },
};

export const FORECAST_DIAGRAM = {
  figCaption: "The predictor: from two frames and the gripper state it forms "
    + "entity tokens and reads their positions; then, one action at a time, "
    + `it steps the tokens forward ${R.denoiser.executed} times to forecast where everything ends up.`,
  alt: "Diagram of the predictor: two camera frames and the gripper state "
    + `go to an encoder, which forms ${WORD[F.entities]} entity tokens (the gripper, `
    + `${WORD[F.colours]} object colours and the pedestal). A read-out gives each entity’s `
    + "position now. The tokens and one action go through one step of "
    + `dynamics with ${WORD[F.rounds]} rounds of message passing, repeated ${R.denoiser.executed} `
    + "times, giving the forecast positions after that many steps.",
  frames: ["2 frames,", `${R.world.px} × ${R.world.px} × 3`],
  gripper: ["Gripper state"],
  encoder: ["Encoder"],
  tokens: [`${F.entities} entity tokens`, `gripper, ${F.colours} colours, pedestal`],
  readout: ["Position read-out", "where each entity is now"],
  action: ["one action", `(of the policy’s ${R.denoiser.executed})`],
  dynamics: ["One step of dynamics", `(${F.rounds} rounds of message passing)`],
  repeat: ["repeated", `${R.denoiser.executed} times`],
  forecast: ["Forecast positions", `after ${R.denoiser.executed} steps`],
};

/* ---- 7. measured ------------------------------------------------------ */
export const MEASURED = {
  intro:
    "Every number comes from a census: a fixed list of scenes the model "
    + "has never seen, each run once, with the simulator deciding "
    + "success. The same scenes are used for every model, so two models "
    + "are compared scene by scene. Three seeds of the policy and of "
    + "the language model are trained and tested.",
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
      row("Shoved mid-episode", LAB.disturbedTrained, LAB.pooledDisturbed),
      row("Object starts on the pedestal", LAB.pedStart, LAB.pooledPedStart),
      row("Stacking, fresh scenes", LAB.stack, LAB.pooledStack),
      row("Stacking, shoved mid-episode", LAB.stackDisturbed,
          LAB.pooledStackDisturbed),
      row("Stacking, the block parked on a tile or the pedestal",
          LAB.stackParked, LAB.pooledStackParked),
      row("Stacking, the object against a wall", LAB.stackWall,
          LAB.pooledStackWall),
      row("Stacking, the object on the pedestal", LAB.stackOnPed,
          LAB.pooledStackOnPed),
      row("Object starts on top of the other (unstacking)", LAB.stackedStart,
          LAB.pooledStackedStart),
      row("Whole system: typed instruction", LAB.systemSingle,
          LAB.pooledSystem),
      row("Whole system: two instructions in one sentence", LAB.systemTwo,
          LAB.pooledTwo),
      row("Whole system: unfamiliar phrasings", LAB.systemNewPhrasing,
          LAB.pooledNewPhrasing),
      row("Whole system: typed stack instruction", LAB.systemStack,
          LAB.pooledSystemStack),
      row("Language layer: words to object and destination",
          LAB.groundingTrained),
      row("Language layer: same, unfamiliar phrasings",
          LAB.groundingHeldout),
      row("Language layer: “is it done?”",
          `${LAB.doneAcc} of ${num(LAB.doneN)} frames`),
      row("Language layer: questions", LAB.questionAcc),
      row("Language layer: stacking instructions", LAB.stackGroundTrained),
      row("Language layer: stacking, unfamiliar phrasings",
          LAB.stackGroundHeldout),
      row("Language layer: refuses what cannot be done", LAB.refusals),
      row("Language layer: “is it done?” for a stack", LAB.stackDone),
      row("Language layer: “what is on …?”", LAB.whatOn),
      row("Language layer: “is the … on …?”", LAB.isOn),
    ],
  };
}

/** The main page's result paragraphs, moved here unchanged. */
export const MEASURED_DETAIL: { lead: string; text: string }[] = [
  { lead: DETAILS.resultsTitle, text: DETAILS.results },
  { lead: DETAILS.heldoutTitle, text: DETAILS.heldoutResults },
  { lead: DETAILS.pedStartTitle, text: DETAILS.pedStart },
  { lead: DETAILS.robustTitle, text: DETAILS.robust },
  { lead: DETAILS.stackTitle, text: DETAILS.stack },
  { lead: DETAILS.unstackTitle, text: DETAILS.unstack },
  { lead: DETAILS.langResultsTitle, text: DETAILS.langResults },
  { lead: DETAILS.systemTitle, text: DETAILS.system },
  { lead: DETAILS.seedTitle, text: `${DETAILS.seed} ${DETAILS.langModel}` },
];

/* ---- 8. browser ------------------------------------------------------- */
const BROWSER_CACHE =
  "The model files (about 32 MB in all) are kept in your browser after "
  + "they are first fetched. On every visit the page checks them against "
  + "the site’s current versions, reuses the ones that match and "
  + "discards and re-fetches any that do not.";
export const BROWSER = {
  intro:
    "All three models are exported to [[onnx|ONNX]] and run on your device. The "
    + "world, its physics and its renderer are reimplemented in "
    + "TypeScript and tested to match the Python lab bit for bit, so a "
    + "seed gives the same scene in both.",
  paragraphs: [
    { lead: "", text: BROWSER_CACHE },
    { lead: "", text: DETAILS.contract },
    { lead: "", text: DETAILS.compute },
    { lead: "", text: DETAILS.langCompute },
    { lead: "", text: DETAILS.tokens },
    { lead: DETAILS.langTitle, text: DETAILS.lang },
    { lead: `${DETAILS.goalLab}:`, text: `${TASK.goalLab}.` },
  ],
};

/* ---- 9. limits -------------------------------------------------------- */
export const LIMITS: string[] = [
  "The world is tiny: two objects, six kinds of destination, one "
  + "camera, no clutter. Nothing here shows the recipe scales.",
  "Two instructions in one sentence work less often than one "
  + `(${fmtFrac(LAB.systemTwo)}, ${pct(LAB.systemTwo)}).`,
  "Awkward starts fail more often: the policy succeeds on "
  + `${fmtFrac(LAB.wallStart)} scenes that start with the object against a `
  + `side wall, on ${fmtFrac(LAB.stackedStart)} that start with it on top `
  + "of the other object (taking a stack apart), and on "
  + `${fmtFrac(LAB.underStart)} that start with the other object on top of it.`,
  "Stacking is weaker when the robot is shoved mid-episode "
  + `(${fmtFrac(LAB.stackDisturbed)}, against ${fmtFrac(LAB.stack)} `
  + "undisturbed) and when the object to move starts on the pedestal "
  + `(${fmtFrac(LAB.stackOnPed)}).`,
  "Taking a stack apart is bought with small losses elsewhere. In "
  + "comparison runs trained with and without the unstacking "
  + "demonstrations (three seeds pooled), stacking while shoved succeeds "
  + `on ${num(E.unstack.stackShoved.with.k)} against ${fmtFrac(E.unstack.stackShoved.without)}, `
  + "starts with the other object on top of the one to move on "
  + `${num(E.unstack.under.with.k)} against ${fmtFrac(E.unstack.under.without)}, `
  + `shoved mid-episode (every pairing) on ${num(E.unstack.shoved.with.k)} against `
  + `${fmtFrac(E.unstack.shoved.without)} and fresh stacking on `
  + `${num(E.unstack.stack.with.k)} against ${fmtFrac(E.unstack.stack.without)}.`,
  "Only a block can be a base. Nothing rests on a ball, so an instruction "
  + "to put something on a ball is refused, and so is a two-step "
  + "instruction not in the form “A on a tile or the pedestal, then B on A”.",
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
  "The forecast is less reliable in scenes that start awkwardly "
  + `(${F.arrangedPct}% of moved objects within ${F.within} units, against `
  + `${F.ordinaryPct}% in ordinary scenes), and the look-ahead built on it recovers `
  + `between ${Math.min(FT.disturbed.sharePct, FT.stacked.sharePct, FT.stackShoved.sharePct)}% `
  + `and ${Math.max(FT.disturbed.sharePct, FT.stacked.sharePct, FT.stackShoved.sharePct)}% `
  + "of what a perfect forecast would.",
];
