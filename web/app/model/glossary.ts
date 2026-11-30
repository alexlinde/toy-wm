/**
 * The /model page's explanations of machine-learning terms, opened from the
 * text. In the copy (./content) a term is marked `[[id|words shown]]` at its
 * first use. Each entry says what the thing is, then what it does in this
 * model; numbers come from RECIPE.
 */

import { RECIPE } from "./content";

const R = RECIPE;

export interface Entry {
  title: string;
  /** what it is, for a reader who has not met it */
  what: string;
  /** what it does in this model */
  here: string;
  link: { href: string; label: string };
}

export const GLOSSARY: Record<string, Entry> = {
  // ---- the policy -------------------------------------------------------
  diffusion: {
    title: "Diffusion policy",
    what: "A model that learns to turn random noise, a little at a time, "
      + "into something realistic. Image generators work this way; a "
      + "diffusion policy produces a short sequence of robot actions "
      + "instead of a picture.",
    here: `Here the thing produced is a plan: ${R.denoiser.horizon} steps of three `
      + "numbers each (horizontal motion, vertical motion, grip).",
    link: { href: "https://diffusion-policy.cs.columbia.edu/",
            label: "Diffusion Policy (project page)" },
  },
  cnn: {
    title: "Convolutional network",
    what: "A network that slides small learned filters over an image. Each "
      + "filter answers “how strongly does this pattern appear here?”, so "
      + "its output, a channel, is a map of where its pattern was found. "
      + "Later blocks find patterns among the earlier ones.",
    here: `The last block leaves ${R.vision.map} × ${R.vision.map} maps, one per channel.`,
    link: { href: "https://cs231n.github.io/convolutional-networks/",
            label: "Convolutional networks (Stanford CS231n)" },
  },
  softmax: {
    title: "Spatial softmax",
    what: "A softmax turns a list of scores into shares that add up to one. "
      + "Applied over the positions of a map, it says how much of the "
      + "pattern is at each place; the average position under those shares "
      + "is one (x, y) point.",
    here: `It turns each frame into ${R.vision.keypoints} points. Passing on only positions, `
      + "not pictures, suits a controller that mainly needs to know where "
      + "things are.",
    link: { href: "https://arxiv.org/abs/1509.06113",
            label: "Deep Spatial Autoencoders (paper)" },
  },
  embedding: {
    title: "Embedding",
    what: "A list of numbers that stands for a word or a category. The "
      + "numbers start random and are learned with the rest of the network.",
    here: "Each object colour and each destination has its own list of "
      + `${R.vision.embedDim}. “Red” is not given as a colour value; the network learns what `
      + "the token should make it look for.",
    link: { href: "https://developers.google.com/machine-learning/crash-course/embeddings",
            label: "Embeddings (Google’s ML course)" },
  },
  film: {
    title: "FiLM conditioning",
    what: "Feature-wise linear modulation: one input changes how a network "
      + "processes another. From the first input it computes, for every "
      + "channel, a scale and a shift, and applies them to the channel: "
      + "new = old × (1 + scale) + shift. A scale can turn a channel up or "
      + "switch it off.",
    here: "The instruction turns the vision network’s channels up and down, "
      + "so the same frame is read differently for “red” and for “green”. "
      + "The denoiser takes in the scene summary, the instruction and "
      + "the noise level the same way.",
    link: { href: "https://distill.pub/2018/feature-wise-transformations/",
            label: "Feature-wise transformations (Distill)" },
  },
  unet: {
    title: "1-D U-Net",
    what: "A network that shrinks its input step by step, then expands it "
      + "back to full length, with shortcuts from each shrinking step to "
      + "the matching expanding one. The narrow middle sees the whole; the "
      + "shortcuts keep the detail. Invented for images.",
    here: `The input is a plan of ${R.denoiser.horizon} actions, so it runs along time rather `
      + "than over a picture (hence 1-D).",
    link: { href: "https://arxiv.org/abs/1505.04597", label: "U-Net (paper)" },
  },
  ddim: {
    title: "Denoising in few steps",
    what: "The model is trained on 100 levels of noise. Starting from pure "
      + "noise, it predicts the noise, removes part of it, and repeats at a "
      + "lower level. DDIM is a way to skip most levels with little loss.",
    here: `It visits ${R.denoiser.ddimSteps} of the 100 levels. Nothing random happens after the `
      + "starting noise, so the same noise and the same frames give the "
      + "same plan.",
    link: { href: "https://lilianweng.github.io/posts/2021-07-11-diffusion-models/",
            label: "What are diffusion models? (Lil’Log)" },
  },
  auxiliary: {
    title: "Auxiliary head",
    what: "An extra output trained on a second, related task. It is not "
      + "wanted for its answers: learning to give them shapes the part of "
      + "the network both tasks share.",
    here: "The policy’s location head is one. At run time it is gone, and "
      + "what it taught the summary stays.",
    link: { href: "https://www.ruder.io/multi-task/",
            label: "Multi-task learning (Sebastian Ruder)" },
  },
  // ---- training ---------------------------------------------------------
  imitation: {
    title: "Imitation learning",
    what: "Learning to act by copying: given what the teacher saw, predict "
      + "what the teacher did. There is no reward and no trial and error.",
    here: "The teacher is a program, so demonstrations are cheap, and the "
      + "same situation always gets the same action.",
    link: { href: "https://arxiv.org/abs/1811.06711",
            label: "An Algorithmic Perspective on Imitation Learning (paper)" },
  },
  takeover: {
    title: "Learning from recoveries",
    what: "A copier’s small errors lead to situations its teacher never got "
      + "into, where it has nothing to copy. The usual cure is to let the "
      + "learner act and record what the teacher would do from there. The "
      + "best-known method of this kind is DAgger.",
    here: "Takeover episodes are collected once, after stage 1.",
    link: { href: "https://arxiv.org/abs/1011.0686", label: "DAgger (paper)" },
  },
  schedule: {
    title: "Learning rate and its schedule",
    what: "The learning rate is how far each training step moves the "
      + "weights. Warm-up raises it from almost nothing over the first "
      + "steps; cosine decay then lowers it along half a cosine wave, so "
      + "the last steps only fine-tune.",
    here: "Stage 2 starts from a trained model, so it uses half of stage 1’s "
      + "rate.",
    link: { href: "https://d2l.ai/chapter_optimization/lr-scheduler.html",
            label: "Schedules (Dive into Deep Learning)" },
  },
  loss: {
    title: "Loss",
    what: "The number training makes smaller: how wrong the network was on "
      + "a batch of examples. Several losses can be added, each with a "
      + "weight that says how much it matters.",
    here: "The diffusion loss is the squared difference between the noise "
      + "that was added to the teacher’s plan and the noise the network "
      + "guessed.",
    link: { href: "https://developers.google.com/machine-learning/crash-course/linear-regression/loss",
            label: "Loss (Google’s ML course)" },
  },
  adamw: {
    title: "AdamW",
    what: "A widely used way of turning the loss into weight updates. It "
      + "keeps a step size per weight, from how large and how steady that "
      + "weight’s recent updates were, and also pulls weights slightly "
      + "toward zero (weight decay).",
    here: "All three networks are trained with it.",
    link: { href: "https://arxiv.org/abs/1711.05101",
            label: "Decoupled Weight Decay Regularization (paper)" },
  },
  ema: {
    title: "Exponential moving average",
    what: "A running average of the weights that favours recent ones. "
      + "Training jitters from step to step; the average is steadier and "
      + "often works better.",
    here: "Only the policy uses it: the averaged weights are the ones that "
      + "are tested and shipped.",
    link: { href: "https://arxiv.org/abs/2411.18704",
            label: "Exponential Moving Average of Weights (paper)" },
  },
  seed: {
    title: "Seed",
    what: "The number that starts the random generator. Another seed means "
      + "other starting weights and another order of examples, and so a "
      + "different trained model from the same recipe.",
    here: "Comparing three shows whether a result comes from the recipe or "
      + "from luck.",
    link: { href: "https://en.wikipedia.org/wiki/Random_seed",
            label: "Random seed (Wikipedia)" },
  },
  // ---- the language layer -----------------------------------------------
  vlm: {
    title: "Vision-language model",
    what: "A language model that also reads images: the image is turned "
      + "into a row of vectors that sit in the text like words.",
    here: "Large ones start from models trained on much of the internet. "
      + "This one starts from random weights and has only ever seen this "
      + "world.",
    link: { href: "https://huggingface.co/blog/vlms",
            label: "Vision language models explained (Hugging Face)" },
  },
  transformer: {
    title: "Transformer",
    what: "The network behind most language models. In each layer every "
      + "position looks at the others and takes in what it finds relevant "
      + "(attention). Heads do this several times in parallel, each looking "
      + "for something else; the width is how many numbers describe a "
      + "position.",
    here: `${R.lang.layers} layers of ${R.lang.heads} heads, each position ${R.lang.width} numbers. The image tokens may `
      + "look at each other freely; the text after them only backward.",
    link: { href: "https://jalammar.github.io/illustrated-transformer/",
            label: "The Illustrated Transformer (Jay Alammar)" },
  },
  working: {
    title: "Writing out the working",
    what: "A language model can use what it has already written. Having it "
      + "write intermediate steps before the answer (chain of thought) "
      + "makes answers that take several steps more reliable.",
    here: "The steps have a fixed form: what is in the scene and where, then "
      + "what each phrase refers to. Training shows them written out in "
      + "full. The done check skips them and answers at once.",
    link: { href: "https://arxiv.org/abs/2201.11903",
            label: "Chain-of-thought prompting (paper)" },
  },
  nexttoken: {
    title: "Next-token prediction",
    what: "How language models are trained: shown a text up to some point, "
      + "guess the next word or marker, for every point in the text.",
    here: "Only the working and the answer count; the prompt is never "
      + "something to predict.",
    link: { href: "https://jalammar.github.io/illustrated-gpt2/",
            label: "The Illustrated GPT-2 (Jay Alammar)" },
  },
  // ---- the forecast -----------------------------------------------------
  worldmodel: {
    title: "World model",
    what: "A network that predicts what will happen next given what is seen "
      + "and what will be done. An agent can then try actions in its head "
      + "before taking one.",
    here: "It predicts where things will be, not future pictures.",
    link: { href: "https://worldmodels.github.io/",
            label: "World Models (Ha and Schmidhuber)" },
  },
  entity: {
    title: "Entity tokens",
    what: "Describing a scene by one vector per thing in it, rather than "
      + "one for everything. What is learned about how things move and "
      + "collide then applies to each of them.",
    here: `Each is 64 numbers. A colour that is not in the scene is scaled `
      + "toward zero, so it neither sends nor receives anything.",
    link: { href: "https://arxiv.org/abs/2012.05208",
            label: "On the Binding Problem in Artificial Neural Networks (paper)" },
  },
  messages: {
    title: "Message passing",
    what: "The computing step of a graph network: every item sends each "
      + "other item a message computed from the two of them, adds up what "
      + "it receives, and updates itself.",
    here: "The gripper, the objects and the pedestal are the items. Two "
      + "rounds let an effect travel through a third thing: the gripper "
      + "moves a block, and the block moves what rests on it.",
    link: { href: "https://distill.pub/2021/gnn-intro/",
            label: "A Gentle Introduction to Graph Neural Networks (Distill)" },
  },
  lookahead: {
    title: "Choosing by forecast",
    what: "Propose several plans, forecast each, carry out the start of the "
      + "best, then do it again from the new situation. In control this is "
      + "model predictive control.",
    here: "The plans come from the policy, so every candidate is already a "
      + "sensible one; the predictor only has to rank them.",
    link: { href: "https://en.wikipedia.org/wiki/Model_predictive_control",
            label: "Model predictive control (Wikipedia)" },
  },
  // ---- the browser ------------------------------------------------------
  onnx: {
    title: "ONNX",
    what: "A file format for trained networks that many programs can run, "
      + "whatever they were trained with.",
    here: "The networks are trained in PyTorch; the page runs the exported "
      + "files with ONNX Runtime Web.",
    link: { href: "https://onnx.ai/", label: "ONNX" },
  },
};

/** One piece of a marked text: plain words, or a term and its words. */
export type Piece = { text: string; term?: string };

/** "a [[film|FiLM]] layer" -> its pieces. An unknown term throws. */
export function pieces(text: string): Piece[] {
  return text.split(/(\[\[[a-z]+\|[^\]]+\]\])/).filter((s) => s !== "")
    .map((s) => {
      const m = /^\[\[([a-z]+)\|([^\]]+)\]\]$/.exec(s);
      if (!m) return { text: s };
      if (!(m[1] in GLOSSARY)) throw new Error(`no glossary entry ${m[1]}`);
      return { text: m[2], term: m[1] };
    });
}

/** The text as it reads, without the marks (labels, descriptions). */
export const plain = (text: string): string =>
  pieces(text).map((p) => p.text).join("");
