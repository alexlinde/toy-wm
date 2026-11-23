/**
 * System 2 in the browser: TS half of toy_wm/lang/vocab.py (tokenizer,
 * sequence layout), model.py (greedy two-stage decoding with the same
 * bans, stop rules and budgets as `predict`) and the answer parsing of
 * loop.py (classify_grounding, classify_whatnow) and tasks.py
 * (canonical_prompt). The model runs as two ONNX graphs exported by
 * scripts/export_lang_web.py: vision (frame -> 64 image tokens) and
 * decoder (image tokens + the tokens appended since the last call + the
 * key/value cache -> next-token logits + the extended cache; the first
 * call carries the whole prompt prefix with an empty cache). Decoder
 * passes are the same as model.greedy_decode's, which recomputes the
 * full sequence each time. Fixtures:
 * web/fixtures/lang_io.json (tests/lang_io.test.ts).
 */

import * as ort from "onnxruntime-web";
import { OBS_PX } from "./raster";
import { WORLD_VERSION } from "./scenes";
import {
  DEST_OBJ, DEST_PED, OBJ_COLOR_NAMES, TILE_COLOR_NAMES,
} from "./scenes4";

// ---- vocabulary and tokenizer (vocab.py) -----------------------------------

export const SPECIAL_TOKENS: Record<string, number> = {
  "<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3, "<|user|>": 4,
  "<|assistant|>": 5, "<THINK>": 6, "</THINK>": 7, "<FINAL>": 8,
  "</FINAL>": 9, "<IMG_START>": 10, "<IMG_END>": 11, "<IMG>": 12,
};
export const NUM_IMG_TOKENS = 64;
export const IMG_POS_START = 2;
export const PREFIX_LEN = 2 + NUM_IMG_TOKENS + 1;
export const MAX_SEQ_LEN = 256;

/** vocab.preprocess_text: lowercase, '.' as its own token, drop
 * everything but a-z 0-9 '.' and spaces, collapse whitespace. */
export function preprocessText(text: string): string {
  let t = text.toLowerCase();
  t = t.split(".").join(" . ");
  t = t.replace(/[^a-z0-9. ]/g, "");
  return t.split(" ").filter((w) => w !== "").join(" ");
}

export interface Tokenized {
  ids: number[];
  words: string[];
  /** words not in the closed vocabulary (each became <UNK>) */
  unknown: string[];
}

/** vocab.Tokenizer over the checkpoint's own vocabulary (word -> id). */
export class Tokenizer {
  readonly vocab: Record<string, number>;
  private readonly idToWord: Map<number, string>;
  readonly specialIds: Set<number>;

  constructor(vocab: Record<string, number>) {
    for (const [w, i] of Object.entries(SPECIAL_TOKENS)) {
      if (vocab[w] !== i) {
        throw new Error(`special token ${w} must have id ${i}`);
      }
    }
    const ids = Object.values(vocab).sort((a, b) => a - b);
    if (ids.some((v, k) => v !== k)) {
      throw new Error("vocabulary ids must be 0..V-1");
    }
    this.vocab = { ...vocab };
    this.idToWord = new Map(Object.entries(vocab).map(([w, i]) => [i, w]));
    this.specialIds = new Set(Object.values(SPECIAL_TOKENS));
  }

  get size(): number {
    return this.idToWord.size;
  }

  id(word: string): number {
    const v = this.vocab[word];
    if (v === undefined) throw new Error(`not in the vocabulary: ${word}`);
    return v;
  }

  /** Tokenizer.tokenize(text, allow_unk=True): unknown words map to
   * <UNK> and are listed. */
  tokenize(text: string): Tokenized {
    const words = preprocessText(text).split(" ").filter((w) => w !== "");
    const ids: number[] = [];
    const unknown: string[] = [];
    for (const w of words) {
      const v = Object.prototype.hasOwnProperty.call(this.vocab, w)
        ? this.vocab[w] : undefined;
      if (v !== undefined) ids.push(v);
      else { ids.push(SPECIAL_TOKENS["<UNK>"]); unknown.push(w); }
    }
    return { ids, words, unknown };
  }

  /** Tokenizer.decode_words: ids -> words, special tokens skipped. */
  decodeWords(ids: number[]): string[] {
    const out: string[] = [];
    for (const t of ids) {
      const w = this.idToWord.get(t);
      if (w === undefined) continue;
      if (w.startsWith("<") && w.endsWith(">")) continue;
      out.push(w);
    }
    return out;
  }
}

/** vocab.prompt_prefix_ids: [BOS] <IMG_START> <IMG>x64 <IMG_END>
 * <|user|> prompt <|assistant|> <THINK>. */
export function promptPrefixIds(promptIds: number[]): number[] {
  const S = SPECIAL_TOKENS;
  return [S["<BOS>"], S["<IMG_START>"],
          ...new Array<number>(NUM_IMG_TOKENS).fill(S["<IMG>"]),
          S["<IMG_END>"], S["<|user|>"], ...promptIds, S["<|assistant|>"],
          S["<THINK>"]];
}

// ---- greedy decoding (model.greedy_decode, one row) ------------------------

/** One decoding session over one frame: given the tokens appended since
 * its previous call (the whole prompt prefix on the first), the logits
 * for the next token. It holds the key/value cache. */
export interface DecoderFn {
  (newIds: number[]): Promise<Float32Array>;
}

export interface Decoded {
  traceIds: number[];
  answerIds: number[];
  /** decoder passes run */
  passes: number;
}

/** Two-stage greedy decoding, temperature 0 (model.greedy_decode for one
 * row): stage 1 (trace) bans every special token but </THINK>, stage 2
 * (answer) every special but </FINAL>; argmax takes the first maximum
 * (torch.argmax). Stage 1 ends on </THINK>, after maxTrace tokens, or at
 * MAX_SEQ_LEN - 4; stage 2 on </FINAL>, after maxAnswer tokens, or at
 * MAX_SEQ_LEN - 1. */
export async function greedyDecode(decode: DecoderFn, promptIds: number[],
                                   maxTrace: number, maxAnswer: number):
    Promise<Decoded> {
  const S = SPECIAL_TOKENS;
  const specials = Object.values(S);
  const seq = promptPrefixIds(promptIds);
  const traceIds: number[] = [];
  const answerIds: number[] = [];
  let stage = 1, count = 0, passes = 0, fed = 0;
  while (stage < 3) {
    const lg = await decode(seq.slice(fed));
    fed = seq.length;
    passes++;
    const allow = stage === 1 ? S["</THINK>"] : S["</FINAL>"];
    let best = -1, bestV = -Infinity;
    for (let i = 0; i < lg.length; i++) {
      if (i !== allow && specials.includes(i)) continue;
      if (best < 0 || lg[i] > bestV) { best = i; bestV = lg[i]; }
    }
    const nxt = best;
    count++;
    if (stage === 1) {
      if (nxt === S["</THINK>"]) {
        seq.push(S["</THINK>"], S["<FINAL>"]);
        stage = 2; count = 0;
        continue;
      }
      traceIds.push(nxt);
      seq.push(nxt);
      if (count >= maxTrace || seq.length >= MAX_SEQ_LEN - 4) {
        seq.push(S["</THINK>"], S["<FINAL>"]);
        stage = 2; count = 0;
      }
    } else {
      if (nxt === S["</FINAL>"]) { stage = 3; continue; }
      answerIds.push(nxt);
      seq.push(nxt);
      if (count >= maxAnswer || seq.length >= MAX_SEQ_LEN - 1) stage = 3;
    }
  }
  return { traceIds, answerIds, passes };
}

// ---- answers (loop.py / tasks.py) ------------------------------------------

export const PEDESTAL = "pedestal";
export const THEN = "then";
export const DONE = "done";
export const NONE = "none";
/** the refusal: every named thing is there, but the stack asked for is
 * not allowed (R9 amendment #44; tasks.CANNOT) */
export const CANNOT = "cannot";

/** (object colour word, destination word: a tile colour, "pedestal", or
 * the other object's colour: on that object, a stack) */
export type Pair = [string, string];

const OBJ_WORDS = OBJ_COLOR_NAMES as readonly string[];

/** The destination word names an object (facts.is_stack_dest). */
export function isStackPair(p: Pair): boolean {
  return OBJ_WORDS.includes(p[1]);
}

/** loop._is_pair: an object colour, then a tile colour, the pedestal or
 * a different object colour. */
export function isPair(oc: string, dw: string): boolean {
  return OBJ_WORDS.includes(oc)
    && ((TILE_COLOR_NAMES as readonly string[]).includes(dw)
        || dw === PEDESTAL || (OBJ_WORDS.includes(dw) && dw !== oc));
}

export type Grounding =
  | { kind: "pairs"; pairs: Pair[] }
  | { kind: "none" } | { kind: "cannot" } | { kind: "malformed" };

/** loop.classify_grounding. */
export function classifyGrounding(a: string[]): Grounding {
  if (a.length === 1 && a[0] === NONE) return { kind: "none" };
  if (a.length === 1 && a[0] === CANNOT) return { kind: "cannot" };
  if (a.length === 2 && isPair(a[0], a[1])) {
    return { kind: "pairs", pairs: [[a[0], a[1]]] };
  }
  if (a.length === 5 && a[2] === THEN && isPair(a[0], a[1])
      && isPair(a[3], a[4])) {
    return { kind: "pairs", pairs: [[a[0], a[1]], [a[3], a[4]]] };
  }
  return { kind: "malformed" };
}

export type WhatNow =
  | { kind: "pair"; pair: Pair } | { kind: "done" } | { kind: "none" }
  | { kind: "cannot" } | { kind: "malformed" };

/** loop.classify_whatnow. */
export function classifyWhatnow(a: string[]): WhatNow {
  if (a.length === 1 && a[0] === DONE) return { kind: "done" };
  if (a.length === 1 && a[0] === NONE) return { kind: "none" };
  if (a.length === 1 && a[0] === CANNOT) return { kind: "cannot" };
  if (a.length === 2 && isPair(a[0], a[1])) {
    return { kind: "pair", pair: [a[0], a[1]] };
  }
  return { kind: "malformed" };
}

/** tasks.canonical_prompt: `<colour> on <dest>` [`then <colour> on
 * <dest>`]; a stack clause is `<colour> on <object colour>`. */
export function canonicalPrompt(pairs: Pair[]): string[] {
  const out: string[] = [];
  pairs.forEach(([oc, dw], k) => {
    if (k) out.push(THEN);
    out.push(oc, "on", dw);
  });
  return out;
}

/** The done prompt `is <colour> on <dest>` (loop.run_episode). */
export function donePrompt(p: Pair): string[] {
  return ["is", p[0], "on", p[1]];
}

/** loop.pair_ids: the policy's [object colour id, destination id]
 * (DEST_PED for the pedestal, DEST_OBJ for an object colour: on the
 * other object). */
export function pairIds(p: Pair): [number, number] {
  const o = OBJ_WORDS.indexOf(p[0]);
  const d = p[1] === PEDESTAL ? DEST_PED
    : OBJ_WORDS.includes(p[1]) ? DEST_OBJ
    : (TILE_COLOR_NAMES as readonly string[]).indexOf(p[1]);
  if (o < 0 || d < 0) throw new Error(`not a pair: ${p.join(" ")}`);
  return [o, d];
}

export function samePair(a: Pair | null, b: Pair | null): boolean {
  return a !== null && b !== null && a[0] === b[0] && a[1] === b[1];
}

/** Why the model refused a stack, read from its trace (the reason step
 * tasks.legality writes last, before `cannot`): `<colour> twice .` (an
 * object on itself), `<colour> is a ball .` (the base is a ball),
 * `<colour> not first .` (two steps not of the form "A on a tile or the
 * pedestal, then B on A"). Null when the trace does not end in one. */
export type StackRefusal =
  { reason: "twice" | "ball" | "order"; colour: string; step: string[] };

export function refusalOf(trace: string[]): StackRefusal | null {
  const t = trace;
  const n = t.length;
  if (n < 3 || t[n - 1] !== ".") return null;
  const tail = (k: number) => t.slice(n - k);
  if (n >= 3 && t[n - 2] === "twice" && OBJ_WORDS.includes(t[n - 3])) {
    return { reason: "twice", colour: t[n - 3], step: tail(3) };
  }
  if (n >= 5 && t[n - 4] === "is" && t[n - 3] === "a" && t[n - 2] === "ball"
      && OBJ_WORDS.includes(t[n - 5])) {
    return { reason: "ball", colour: t[n - 5], step: tail(5) };
  }
  if (n >= 4 && t[n - 3] === "not" && t[n - 2] === "first"
      && OBJ_WORDS.includes(t[n - 4])) {
    return { reason: "order", colour: t[n - 4], step: tail(4) };
  }
  return null;
}

// ---- routing typed text ----------------------------------------------------

/** How typed text reaches the model. System 2 has no task token: the
 * call kind is the prompt's form (tasks.py), and every form the
 * generators emit starts with a word that names it. Instructions
 * (grounding, stacks included: `put the green ball on the red block`)
 * start with one of tasks.VERBS; questions with the lead word of a
 * question template (tasks.question_sample: `is there a`, `can you see
 * a`, `what colour/shape/is`, `what is on`, `is the <colour> <shape> on`,
 * `where is`, `how many`, `which is left`). A done prompt `is <colour>
 * on <dest>` (no article) is also sent as a question; questionForm tells
 * the two `is ... on` forms apart. Anything else is not run. */
export const ROUTE_TABLE = {
  instruction: ["put", "move", "place", "push"],
  question: ["is", "can", "what", "where", "how", "which"],
} as const;

export type Route = "instruction" | "question" | "unrouted" | "empty";

/** Which question form typed words are (for the page's labels; the model
 * reads the words alone): the done prompt `is <colour> on <dest>`, the
 * `is_on` question `is the <colour> <shape> on <the ...>`, `what is on
 * <the ...>` (what_on), or any other question. */
export type QuestionForm = "done" | "is_on" | "what_on" | "other";

export function questionForm(w: string[]): QuestionForm {
  if (w.length === 4 && w[0] === "is" && w[2] === "on" && w[1] !== "the") {
    return "done";
  }
  if (w.length >= 6 && w[0] === "is" && w[1] === "the" && w[4] === "on") {
    return "is_on";
  }
  if (w.length >= 4 && w[0] === "what" && w[1] === "is" && w[2] === "on") {
    return "what_on";
  }
  return "other";
}

export function routeOf(words: string[]): Route {
  if (words.length === 0) return "empty";
  const w = words[0];
  if ((ROUTE_TABLE.instruction as readonly string[]).includes(w)) {
    return "instruction";
  }
  if ((ROUTE_TABLE.question as readonly string[]).includes(w)) {
    return "question";
  }
  return "unrouted";
}

// ---- the browser runner ----------------------------------------------------

/** web/public/model/lang/manifest.json (scripts/export_lang_web.py). */
export interface LangManifest {
  id: string;
  vision_file: string;
  decoder_file: string;
  vocab: Record<string, number>;
  special: Record<string, number>;
  layout: { prefix_len: number; img_pos_start: number;
            num_img_tokens: number; max_seq_len: number };
  hidden_dim: number;
  /** key/value cache dimensions: past [layers, 2, 1, heads, T, head_dim] */
  kv: { layers: number; heads: number; head_dim: number };
  max_trace: number;
  max_answer: number;
  k_done: number;
  cadence: number;
  obs_px: number;
  world_version: number;
  constants_hash: string;
  ckpt: { path: string; sha256: string; step: number | null };
  bytes: { vision: number; decoder: number };
}

export interface Prediction {
  trace: string[];
  answer: string[];
  traceIds: number[];
  answerIds: number[];
  passes: number;
  ms: number;
  /** where the time went: vision graph, the first decoder pass (the
   * prompt prefix), every later pass together */
  split: { visionMs: number; prefixMs: number; stepsMs: number };
}

const yieldToUI = () => new Promise<void>((r) => setTimeout(r, 0));

export class System2Runner {
  manifest: LangManifest | null = null;
  tok: Tokenizer | null = null;
  private vision: ort.InferenceSession | null = null;
  private decoder: ort.InferenceSession | null = null;
  private baseUrl = "";
  /** yield to the event loop between decoder passes (browser UI) */
  yieldBetweenPasses = true;
  createSession: (url: string) => Promise<ort.InferenceSession> =
    (url) => ort.InferenceSession.create(url, { executionProviders: ["wasm"] });

  async loadManifest(baseUrl: string): Promise<LangManifest> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    const res = await fetch(`${baseUrl}/manifest.json`);
    if (!res.ok) throw new Error(`language model manifest: HTTP ${res.status}`);
    const m: LangManifest = await res.json();
    this.useManifest(m, baseUrl);
    return m;
  }

  useManifest(m: LangManifest, baseUrl: string): void {
    if (m.obs_px !== OBS_PX || m.world_version !== WORLD_VERSION) {
      throw new Error(`language model is for world v${m.world_version} at `
        + `${m.obs_px} px; this viewer is world v${WORLD_VERSION} at `
        + `${OBS_PX} px`);
    }
    const L = m.layout;
    if (L.prefix_len !== PREFIX_LEN || L.img_pos_start !== IMG_POS_START
        || L.num_img_tokens !== NUM_IMG_TOKENS
        || L.max_seq_len !== MAX_SEQ_LEN) {
      throw new Error("language model sequence layout differs from this "
                      + "viewer's");
    }
    this.manifest = m;
    this.tok = new Tokenizer(m.vocab);
    this.baseUrl = baseUrl;
  }

  async load(): Promise<void> {
    const m = this.manifest;
    if (!m) throw new Error("language manifest not loaded");
    if (!this.vision) {
      this.vision = await this.createSession(`${this.baseUrl}/${m.vision_file}`);
    }
    if (!this.decoder) {
      this.decoder = await this.createSession(
        `${this.baseUrl}/${m.decoder_file}`);
    }
  }

  isLoaded(): boolean {
    return this.vision !== null && this.decoder !== null;
  }

  /** frame uint8 [OBS_PX, OBS_PX, 3] -> image tokens [1, 64, H]. */
  async encode(frame: Uint8Array): Promise<ort.Tensor> {
    if (!this.vision) throw new Error("language model not loaded");
    const f = new Float32Array(frame.length);
    for (let i = 0; i < frame.length; i++) f[i] = frame[i];
    const out = await this.vision.run({
      frame: new ort.Tensor("float32", f, [1, OBS_PX, OBS_PX, 3]) });
    return out["img_tokens"];
  }

  /** A decoding session over one frame's image tokens: starts with an
   * empty cache and feeds each call's `present` back as `past`. */
  decoderFor(img: ort.Tensor): DecoderFn {
    const kv = (this.manifest as LangManifest).kv;
    let past: ort.Tensor = new ort.Tensor("float32", new Float32Array(0),
      [kv.layers, 2, 1, kv.heads, 0, kv.head_dim]);
    return async (ids: number[]) => {
      if (!this.decoder) throw new Error("language model not loaded");
      const out = await this.decoder.run({
        img_tokens: img, past,
        ids: new ort.Tensor("int64",
          BigInt64Array.from(ids.map((v) => BigInt(v))), [1, ids.length]),
      });
      past = out["present"];
      if (this.yieldBetweenPasses) await yieldToUI();
      return out["logits"].data as Float32Array;
    };
  }

  /** model.predict: one frame + prompt words -> trace and answer words
   * (greedy). Unknown words become <UNK> (callers refuse them first). */
  async predict(frame: Uint8Array, promptWords: string[]):
      Promise<Prediction> {
    const m = this.manifest;
    const tok = this.tok;
    if (!m || !tok) throw new Error("language manifest not loaded");
    const t0 = performance.now();
    const ids = tok.tokenize(promptWords.join(" ")).ids;
    const img = await this.encode(frame);
    const visionMs = performance.now() - t0;
    const inner = this.decoderFor(img);
    const passMs: number[] = [];
    const timed: DecoderFn = async (newIds) => {
      const t = performance.now();
      const lg = await inner(newIds);
      passMs.push(performance.now() - t);
      return lg;
    };
    const d = await greedyDecode(timed, ids, m.max_trace, m.max_answer);
    return { trace: tok.decodeWords(d.traceIds),
             answer: tok.decodeWords(d.answerIds), traceIds: d.traceIds,
             answerIds: d.answerIds, passes: d.passes,
             ms: performance.now() - t0,
             split: { visionMs, prefixMs: passMs[0],
                      stepsMs: passMs.slice(1).reduce((a, b) => a + b, 0) } };
  }
}
