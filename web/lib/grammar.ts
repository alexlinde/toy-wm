/**
 * The deterministic part of the language layer's samples: TS twin of
 * toy_wm/lang/tasks.py grounding_from_clauses, whatnow_from_pairs,
 * oracle_done and the answer of every question form (question_sample,
 * _what_on, _is_on; R9 amendment #44 for stacking and the two new
 * question types). Given a frame's facts (lib/facts.ts) and a prompt, it
 * writes the trace and answer a perfect System 2 would. NOT a model input
 * and not used to answer anything on the page: the page shows what the
 * model wrote. It pins the grammar the page's decoding, routing and chips
 * rely on against Python goldens (web/fixtures/lang_grammar.json,
 * tests/lang_grammar.test.ts).
 */

import {
  AIR, FLOOR, FrameFacts, FrameObj, PEDESTAL, delivered, finished,
  isStackDest,
} from "./facts";
import {
  CANNOT, CANON_SHAPE, Clause, OBJ_COLOURS, SHAPE_PLURALS, SHAPE_WORDS,
  TILE_COLOURS, legality, parseClauses, resolveDest, resolveObj, ux,
} from "./phrases";

export const NONE = "none";
export const THEN = "then";
export const DONE = "done";

export interface GoldSample {
  trace: string[] | null;
  answer: string[];
}

/** tasks.enumeration: objects left to right, then tiles, then the
 * pedestal; ties in whole units break by colour name. */
export function enumeration(f: FrameFacts): string[] {
  const by = <T extends { x: number; colour: string }>(a: T, b: T) =>
    ux(a.x) - ux(b.x) || (a.colour < b.colour ? -1 : a.colour > b.colour ? 1 : 0);
  const out: string[] = [];
  for (const o of [...f.objects].sort(by)) {
    out.push(o.colour, o.shape, "at", String(ux(o.x)), ".");
  }
  for (const t of [...f.tiles].sort(by)) {
    out.push(t.colour, "tile", "at", String(ux(t.x)), ".");
  }
  out.push("pedestal", "at", String(ux(f.pedX)), ".");
  return out;
}

const pairsAnswer = (pairs: [string, string][]) =>
  pairs.flatMap(([o, d], k) => k ? [THEN, o, d] : [o, d]);

/** tasks.grounding_from_clauses (the oracle's grounding for words that
 * parse; anything else answers `none` with no trace). */
export function groundingSample(f: FrameFacts, words: string[]):
    GoldSample {
  const cls = parseClauses(words);
  if (cls === null) return { trace: null, answer: [NONE] };
  return groundingFromClauses(f, cls);
}

export function groundingFromClauses(f: FrameFacts, cls: Clause[]):
    GoldSample {
  const trace = enumeration(f);
  const pairs: [string, string][] = [];
  let resolved = true;
  for (const c of cls) {
    const oc = resolveObj(f, c.objKind, c.obj);
    const dw = resolveDest(f, c.destKind, c.dest);
    trace.push(...c.obj, "is", oc ?? NONE, ".");
    if (c.destKind !== "pedestal") trace.push(...c.dest, "is", dw ?? NONE, ".");
    if (oc === null || dw === null) resolved = false;
    else pairs.push([oc, dw]);
  }
  if (!resolved) return { trace, answer: [NONE] };
  const bad = legality(f, pairs);
  if (bad) return { trace: [...trace, ...bad.step], answer: [CANNOT] };
  return { trace, answer: pairsAnswer(pairs) };
}

/** tasks.parse_canonical: pairs of a canonical what-now prompt, or null. */
export function parseCanonical(words: string[]): [string, string][] | null {
  const parts: string[][] = [[]];
  for (const w of words) {
    if (w === THEN) parts.push([]);
    else parts[parts.length - 1].push(w);
  }
  const out: [string, string][] = [];
  for (const p of parts) {
    if (p.length !== 3 || p[1] !== "on" || !OBJ_COLOURS.includes(p[0])
        || !(p[2] === PEDESTAL || TILE_COLOURS.includes(p[2])
             || OBJ_COLOURS.includes(p[2]))) return null;
    out.push([p[0], p[2]]);
  }
  return out.length >= 1 && out.length <= 2 ? out : null;
}

/** tasks.oracle_whatnow / whatnow_from_pairs. */
export function whatnowSample(f: FrameFacts, words: string[]): GoldSample {
  const pairs = parseCanonical(words);
  if (pairs === null) return { trace: null, answer: [NONE] };
  const trace = enumeration(f);
  const objs = new Map(f.objects.map((o) => [o.colour, o]));
  const tiles = new Set(f.tiles.map((t) => t.colour));
  let absent: string | null = null;
  for (const [oc, dw] of pairs) {
    for (const w of [oc, dw]) {
      if (absent === null && w !== PEDESTAL && !objs.has(w) && !tiles.has(w)) {
        absent = w;
      }
    }
  }
  if (absent !== null) {
    return { trace: [...trace, absent, "is", NONE, "."], answer: [NONE] };
  }
  const bad = legality(f, pairs);
  if (bad) return { trace: [...trace, ...bad.step], answer: [CANNOT] };
  for (const [oc, dw] of pairs) {
    const d = delivered(f, objs.get(oc) as FrameObj, dw);
    trace.push(oc, "on", dw, "is", ...(d ? [] : ["not"]), DONE, ".");
    if (!d) return { trace, answer: [oc, dw] };
  }
  return { trace, answer: [DONE] };
}

/** tasks.oracle_done: `is <colour> on <dest>` -> yes iff finished; an
 * absent object or destination answers no. No trace. */
export function doneSample(f: FrameFacts, words: string[]): GoldSample {
  if (words.length !== 4 || words[0] !== "is" || words[2] !== "on") {
    throw new Error(`not a done prompt: ${words.join(" ")}`);
  }
  const [, colour, , dest] = words;
  const o = f.objects.find((u) => u.colour === colour);
  const present = dest === PEDESTAL || f.tiles.some((t) => t.colour === dest)
    || f.objects.some((u) => u.colour === dest);
  const yes = o !== undefined && present && finished(f, o, dest);
  return { trace: null, answer: [yes ? "yes" : "no"] };
}

// ---- questions ------------------------------------------------------------

/** tasks._where_state: (trace words, answer words) of where o is. */
export function whereState(f: FrameFacts, o: FrameObj): [string[], string[]] {
  if (o.held) return [["held"], ["held"]];
  if (o.restingOn === PEDESTAL) return [["on", "pedestal"], [PEDESTAL]];
  if (o.restingOn === FLOOR) return [["on", "floor"], [FLOOR]];
  if (o.restingOn === AIR) return [["in", "air"], [AIR]];
  if (isStackDest(o.restingOn)) {
    const b = f.objects.find((u) => u.colour === o.restingOn) as FrameObj;
    return [["on", b.colour, b.shape], [b.colour, b.shape]];
  }
  return [["on", o.restingOn, "tile"], [o.restingOn]];
}

const hasObj = (f: FrameFacts, colour: string, shapeWord: string) =>
  f.objects.find((o) => o.colour === colour
                 && o.shape === CANON_SHAPE[shapeWord]) ?? null;

/** A `what is on` / `is ... on` destination reference: the words, its
 * kind and the restingOn value that is "on" it (tasks._on_refs); null if
 * the words are not one. */
export function onRef(words: string[]):
    { kind: "pedestal" | "tile" | "obj"; key: string } | null {
  if (words.length === 2 && words[0] === "the" && words[1] === "pedestal") {
    return { kind: "pedestal", key: PEDESTAL };
  }
  if (words.length === 3 && words[0] === "the" && words[2] === "tile"
      && TILE_COLOURS.includes(words[1])) {
    return { kind: "tile", key: words[1] };
  }
  if (words.length === 3 && words[0] === "the" && OBJ_COLOURS.includes(words[1])
      && (SHAPE_WORDS as readonly string[]).includes(words[2])) {
    return { kind: "obj", key: words[1] };
  }
  return null;
}

function onRefPresent(f: FrameFacts, words: string[], kind: string): boolean {
  if (kind === "pedestal") return true;
  if (kind === "tile") return f.tiles.some((t) => t.colour === words[1]);
  return hasObj(f, words[1], words[2]) !== null;
}

const eq = (a: string[], b: string[]) =>
  a.length === b.length && a.every((w, i) => w === b[i]);

/** The answer (and trace) of a question prompt in this frame, as
 * tasks.question_sample writes it; null if the words are not a question
 * form the generators emit. A done prompt is not a question (doneSample). */
export function questionSample(f: FrameFacts, w: string[]):
    GoldSample | null {
  const q = (step: string[], answer: string[]): GoldSample =>
    ({ trace: [...enumeration(f), ...step], answer });
  const objs = f.objects;
  const things = [...SHAPE_WORDS, "tile"] as string[];
  const allColours = [...OBJ_COLOURS, ...TILE_COLOURS];
  const exist = (colour: string, thing: string) => thing === "tile"
    ? f.tiles.some((t) => t.colour === colour) : hasObj(f, colour, thing) !== null;
  // exist_is / exist_see
  let lead: string[] | null = null;
  if (eq(w.slice(0, 3), ["is", "there", "a"])) lead = w.slice(0, 3);
  else if (eq(w.slice(0, 4), ["can", "you", "see", "a"])) lead = w.slice(0, 4);
  if (lead && w.length === lead.length + 2) {
    const [colour, thing] = w.slice(lead.length);
    if (!allColours.includes(colour) || !things.includes(thing)) return null;
    const yes = exist(colour, thing);
    return q(yes ? ["there", "is", "a", colour, thing, "."]
                 : ["there", "is", "no", colour, thing, "."],
             [yes ? "yes" : "no"]);
  }
  if (w.length === 5 && eq(w.slice(0, 4), ["what", "colour", "is", "the"])
      && (SHAPE_WORDS as readonly string[]).includes(w[4])) {
    const m = objs.filter((o) => o.shape === CANON_SHAPE[w[4]]);
    const ans = m.length === 0 ? NONE : m.length === 1 ? m[0].colour : "two";
    return q(["the", w[4], "is", ans, "."], [ans]);
  }
  if (w.length === 6 && eq(w.slice(0, 4), ["what", "shape", "is", "the"])
      && OBJ_COLOURS.includes(w[4]) && w[5] === "one") {
    const m = objs.find((o) => o.colour === w[4]);
    const ans = m ? m.shape : NONE;
    return q(["the", w[4], "one", "is", ans, "."], [ans]);
  }
  if (w.length === 5 && eq(w.slice(0, 3), ["where", "is", "the"])
      && OBJ_COLOURS.includes(w[3])
      && ([...SHAPE_WORDS, "one"] as string[]).includes(w[4])) {
    const o = objs.find((u) => u.colour === w[3]
      && (w[4] === "one" || u.shape === CANON_SHAPE[w[4]]));
    const [words, ans] = o ? whereState(f, o) : [[NONE], [NONE]];
    return q(["the", w[3], w[4], "is", ...words, "."], ans);
  }
  if (w.length === 5 && eq(w.slice(0, 3), ["what", "is", "the"])
      && (w[3] === "robot" || w[3] === "gripper") && w[4] === "holding") {
    const h = objs.find((o) => o.held);
    return h ? q(["holding", h.colour, h.shape, "."], [h.colour, h.shape])
      : q(["holding", "nothing", "."], ["nothing"]);
  }
  if (w.length === 3 && w[0] === "how" && w[1] === "many") {
    const s = Object.keys(SHAPE_PLURALS).find((k) => SHAPE_PLURALS[k] === w[2]);
    if (s === undefined) return null;
    const n = String(objs.filter((o) => o.shape === CANON_SHAPE[s]).length);
    return q(["number", "of", w[2], "is", n, "."], [n]);
  }
  if (w.length === 6 && eq(w.slice(0, 3), ["which", "is", "left"])
      && w[4] === "or") {
    const xOf = (c: string) => objs.find((o) => o.colour === c)?.x
      ?? f.tiles.find((t) => t.colour === c)?.x;
    const [a, b] = [w[3], w[5]];
    const xa = xOf(a), xb = xOf(b);
    if (xa === undefined || xb === undefined) return null;
    if (ux(xa) === ux(xb)) return q(["neither", "is", "left", "."], [NONE]);
    return ux(xa) < ux(xb) ? q([a, "is", "left", "of", b, "."], [a])
      : q([b, "is", "left", "of", a, "."], [b]);
  }
  // what_on (amendment #44)
  if (eq(w.slice(0, 3), ["what", "is", "on"])) {
    const ref = w.slice(3);
    const r = onRef(ref);
    if (r === null) return null;
    if (!onRefPresent(f, ref, r.kind)) return q([...ref, "is", NONE, "."], [NONE]);
    const m = objs.filter((o) => o.restingOn === r.key);
    const ans = m.length === 0 ? ["nothing"]
      : m.length === 1 ? [m[0].colour, m[0].shape] : ["two"];
    return q(["on", ...ref, "is", ...ans, "."], ans);
  }
  // is_on (amendment #44): `is the <colour> <shape> on <ref>`
  if (w.length >= 7 && w[0] === "is" && w[1] === "the" && w[4] === "on"
      && OBJ_COLOURS.includes(w[2])
      && (SHAPE_WORDS as readonly string[]).includes(w[3])) {
    const ref = w.slice(5);
    const r = onRef(ref);
    if (r === null || (r.kind === "obj" && ref[1] === w[2])) return null;
    const subj = hasObj(f, w[2], w[3]);
    if (subj === null) return q(["the", w[2], w[3], "is", NONE, "."], [NONE]);
    if (!onRefPresent(f, ref, r.kind)) return q([...ref, "is", NONE, "."], [NONE]);
    const [st] = whereState(f, subj);
    return q(["the", w[2], w[3], "is", ...st, "."],
             [subj.restingOn === r.key ? "yes" : "no"]);
  }
  return null;
}
