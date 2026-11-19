/**
 * The instruction and question grammar of toy_wm/lang/tasks.py, in TS,
 * for two page jobs that are NOT model inputs:
 *  - example chips: prompts built from the generators' own templates for
 *    the current scene (so every chip is something System 2 was trained
 *    to read);
 *  - the honest check: tasks.parse_clauses + resolve_obj / resolve_dest
 *    read the user's words against the frame the instruction starts on
 *    (the lab's t = 0; on the page, the world as the previous message
 *    left it), giving the pairs the words really mean (bookkeeping only,
 *    as loop.py computes truth; the loop never sees them). Words outside
 *    the grammar have no truth pairs.
 * Positions are whole units (tasks.ux); a tie is unresolvable. Fixture:
 * web/fixtures/lang_io.json `grammar` and the grounding samples
 * (tests/lang_io.test.ts).
 */

import { OBJ_COLOR_NAMES, Scene4Spec, TILE_COLOR_NAMES } from "./scenes4";
import { PEDESTAL, Pair, THEN } from "./lang";

export const OBJ_COLOURS = OBJ_COLOR_NAMES as readonly string[];
export const TILE_COLOURS = TILE_COLOR_NAMES as readonly string[];
export const SHAPE_WORDS = ["block", "cube", "ball"] as const;
export const SHAPE_PLURALS: Record<string, string> = {
  block: "blocks", cube: "cubes", ball: "balls" };
export const CANON_SHAPE: Record<string, string> = {
  block: "block", cube: "block", ball: "ball" };
export const VERBS = ["put", "move", "place", "push"] as const;
export const PREPS = ["on", "onto", "to"] as const;
export const OBJ_REF_KINDS =
  ["colour", "colour_shape", "shape", "position"] as const;
export const DEST_REF_KINDS = ["colour", "pedestal", "position",
                               "ped_relative"] as const;
export type ObjKind = (typeof OBJ_REF_KINDS)[number];
export type DestKind = (typeof DEST_REF_KINDS)[number];
/** reference combinations never in System 2's training samples */
export const HELDOUT_COMBOS: [ObjKind, DestKind][] = [
  ["shape", "position"], ["position", "ped_relative"],
  ["colour_shape", "ped_relative"], ["position", "colour"]];
export const MAX_UX = 63;
export const MAX_CLAUSES = 2;

export function ux(x: number): number {
  return Math.min(MAX_UX, Math.max(0, Math.floor(x + 0.5)));
}

// ---- single-frame facts the grammar reads ---------------------------------

export interface ObjFact { slot: number; colour: string; shape: string;
                           x: number }
export interface TileFact { colour: string; x: number }
export interface Facts { objects: ObjFact[]; tiles: TileFact[]; pedX: number }

/** Facts of a scene with its objects at x (default: their start x0). */
export function factsOf(s: Scene4Spec, xs: number[] | null): Facts {
  return {
    objects: s.objects.map((o, i) => ({
      slot: i, colour: OBJ_COLOURS[o.colorIdx], shape: o.shape,
      x: xs === null ? o.x0 : xs[i] })),
    tiles: [{ colour: TILE_COLOURS[s.tileColors[0]], x: s.tileXa },
            { colour: TILE_COLOURS[s.tileColors[1]], x: s.tileXb }],
    pedX: s.pedX,
  };
}

// ---- phrasings (tasks.obj_phrasings / dest_phrasings) -----------------------

export function objPhrasings(kind: ObjKind): string[][] {
  switch (kind) {
    case "colour": return OBJ_COLOURS.map((c) => ["the", c, "one"]);
    case "colour_shape":
      return OBJ_COLOURS.flatMap((c) => SHAPE_WORDS.map((s) => ["the", c, s]));
    case "shape": return SHAPE_WORDS.map((s) => ["the", s]);
    case "position":
      return [["the", "left", "one"], ["the", "right", "one"],
              ...["leftmost", "rightmost"].flatMap(
                (m) => SHAPE_WORDS.map((s) => ["the", m, s]))];
  }
}

export function destPhrasings(kind: DestKind): string[][] {
  switch (kind) {
    case "colour": return TILE_COLOURS.map((c) => ["the", c, "tile"]);
    case "pedestal": return [["the", "pedestal"]];
    case "position":
      return ["left", "right", "leftmost", "rightmost"].map(
        (w) => ["the", w, "tile"]);
    case "ped_relative":
      return [["the", "tile", "nearest", "the", "pedestal"],
              ["the", "tile", "farthest", "from", "the", "pedestal"]];
  }
}

function extreme<T>(items: T[], key: (t: T) => number,
                    side: "left" | "right"): T | null {
  if (items.length === 0) return null;
  const ks = [...items].sort((a, b) => side === "right"
    ? key(b) - key(a) : key(a) - key(b));
  if (ks.length > 1 && key(ks[0]) === key(ks[1])) return null;
  return ks[0];
}

/** tasks.resolve_obj: the object colour the phrase picks out, or null. */
export function resolveObj(f: Facts, kind: ObjKind, ph: string[]):
    string | null {
  let m: ObjFact[];
  if (kind === "colour") m = f.objects.filter((o) => o.colour === ph[1]);
  else if (kind === "colour_shape") {
    m = f.objects.filter((o) => o.colour === ph[1]
      && o.shape === CANON_SHAPE[ph[2]]);
  } else if (kind === "shape") {
    m = f.objects.filter((o) => o.shape === CANON_SHAPE[ph[1]]);
  } else {
    const side = ph[1] === "left" || ph[1] === "leftmost" ? "left" : "right";
    const pool = ph[2] === "one" ? f.objects
      : f.objects.filter((o) => o.shape === CANON_SHAPE[ph[2]]);
    const e = extreme(pool, (o) => ux(o.x), side);
    m = e ? [e] : [];
  }
  return m.length === 1 ? m[0].colour : null;
}

/** tasks.resolve_dest: a tile colour or "pedestal", or null. */
export function resolveDest(f: Facts, kind: DestKind, ph: string[]):
    string | null {
  if (kind === "colour") {
    const m = f.tiles.filter((t) => t.colour === ph[1]);
    return m.length === 1 ? m[0].colour : null;
  }
  if (kind === "pedestal") return PEDESTAL;
  let e: TileFact | null;
  if (kind === "position") {
    const side = ph[1] === "left" || ph[1] === "leftmost" ? "left" : "right";
    e = extreme(f.tiles, (t) => ux(t.x), side);
  } else {
    const p = ux(f.pedX);
    e = extreme(f.tiles, (t) => Math.abs(ux(t.x) - p),
                ph[2] === "nearest" ? "left" : "right");
  }
  return e ? e.colour : null;
}

// ---- parsing words (tasks.parse_clause / parse_clauses) ---------------------

export interface Clause {
  verb: string; objKind: ObjKind; obj: string[]; prep: string;
  destKind: DestKind; dest: string[];
}

const eq = (a: string[], b: string[]) =>
  a.length === b.length && a.every((w, i) => w === b[i]);

export function parseClause(words: string[]): Clause | null {
  if (words.length < 4 || !(VERBS as readonly string[]).includes(words[0])) {
    return null;
  }
  for (let i = 2; i < words.length - 1; i++) {
    if (!(PREPS as readonly string[]).includes(words[i])) continue;
    const op = words.slice(1, i), dp = words.slice(i + 1);
    const ok = OBJ_REF_KINDS.find((k) => objPhrasings(k).some((p) => eq(p, op)));
    const dk = DEST_REF_KINDS.find(
      (k) => destPhrasings(k).some((p) => eq(p, dp)));
    if (ok !== undefined && dk !== undefined) {
      return { verb: words[0], objKind: ok, obj: op, prep: words[i],
               destKind: dk, dest: dp };
    }
  }
  return null;
}

function splitThen(words: string[]): string[][] {
  const parts: string[][] = [[]];
  for (const w of words) {
    if (w === THEN) parts.push([]);
    else parts[parts.length - 1].push(w);
  }
  return parts;
}

export function parseClauses(words: string[]): Clause[] | null {
  const out = splitThen(words).map(parseClause);
  if (out.length < 1 || out.length > MAX_CLAUSES
      || out.some((c) => c === null)) return null;
  return out as Clause[];
}

export function isHeldoutCombo(c: Clause): boolean {
  return HELDOUT_COMBOS.some(([o, d]) => o === c.objKind && d === c.destKind);
}

/** What the words mean in this frame (tasks.grounding_from_clauses'
 * answer): the pairs, or null if any clause does not resolve or the
 * words are not in the grammar. */
export function truthPairs(f: Facts, words: string[]): Pair[] | null {
  const cls = parseClauses(words);
  if (cls === null) return null;
  const out: Pair[] = [];
  for (const c of cls) {
    const oc = resolveObj(f, c.objKind, c.obj);
    const dw = resolveDest(f, c.destKind, c.dest);
    if (oc === null || dw === null) return null;
    out.push([oc, dw]);
  }
  return out;
}

/** The scene's (object slot, goal slot) of a pair; null if absent. */
export function slotsOf(s: Scene4Spec, p: Pair):
    { objSlot: number; goalSlot: "tile_a" | "tile_b" | "ped" } | null {
  const oi = OBJ_COLOURS.indexOf(p[0]);
  const objSlot = s.objects.findIndex((o) => o.colorIdx === oi);
  let goalSlot: "tile_a" | "tile_b" | "ped" | null = null;
  if (p[1] === PEDESTAL) goalSlot = "ped";
  else {
    const ti = TILE_COLOURS.indexOf(p[1]);
    if (ti === s.tileColors[0]) goalSlot = "tile_a";
    else if (ti === s.tileColors[1]) goalSlot = "tile_b";
  }
  return objSlot < 0 || goalSlot === null ? null : { objSlot, goalSlot };
}

// ---- example chips --------------------------------------------------------

export interface Chip { text: string; kind: "instruction" | "two" | "question" }

/** A clause phrase of the given kinds that picks out exactly `want` in
 * this frame (the first in phrasing order), or null. */
function objPhrase(f: Facts, kind: ObjKind, want: string): string[] | null {
  return objPhrasings(kind).find((p) => resolveObj(f, kind, p) === want)
    ?? null;
}

function destPhrase(f: Facts, kind: DestKind, want: string): string[] | null {
  return destPhrasings(kind).find((p) => resolveDest(f, kind, p) === want)
    ?? null;
}

function clauseText(verb: string, op: string[], prep: string,
                    dp: string[]): string {
  return [verb, ...op, prep, ...dp].join(" ");
}

/**
 * Example prompts for a scene, from tasks.py's templates and trained
 * reference combinations only: four single instructions (a tile by
 * colour, the pedestal by colour + shape, a position reference, a
 * tile by its relation to the pedestal), two two-step instructions
 * (distinct objects and destinations, as the generator draws them) and
 * three questions (where, holding, which is left). Positions are the
 * objects' x (null: their start x0), so the chips follow a scene whose
 * objects have moved. A template whose reference does not pick out one
 * thing here is skipped.
 */
export function exampleChips(s: Scene4Spec, xs: number[] | null): Chip[] {
  const f = factsOf(s, xs);
  const [o0, o1] = f.objects;
  const byX = [...f.tiles].sort((a, b) => a.x - b.x);
  const [tL, tR] = byX;
  const out: Chip[] = [];
  const add = (kind: Chip["kind"], parts: (string[] | null)[],
               verb: string, prep: string) => {
    if (parts.some((p) => p === null)) return false;
    out.push({ kind, text: clauseText(verb, parts[0] as string[], prep,
                                      parts[1] as string[]) });
    return true;
  };
  // 1. by colour -> a tile by colour (a push)
  add("instruction", [objPhrase(f, "colour", o0.colour),
                      destPhrase(f, "colour", tR.colour)], "put", "on");
  // 2. by colour + shape -> the pedestal (a place)
  add("instruction", [["the", o1.colour, o1.shape],
                      ["the", "pedestal"]], "place", "on");
  // 3. by position -> a tile by position
  const left = [...f.objects].sort((a, b) => a.x - b.x)[0];
  add("instruction", [objPhrase(f, "position", left.colour),
                      destPhrase(f, "position", tL.colour)], "move", "to");
  // 4. by shape when unique, else colour -> the tile nearest the pedestal
  const near = destPhrase(f, "ped_relative",
    [...f.tiles].sort((a, b) => Math.abs(ux(a.x) - ux(f.pedX))
                      - Math.abs(ux(b.x) - ux(f.pedX)))[0].colour);
  if (!add("instruction", [objPhrase(f, "shape", o1.colour), near],
           "push", "onto")) {
    add("instruction", [objPhrase(f, "colour", o1.colour), near],
        "push", "onto");
  }
  // two-step: distinct objects and destinations
  const c1 = objPhrase(f, "colour", o0.colour);
  const c2 = objPhrase(f, "colour_shape", o1.colour);
  const d1 = destPhrase(f, "colour", tL.colour);
  if (c1 && c2 && d1) {
    out.push({ kind: "two", text: `${clauseText("put", c1, "on", d1)} then `
      + clauseText("place", c2, "on", ["the", "pedestal"]) });
  }
  const p1 = objPhrase(f, "position", left.colour);
  const other = f.objects.find((o) => o !== left) as ObjFact;
  const c3 = objPhrase(f, "colour", other.colour);
  const d2 = destPhrase(f, "colour", tR.colour);
  if (p1 && c3 && d2) {
    out.push({ kind: "two", text: `${clauseText("move", p1, "to",
      ["the", "pedestal"])} then ${clauseText("put", c3, "on", d2)}` });
  }
  // questions
  out.push({ kind: "question", text: `where is the ${o0.colour} ${o0.shape}` });
  out.push({ kind: "question", text: "what is the robot holding" });
  const a = o1.colour, b = tL.colour;
  out.push({ kind: "question", text: `which is left ${a} or ${b}` });
  return out;
}
