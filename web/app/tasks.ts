/** Task wiring (scene, instruction, URL state). Copy lives in content.ts.
 *
 * URL: ?seed=<seed>&obj=<object colour>&dest=<tile colour|pedestal>[&nm=1]
 * e.g. ?seed=35&obj=red&dest=cyan. Colours name scene CONTENT, so a link
 * may name something the seed's scene does not contain (or a word that is
 * no colour at all): the scene then uses a fallback (object slot 0, the
 * scene's first tile) and reports what was missing, for the page to say
 * so. A missing parameter is no request: the same fallback, nothing to
 * report. */

import {
  DEST_PED, Goal4, OBJ_COLOR_NAMES, RecoveryInfeasible, Scene4Spec, Task4,
  TILE_COLOR_NAMES, bindInstruction, destId, generateScene4, goalOfDest,
  recoveryScene4, slotOfColor,
} from "../lib/scenes4";
import { EXAMPLE } from "./content";

export const PEDESTAL = "pedestal";
/** URL / UI name of each destination id (tile colours, then pedestal). */
export const DEST_URL_NAMES = [...TILE_COLOR_NAMES, PEDESTAL] as const;

export interface Cfg {
  seed: string;
  /** requested object colour name (null: none requested) */
  obj: string | null;
  /** requested destination name: a tile colour or "pedestal" (null: none) */
  dest: string | null;
  /** near-miss start */
  nearMiss: boolean;
}

export const DEFAULT_CFG: Cfg = {
  seed: EXAMPLE.seed, obj: EXAMPLE.obj, dest: EXAMPLE.dest, nearMiss: false,
};

export function objIdOf(name: string | null): number | null {
  const i = (OBJ_COLOR_NAMES as readonly string[]).indexOf(name ?? "");
  return i < 0 ? null : i;
}

export function destIdOf(name: string | null): number | null {
  const i = (DEST_URL_NAMES as readonly string[]).indexOf(name ?? "");
  return i < 0 ? null : i;
}

/** ?seed=..&obj=..&dest=..[&nm=1]; anything else in the query (e.g. a
 * retired task id) is ignored. No seed opens the example scene. */
export function cfgFromQuery(q: URLSearchParams): Cfg {
  const seed = (q.get("seed") ?? "").trim();
  if (!seed) return DEFAULT_CFG;
  const name = (k: string) => {
    const v = (q.get(k) ?? "").trim().toLowerCase();
    return v === "" ? null : v;
  };
  return { seed, obj: name("obj"), dest: name("dest"),
           nearMiss: q.get("nm") === "1" };
}

export function queryFromCfg(c: Cfg): string {
  const q = new URLSearchParams();
  q.set("seed", c.seed);
  if (c.obj !== null) q.set("obj", c.obj);
  if (c.dest !== null) q.set("dest", c.dest);
  if (c.nearMiss) q.set("nm", "1");
  return q.toString();
}

export function sameCfg(a: Cfg, b: Cfg): boolean {
  return queryFromCfg(a) === queryFromCfg(b);
}

/** One base scene per seed. */
export function seedPathFor(seed: string): string {
  return `web/${seed}/F4/0`;
}

export interface Resolved {
  objSlot: number;
  goalSlot: Goal4;
  /** requested names this scene does not contain (null: honoured) */
  missingObj: string | null;
  missingDest: string | null;
}

/** The slot instruction a Cfg asks for in this scene, with fallbacks
 * (object slot 0; tile_a) for names the scene does not contain. */
export function resolve(s: Scene4Spec, c: Cfg): Resolved {
  const oid = objIdOf(c.obj);
  const slot = oid === null ? null : slotOfColor(s, oid);
  const did = destIdOf(c.dest);
  const goal = did === null ? null : goalOfDest(s, did);
  return { objSlot: slot ?? 0, goalSlot: goal ?? "tile_a",
           missingObj: slot === null ? c.obj : null,
           missingDest: goal === null ? c.dest : null };
}

/** UI name of a bound task's object colour and destination. */
export function namesOf(t: Task4): { obj: string; dest: string } {
  return { obj: OBJ_COLOR_NAMES[t.objects[t.objSlot].colorIdx],
           dest: DEST_URL_NAMES[destId(t, t.goalSlot)] };
}

export interface MadeScene {
  scene: Task4;
  missingObj: string | null;
  missingDest: string | null;
  /** near-miss requested but this seed/instruction has none */
  nearMissUnavailable: boolean;
}

export async function makeScene(c: Cfg): Promise<MadeScene> {
  const sp = seedPathFor(c.seed);
  const plain = await generateScene4(sp);
  const r = resolve(plain, c);
  let base: Scene4Spec = plain;
  let unavailable = false;
  if (c.nearMiss) {
    try {
      base = await recoveryScene4(sp, r.objSlot, r.goalSlot);
    } catch (e) {
      if (!(e instanceof RecoveryInfeasible)) throw e;
      unavailable = true;
    }
  }
  return { scene: bindInstruction(base, r.objSlot, r.goalSlot),
           missingObj: r.missingObj, missingDest: r.missingDest,
           nearMissUnavailable: unavailable };
}

/** The destination choices a scene offers, left to right along the
 * ground: its two tiles and the pedestal (destination ids). */
export function destChoices(s: Scene4Spec): number[] {
  const at: [number, number][] = [[s.tileXa, s.tileColors[0]],
                                  [s.tileXb, s.tileColors[1]],
                                  [s.pedX, DEST_PED]];
  return at.sort((a, b) => a[0] - b[0]).map(([, d]) => d);
}
