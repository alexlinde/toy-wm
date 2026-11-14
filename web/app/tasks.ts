/** Task wiring (scenes, instructions, URL state). Copy lives in content.ts. */

import {
  GOALS4, Goal4, Pair, RecoveryInfeasible, Task4, bindInstruction,
  bindInstructions2, generateScene4, recoveryScene4,
} from "../lib/scenes4";
import { EXAMPLE, TASK_ORDER } from "./content";

export type TaskId = "commanded" | "commanded2";

export interface Cfg {
  task: TaskId;
  seed: string;
  /** the single instruction ("commanded") */
  single: Pair;
  /** near-miss start (single instruction only) */
  nearMiss: boolean;
  /** the two instructions, in order ("commanded2") */
  double: [Pair, Pair];
}

export const DEFAULT_SINGLE: Pair = [0, "tile_a"];

export const DEFAULT_CFG: Cfg = {
  task: EXAMPLE.task as TaskId, seed: EXAMPLE.seed, single: DEFAULT_SINGLE,
  nearMiss: false, double: EXAMPLE.pairs,
};

export function isGoal4(s: string | null): s is Goal4 {
  return s !== null && (GOALS4 as readonly string[]).includes(s);
}

/** Two pairs a two-instruction task accepts (bind_instructions2 rule:
 * different objects, different destinations). */
export function validDouble(p: Pair[]): boolean {
  return p.length === 2 && p[0][0] !== p[1][0] && p[0][1] !== p[1][1];
}

/** Edit one row of the two-instruction pair, keeping it legal: an object
 * or destination the other row already uses is swapped over to it. */
export function editDouble(d: [Pair, Pair], k: number,
                           patch: { obj?: number; goal?: Goal4 }):
    [Pair, Pair] {
  const next: [Pair, Pair] = [[d[0][0], d[0][1]], [d[1][0], d[1][1]]];
  const other = 1 - k;
  if (patch.obj !== undefined) {
    next[k][0] = patch.obj;
    next[other][0] = 1 - patch.obj;
  }
  if (patch.goal !== undefined) {
    if (next[other][1] === patch.goal) next[other][1] = next[k][1];
    next[k][1] = patch.goal;
  }
  return next;
}

export function activePairs(c: Cfg): Pair[] {
  return c.task === "commanded2" ? c.double : [c.single];
}

/** ?task=commanded&seed=..&obj=..&goal=..[&nm=1] or
 * ?task=commanded2&seed=..&obj=..&goal=..&obj2=..&goal2=..; an unknown
 * task id (e.g. a retired one) opens the default example scene. */
export function cfgFromQuery(q: URLSearchParams): Cfg {
  const task = q.get("task") ?? "";
  if (!TASK_ORDER.includes(task)) return DEFAULT_CFG;
  const seed = q.get("seed") || EXAMPLE.seed;
  const obj = (k: string) => q.get(k) === "0" ? 0 : q.get(k) === "1" ? 1
    : null;
  const goal = (k: string) => { const g = q.get(k); return isGoal4(g) ? g : null; };
  const o1 = obj("obj"), g1 = goal("goal");
  const single: Pair = o1 !== null && g1 !== null ? [o1, g1] : DEFAULT_SINGLE;
  let double = EXAMPLE.pairs;
  if (task === "commanded2") {
    const o2 = obj("obj2"), g2 = goal("goal2");
    if (o1 !== null && g1 !== null && o2 !== null && g2 !== null
        && validDouble([[o1, g1], [o2, g2]])) {
      double = [[o1, g1], [o2, g2]];
    }
  }
  return { task: task as TaskId, seed, single, double,
           nearMiss: task === "commanded" && q.get("nm") === "1" };
}

export function queryFromCfg(c: Cfg): string {
  const q = new URLSearchParams();
  q.set("task", c.task);
  q.set("seed", c.seed);
  const p = activePairs(c);
  q.set("obj", String(p[0][0]));
  q.set("goal", p[0][1]);
  if (c.task === "commanded2") {
    q.set("obj2", String(p[1][0]));
    q.set("goal2", p[1][1]);
  } else if (c.nearMiss) {
    q.set("nm", "1");
  }
  return q.toString();
}

export function sameCfg(a: Cfg, b: Cfg): boolean {
  return queryFromCfg(a) === queryFromCfg(b);
}

/** One base scene per seed, shared by both tasks. */
export function seedPathFor(seed: string): string {
  return `web/${seed}/F4/0`;
}

export interface MadeScene {
  scene: Task4;
  /** near-miss requested but this seed/instruction has none */
  nearMissUnavailable: boolean;
}

export async function makeScene(c: Cfg): Promise<MadeScene> {
  const sp = seedPathFor(c.seed);
  if (c.task === "commanded2") {
    return { scene: bindInstructions2(await generateScene4(sp), c.double),
             nearMissUnavailable: false };
  }
  const [o, g] = c.single;
  let base = null;
  let unavailable = false;
  if (c.nearMiss) {
    try {
      base = await recoveryScene4(sp, o, g);
    } catch (e) {
      if (!(e instanceof RecoveryInfeasible)) throw e;
      unavailable = true;
    }
  }
  if (base === null) base = await generateScene4(sp);
  return { scene: bindInstruction(base, o, g),
           nearMissUnavailable: unavailable };
}
