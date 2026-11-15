/** Task wiring (scene, typed text, URL state). Copy lives in content.ts.
 *
 * URL: ?seed=<seed>&say=<url-encoded text>[&nm=1]
 * e.g. ?seed=35&say=put%20the%20pink%20ball%20on%20the%20cyan%20tile.
 * The text is what the user typed: an instruction for the language layer
 * to ground and carry out, or a question about the scene. No `say` shows
 * the scene and waits for text. No seed opens the example. */

import { Pair, preprocessText } from "../lib/lang";
import { Facts, factsOf, slotsOf, truthPairs } from "../lib/phrases";
import {
  RecoveryInfeasible, Scene4Spec, generateScene4, recoveryScene4,
} from "../lib/scenes4";
import { EXAMPLE } from "./content";

export interface Cfg {
  seed: string;
  /** the typed text (null: nothing asked yet) */
  say: string | null;
  /** near-miss start */
  nearMiss: boolean;
}

export const DEFAULT_CFG: Cfg = {
  seed: EXAMPLE.seed, say: EXAMPLE.say, nearMiss: false,
};

/** ?seed=..&say=..[&nm=1]; anything else in the query (e.g. the retired
 * obj / dest) is ignored. No seed opens the example scene. */
export function cfgFromQuery(q: URLSearchParams): Cfg {
  const seed = (q.get("seed") ?? "").trim();
  if (!seed) return DEFAULT_CFG;
  const say = (q.get("say") ?? "").trim();
  return { seed, say: say === "" ? null : say, nearMiss: q.get("nm") === "1" };
}

export function queryFromCfg(c: Cfg): string {
  const q = new URLSearchParams();
  q.set("seed", c.seed);
  if (c.say !== null) q.set("say", c.say);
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

/** Typed text -> the words System 2 reads: vocab.preprocess_text, then a
 * trailing '.' dropped (the generators' prompts never end in one; the
 * page shows the words it ran). */
export function wordsOf(text: string): string[] {
  const w = preprocessText(text).split(" ").filter((x) => x !== "");
  while (w.length && w[w.length - 1] === ".") w.pop();
  return w;
}

export interface MadeScene {
  scene: Scene4Spec;
  /** facts of the start frame (positions as the grammar reads them) */
  facts: Facts;
  /** what the typed words mean in this start frame (tasks.py grammar);
   * null: not an instruction in the grammar, or it does not resolve */
  truth: Pair[] | null;
  /** near-miss requested but not possible here (no instruction the
   * grammar resolves, or no legal start for it) */
  nearMissUnavailable: boolean;
}

/**
 * The scene for a Cfg. A near-miss start needs an instruction: the typed
 * words' first pair, resolved on the base scene, gets the lab's recovery
 * start (recovery_scene4). The truth pairs are then read again on the
 * scene actually shown (position words can change meaning when an
 * object moves), which is the frame System 2 grounds on.
 */
export async function makeScene(c: Cfg): Promise<MadeScene> {
  const sp = seedPathFor(c.seed);
  const plain = await generateScene4(sp);
  const words = c.say === null ? [] : wordsOf(c.say);
  let scene = plain;
  let unavailable = false;
  if (c.nearMiss) {
    const first = truthPairs(factsOf(plain, null), words)?.[0] ?? null;
    const sl = first ? slotsOf(plain, first) : null;
    if (sl === null) unavailable = true;
    else {
      try {
        scene = await recoveryScene4(sp, sl.objSlot, sl.goalSlot);
      } catch (e) {
        if (!(e instanceof RecoveryInfeasible)) throw e;
        unavailable = true;
      }
    }
  }
  const facts = factsOf(scene, null);
  return { scene, facts, truth: truthPairs(facts, words),
           nearMissUnavailable: unavailable };
}
