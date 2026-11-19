/** Task wiring (scene, the conversation, URL state). Copy lives in
 * content.ts.
 *
 * URL: ?seed=<seed>[&say=<text>]...[&nm=1]
 * e.g. ?seed=35&say=put%20the%20pink%20ball%20on%20the%20cyan%20tile
 *        &say=where%20is%20the%20pink%20ball
 * Each `say` is one message the user sent, in order: an instruction for
 * the language layer to ground and carry out, or a question about the
 * scene. Opening a link builds the seed's scene and replays the
 * messages in order on it. No `say` shows the scene and waits for text.
 * No seed opens the example. */

import { Engine } from "../lib/engine";
import { Pair, preprocessText } from "../lib/lang";
import { trackerForPairs } from "../lib/loop";
import {
  Chip, exampleChips, factsOf, slotsOf, truthPairs,
} from "../lib/phrases";
import {
  RecoveryInfeasible, Scene4Spec, generateScene4, recoveryScene4,
} from "../lib/scenes4";
import { EXAMPLE } from "./content";

export interface Cfg {
  seed: string;
  /** the messages sent, in order (empty: nothing asked yet) */
  says: string[];
  /** near-miss start (for the first message's instruction) */
  nearMiss: boolean;
}

export const DEFAULT_CFG: Cfg = {
  seed: EXAMPLE.seed, says: [EXAMPLE.say], nearMiss: false,
};

/** ?seed=..&say=..&say=..[&nm=1]; empty messages are dropped; anything
 * else in the query (e.g. the retired obj / dest) is ignored. No seed
 * opens the example scene. */
export function cfgFromQuery(q: URLSearchParams): Cfg {
  const seed = (q.get("seed") ?? "").trim();
  if (!seed) return DEFAULT_CFG;
  const says = q.getAll("say").map((s) => s.trim()).filter((s) => s !== "");
  return { seed, says, nearMiss: q.get("nm") === "1" };
}

export function queryFromCfg(c: Cfg): string {
  const q = new URLSearchParams();
  q.set("seed", c.seed);
  for (const s of c.says) q.append("say", s);
  if (c.nearMiss) q.set("nm", "1");
  return q.toString();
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
  /** near-miss requested but not possible here (no first message the
   * grammar resolves to an instruction, or no legal start for it) */
  nearMissUnavailable: boolean;
}

/**
 * The scene for a Cfg. A near-miss start needs an instruction: the first
 * message's first pair, resolved on the base scene, gets the lab's
 * recovery start (recovery_scene4). Later messages never change the
 * scene; they act on the world as it is.
 */
export async function makeScene(c: Cfg): Promise<MadeScene> {
  const sp = seedPathFor(c.seed);
  const plain = await generateScene4(sp);
  if (!c.nearMiss) return { scene: plain, nearMissUnavailable: false };
  const words = c.says.length ? wordsOf(c.says[0]) : [];
  const first = truthPairs(factsOf(plain, null), words)?.[0] ?? null;
  const sl = first ? slotsOf(plain, first) : null;
  if (sl === null) return { scene: plain, nearMissUnavailable: true };
  try {
    return { scene: await recoveryScene4(sp, sl.objSlot, sl.goalSlot),
             nearMissUnavailable: false };
  } catch (e) {
    if (!(e instanceof RecoveryInfeasible)) throw e;
    return { scene: plain, nearMissUnavailable: true };
  }
}

/** The objects' x in the world as it is now. */
export function objectXs(eng: Engine): number[] {
  return eng.bodies.map((b) => b.x);
}

/** What the words mean in the world as it is now (the frame an
 * instruction starts on); null outside the grammar or unresolvable. */
export function meantNow(scene: Scene4Spec, eng: Engine, words: string[]):
    Pair[] | null {
  return truthPairs(factsOf(scene, objectXs(eng)), words);
}

/** The example chips for the world as it is now: built from the current
 * positions, without instructions whose every pair already meets the
 * lab's rule this step (nothing to do). */
export function chipsNow(scene: Scene4Spec, eng: Engine): Chip[] {
  return exampleChips(scene, objectXs(eng)).filter((c) => {
    if (c.kind === "question") return true;
    const meant = meantNow(scene, eng, wordsOf(c.text));
    const tr = meant ? trackerForPairs(scene, meant) : null;
    return tr === null || !tr.ok(eng);
  });
}
