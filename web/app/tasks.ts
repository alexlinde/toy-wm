/** Task wiring (scene, the conversation, URL state). Copy lives in
 * content.ts.
 *
 * URL: ?seed=<seed>[&say=<text>]...
 * e.g. ?seed=35&say=put%20the%20pink%20ball%20on%20the%20cyan%20tile
 *        &say=where%20is%20the%20pink%20ball
 * Each `say` is one message the user sent, in order: an instruction for
 * the language layer to ground and carry out, or a question about the
 * scene. Opening a link builds the seed's scene and replays the
 * messages in order on it. No `say` shows the scene and waits for text.
 * No seed opens the example. Objects the user drags are not in the link. */

import { Engine } from "../lib/engine";
import { Pair, preprocessText } from "../lib/lang";
import { trackerForPairs } from "../lib/loop";
import { frameFacts } from "../lib/facts";
import {
  Chip, ChipWorld, exampleChips, factsOf, truthPairs,
} from "../lib/phrases";
import { Scene4Spec, generateScene4 } from "../lib/scenes4";
import { EXAMPLE } from "./content";

export interface Cfg {
  seed: string;
  /** the messages sent, in order (empty: nothing asked yet) */
  says: string[];
}

export const DEFAULT_CFG: Cfg = { seed: EXAMPLE.seed, says: [EXAMPLE.say] };

/** ?seed=..&say=..&say=..; empty messages are dropped; anything else in
 * the query (e.g. the retired obj / dest / nm) is ignored. No seed opens
 * the example scene. */
export function cfgFromQuery(q: URLSearchParams): Cfg {
  const seed = (q.get("seed") ?? "").trim();
  if (!seed) return DEFAULT_CFG;
  const says = q.getAll("say").map((s) => s.trim()).filter((s) => s !== "");
  return { seed, says };
}

export function queryFromCfg(c: Cfg): string {
  const q = new URLSearchParams();
  q.set("seed", c.seed);
  for (const s of c.says) q.append("say", s);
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

/** The scene of a seed. Messages never change it; they act on the world
 * as it is. */
export async function makeScene(seed: string): Promise<Scene4Spec> {
  return generateScene4(seedPathFor(seed));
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

/** What the chips read of the world as it is now: x and what each
 * object rests on (the held one: air). */
export function chipWorld(scene: Scene4Spec, eng: Engine): ChipWorld {
  const f = frameFacts(scene, eng.bodies.map((b) => [b.x, b.z]),
                       [eng.effX, eng.effZ], false, eng.latchedIdx ?? -1);
  return { xs: objectXs(eng), restingOn: f.objects.map((o) => o.restingOn) };
}

/** The example chips for the world as it is now: built from the current
 * positions, without instructions whose every pair already meets the
 * lab's rule this step (nothing to do). */
export function chipsNow(scene: Scene4Spec, eng: Engine): Chip[] {
  return exampleChips(scene, chipWorld(scene, eng)).filter((c) => {
    if (c.kind === "question") return true;
    const meant = meantNow(scene, eng, wordsOf(c.text));
    const tr = meant ? trackerForPairs(scene, meant) : null;
    return tr === null || !tr.ok(eng);
  });
}
