import {
  Pair, Task4, bindInstruction, bindInstructions2, generateScene4,
  recoveryScene4,
} from "../lib/scenes4";

/** A fixture's scene reference -> the TS-twin task. */
export async function sceneOf(ref: { seed_path: string; pairs: Pair[];
                                     near_miss: boolean }): Promise<Task4> {
  const [o, g] = ref.pairs[0];
  const base = ref.near_miss ? await recoveryScene4(ref.seed_path, o, g)
    : await generateScene4(ref.seed_path);
  return ref.pairs.length === 1 ? bindInstruction(base, o, g)
    : bindInstructions2(base, ref.pairs);
}
