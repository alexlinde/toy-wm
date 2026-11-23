import { readFileSync } from "node:fs";
import { Manifest, instrMismatch } from "../lib/policy";
import {
  Goal4, Task4, bindInstruction, generateScene4, recoveryScene4,
} from "../lib/scenes4";

/** How fixtures and the episodes harness name a bound task: the base
 * scene's seed path, one slot instruction (object slot 0|1, goal slot
 * tile_a|tile_b|ped) and whether the start is the near-miss one. */
export interface SceneRef {
  seed_path: string;
  obj_slot: number;
  goal_slot: Goal4;
  near_miss: boolean;
}

/** A fixture's scene reference -> the TS-twin task. */
export async function sceneOf(ref: SceneRef): Promise<Task4> {
  const base = ref.near_miss
    ? await recoveryScene4(ref.seed_path, ref.obj_slot, ref.goal_slot)
    : await generateScene4(ref.seed_path);
  return bindInstruction(base, ref.obj_slot, ref.goal_slot);
}

// ---- gates on the models in web/public/model (gitignored) -------------------
// The shipped models predate the stack destination: a policy with a
// 6-row destination table (no instr.n_dest_ids) and a language model with
// the 143-token vocabulary. The page refuses the policy (lib/policy.ts
// instrMismatch); tests that need the new export are skipped with the
// reason in their title until it lands, and run unchanged after.

/** Why the policy in public/model cannot be driven by this viewer (null:
 * it can). */
export const POLICY_GATE: string | null = instrMismatch(JSON.parse(
  readFileSync("public/model/manifest.json", "utf8")) as Manifest);

/** The vocabulary size the stack grammar needs (13 specials + 133
 * declared words; fixtures/lang_grammar.json). */
export const STACK_VOCAB = 146;
const langVocab = Object.keys(JSON.parse(readFileSync(
  "public/model/lang/manifest.json", "utf8")).vocab).length;
/** Why the language model in public/model/lang predates the stack
 * grammar (null: it does not). */
export const LANG_GATE: string | null = langVocab === STACK_VOCAB ? null
  : `a ${langVocab}-token vocabulary (the stack grammar needs `
    + `${STACK_VOCAB})`;

/** A test title that says why it is skipped. */
export function gated(title: string, gate: string | null): string {
  return gate === null ? title
    : `${title} [skipped until the stack export: the shipped model has ${gate}]`;
}
