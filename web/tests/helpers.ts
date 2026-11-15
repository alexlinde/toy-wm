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
