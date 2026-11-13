/** Task wiring (scene generators and bands). Copy lives in content.ts. */

import { BANDS, generateScene } from "../lib/scenes";
import { AnyScene, BANDS2, generateScene2 } from "../lib/scenes2";
import { BANDS3, generateScene3 } from "../lib/scenes3";
import {
  Goal4, GOALS4, RecoveryInfeasible, bindInstruction, generateScene4,
  recoveryScene4,
} from "../lib/scenes4";

/** The F4 instruction (+ near-miss start) a scene is built for. */
export interface Instruction {
  /** object slot as a string: "0" red, "1" green */
  obj: string;
  goal: Goal4;
  nearMiss: boolean;
}

export const DEFAULT_INSTRUCTION: Instruction = {
  obj: "0", goal: "tile_a", nearMiss: false,
};

export function isGoal4(s: string | null): s is Goal4 {
  return s !== null && (GOALS4 as readonly string[]).includes(s);
}

export function bandsFor(task: string): string[] {
  switch (task) {
    case "push": return Object.keys(BANDS);
    case "push_push": return Object.keys(BANDS2);
    case "pick_place": return Object.keys(BANDS3);
    default: return [];
  }
}

export function defaultBand(task: string): string {
  return bandsFor(task).length ? "B" : "";
}

export function seedPathFor(seed: string, band: string, task: string) {
  return task === "commanded" ? `web/${seed}/F4/0` : `web/${seed}/${band}/0`;
}

export interface MadeScene {
  scene: AnyScene;
  /** F4 near-miss requested but this seed/instruction has none */
  nearMissUnavailable: boolean;
}

export async function makeScene(
  task: string, seedPath: string, band: string, instr: Instruction,
): Promise<MadeScene> {
  switch (task) {
    case "commanded": {
      const o = Number(instr.obj);
      let base = null;
      let unavailable = false;
      if (instr.nearMiss) {
        try {
          base = await recoveryScene4(seedPath, o, instr.goal);
        } catch (e) {
          if (!(e instanceof RecoveryInfeasible)) throw e;
          unavailable = true;
        }
      }
      if (base === null) base = await generateScene4(seedPath);
      return { scene: bindInstruction(base, o, instr.goal, true),
               nearMissUnavailable: unavailable };
    }
    case "push_push":
      return { scene: await generateScene2(seedPath, band),
               nearMissUnavailable: false };
    case "pick_place":
      return { scene: await generateScene3(seedPath, band),
               nearMissUnavailable: false };
    case "push":
      return { scene: await generateScene(seedPath, band),
               nearMissUnavailable: false };
    default: throw new Error(`unknown task ${task}`);
  }
}
