/** Task wiring (scene generators and bands). Copy lives in content.ts. */

import { BANDS, generateScene } from "../lib/scenes";
import { AnyScene, BANDS2, generateScene2 } from "../lib/scenes2";
import { BANDS3, generateScene3 } from "../lib/scenes3";
import { BAND6, generateScene6 } from "../lib/scenes6";

export function bandsFor(task: string): string[] {
  switch (task) {
    case "push": return Object.keys(BANDS);
    case "push_push": return Object.keys(BANDS2);
    case "pick_place": return Object.keys(BANDS3);
    case "tf2_stack": return [BAND6];
    default: return [];
  }
}

export function defaultBand(task: string): string {
  return task === "tf2_stack" ? BAND6 : "B";
}

/** TF2: a full seed path (e.g. a lab suite scene) is used verbatim. */
export function seedPathFor(seed: string, band: string, task: string) {
  return task === "tf2_stack" && seed.includes("/")
    ? seed : `web/${seed}/${band}/0`;
}

export function makeScene(task: string, seedPath: string, band: string):
    Promise<AnyScene> {
  switch (task) {
    case "tf2_stack": return generateScene6("tf2", seedPath);
    case "push_push": return generateScene2(seedPath, band);
    case "pick_place": return generateScene3(seedPath, band);
    case "push": return generateScene(seedPath, band);
    default: throw new Error(`unknown task ${task}`);
  }
}
