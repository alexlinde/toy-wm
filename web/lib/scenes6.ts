/**
 * R6 teacher-free families: TS half of the contract with
 * toy_wm/world/scenes6.py (TF1 "compose", TF2 "stack"). Contract draw
 * orders (pinned by tests/test_scenes6.py golden vectors in the lab):
 *   TF1: attempt loop of { shape_order, ped_obj, ped_x, marker_x, then
 *        x_a, x_b each with <=50 placement retries } then eff_x, eff_z.
 *   TF2: attempt loop of { x_a, x_b } then eff_x, eff_z.
 * Golden fixtures: fixtures/scenes6.json (+ frames6.json for the raster).
 *
 * TF2 renders NO goal cue (marker=false); `goals` is the lab's
 * rollout-diagnostic pseudo-goal only (block 0 over block 1's initial x),
 * used here for the episode horizon and never rendered.
 */

import { SceneRandom, gridUniform, rngFor } from "./rng";
import { C, ObjectSpec, Shape, objectHalfWidth } from "./scenes";

export const BAND6 = "T";
const MIN_GAP = 3.0;
const PED_X_LO = 14.0;
const PED_X_HI = 50.0;
const MARKER_X_LO = 12.0;
const MARKER_X_HI = 52.0;
const MARKER_PED_CLEAR = 16.0;
const MARKER_OBJ_CLEAR = 8.0;
const OBJ_X_LO = 9.0;
const OBJ_X_HI = 55.0;
const OBJ_OBJ_GAP = 12.0;
const STACK_GAP = 14.0;

export interface Scene6TF1Spec {
  tfKind: "tf1";
  sceneId: string;
  seedPath: string;
  objects: ObjectSpec[];
  pedObj: number;
  pedX: number;
  markerX: number;
  goals: [number, number][];
  band: string;
  effX0: number;
  effZ0: number;
}

export interface Scene6TF2Spec {
  tfKind: "tf2";
  sceneId: string;
  seedPath: string;
  objects: ObjectSpec[];
  marker: false;
  goals: [number, number][];
  band: string;
  effX0: number;
  effZ0: number;
}

export type Scene6Spec = Scene6TF1Spec | Scene6TF2Spec;

export async function generateTF1(seedPath: string): Promise<Scene6TF1Spec> {
  const rng: SceneRandom = await rngFor(seedPath);
  for (let attempt = 0; attempt < 2000; attempt++) {
    const order = rng.randbelow(2);
    const shapes: Shape[] = order === 0 ? ["block", "ball"] : ["ball", "block"];
    const pedObj = rng.randbelow(2);
    const pedX = gridUniform(rng, PED_X_LO, PED_X_HI + 0.25);
    const markerX = gridUniform(rng, MARKER_X_LO, MARKER_X_HI + 0.25);
    if (Math.abs(markerX - pedX) < MARKER_PED_CLEAR) continue;
    const xs: number[] = [];
    for (let i = 0; i < 2; i++) {
      const w = objectHalfWidth(shapes[i]);
      let placed = false;
      for (let t = 0; t < 50; t++) {
        const x = gridUniform(rng, OBJ_X_LO, OBJ_X_HI + 0.25);
        if (Math.abs(x - pedX) < C.pedHalfW + w + MIN_GAP) continue;
        if (Math.abs(x - markerX) < MARKER_OBJ_CLEAR) continue;
        if (i === 1 && Math.abs(x - xs[0]) < OBJ_OBJ_GAP) continue;
        xs.push(x);
        placed = true;
        break;
      }
      if (!placed) break;
    }
    if (xs.length < 2) continue;
    const effX0 = gridUniform(rng, C.effXLo + 2, C.effXHi - 2);
    const effZ0 = gridUniform(rng, 28.0, 44.0);
    return {
      tfKind: "tf1",
      sceneId: seedPath.replace(/\//g, "_"),
      seedPath,
      objects: [
        { shape: shapes[0], colorIdx: 0, x0: xs[0] },
        { shape: shapes[1], colorIdx: 1, x0: xs[1] },
      ],
      pedObj, pedX, markerX,
      goals: [[pedObj, pedX], [1 - pedObj, markerX]],
      band: BAND6, effX0, effZ0,
    };
  }
  throw new Error(`tf1 generation failed for ${seedPath}`);
}

export async function generateTF2(seedPath: string): Promise<Scene6TF2Spec> {
  const rng: SceneRandom = await rngFor(seedPath);
  for (let attempt = 0; attempt < 2000; attempt++) {
    const xA = gridUniform(rng, OBJ_X_LO, OBJ_X_HI + 0.25);
    const xB = gridUniform(rng, OBJ_X_LO, OBJ_X_HI + 0.25);
    if (Math.abs(xA - xB) < STACK_GAP) continue;
    const effX0 = gridUniform(rng, C.effXLo + 2, C.effXHi - 2);
    const effZ0 = gridUniform(rng, 28.0, 44.0);
    return {
      tfKind: "tf2",
      sceneId: seedPath.replace(/\//g, "_"),
      seedPath,
      objects: [
        { shape: "block", colorIdx: 0, x0: xA },
        { shape: "block", colorIdx: 1, x0: xB },
      ],
      marker: false,
      goals: [[0, xB]],
      band: BAND6, effX0, effZ0,
    };
  }
  throw new Error(`tf2 generation failed for ${seedPath}`);
}

export async function generateScene6(kind: "tf1" | "tf2",
                                     seedPath: string): Promise<Scene6Spec> {
  if (kind === "tf1") return generateTF1(seedPath);
  if (kind === "tf2") return generateTF2(seedPath);
  throw new Error(`unknown scene6 kind ${kind}`);
}
