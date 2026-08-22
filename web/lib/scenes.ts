/**
 * Scene generation: TS half of the contract with toy_wm/world/scenes.py.
 * The DRAW ORDER inside generateScene is contract-pinned (amendment #3):
 * n_objects, shapes, target, direction, d, x_t, distractor xs, effector
 * x, effector z. Golden fixtures: web/fixtures/scenes.json.
 */

import { SceneRandom, gridUniform, rngFor } from "./rng";

export const BANDS: Record<string, [number, number]> = {
  A: [8.0, 16.0],
  B: [16.0, 28.0],
  C: [28.0, 38.0],
};

export const SHAPES = ["ball", "block"] as const;
export type Shape = (typeof SHAPES)[number];

const MIN_GAP = 3.0;
const CORRIDOR_CLEAR = 16.0;
const X_TARGET_NEAR = 14.0;
const X_GOAL_FAR = 12.0;

// world constants mirrored from toy_wm/world/constants.py (pinned)
export const C = {
  ballRadius: 4.0,
  blockHalf: 4.0,
  effectorRadius: 3.0,
  groundZ: 6.0,
  wallXLo: 2.0,
  wallXHi: 62.0,
  effXLo: 5.5,
  effXHi: 58.5,
  effZLo: 9.5,
  effZHi: 58.0,
  maxStep: 2.5,
  tolSuccess: 3.0,
  vSettle: 0.5,
  holdSteps: 10,
  tMax: 150,
  tMaxTwoStage: 300,
  gravity: 120.0,
  dt: 1.0 / 120.0,
  substeps: 8,
  latchGap: 0.5,
  pedHalfW: 6.0,
  pedHeight: 6.0,
  ballMass: 1.0,
  blockMass: 1.4,
  tileHalfW: 5.0,
};

export const TILE_COLOR_A = [230, 200, 60] as const;
export const TILE_COLOR_B = [200, 70, 200] as const;

export interface ObjectSpec {
  shape: Shape;
  colorIdx: number;
  x0: number;
}

export interface SceneSpec {
  sceneId: string;
  seedPath: string;
  objects: ObjectSpec[];
  targetIdx: number;
  goalX: number;
  band: string;
  effX0: number;
  effZ0: number;
}

export function objectHalfWidth(shape: Shape): number {
  return shape === "ball" ? C.ballRadius : C.blockHalf;
}

export function restZ(shape: Shape): number {
  return C.groundZ + objectHalfWidth(shape);
}

export async function generateScene(
  seedPath: string,
  band: string,
): Promise<SceneSpec> {
  const bandRange = BANDS[band];
  if (!bandRange) throw new Error(`unknown band ${band}`);
  const rng: SceneRandom = await rngFor(seedPath);
  const [dLo, dHi] = bandRange;
  const xLo = C.wallXLo + MIN_GAP;
  const xHi = C.wallXHi - MIN_GAP;

  for (let attempt = 0; attempt < 1000; attempt++) {
    // Contract draw order (amendment #3).
    const nObjects = rng.randint(1, 3);
    const shapes: Shape[] = [];
    for (let i = 0; i < nObjects; i++) shapes.push(rng.choice(SHAPES));
    const targetIdx = rng.randbelow(nObjects);

    const direction = rng.choice([1, -1] as const);
    const d = gridUniform(rng, dLo, dHi);
    let tLo: number, tHi: number;
    if (direction === 1) {
      tLo = X_TARGET_NEAR;
      tHi = 64.0 - X_GOAL_FAR - d;
    } else {
      tLo = X_GOAL_FAR + d;
      tHi = 64.0 - X_TARGET_NEAR;
    }
    if (tHi <= tLo) continue;
    const xT = gridUniform(rng, tLo, tHi);
    const goalX = xT + direction * d;

    const corridorLo = Math.min(xT, goalX) - CORRIDOR_CLEAR;
    const corridorHi = Math.max(xT, goalX) + CORRIDOR_CLEAR;

    const xs: (number | null)[] = new Array(nObjects).fill(null);
    xs[targetIdx] = xT;
    let ok = true;
    for (let i = 0; i < nObjects && ok; i++) {
      if (i === targetIdx) continue;
      const wI = objectHalfWidth(shapes[i]);
      let placed = false;
      for (let t = 0; t < 50; t++) {
        const xi = gridUniform(rng, xLo + wI, xHi - wI);
        if (xi >= corridorLo && xi <= corridorHi) continue;
        let gapsOk = true;
        for (let j = 0; j < nObjects; j++) {
          const xj = xs[j];
          if (xj === null) continue;
          const wJ = objectHalfWidth(shapes[j]);
          if (Math.abs(xi - xj) < wI + wJ + MIN_GAP) {
            gapsOk = false;
            break;
          }
        }
        if (gapsOk) {
          xs[i] = xi;
          placed = true;
          break;
        }
      }
      if (!placed) ok = false;
    }
    if (!ok) continue;

    const effX0 = gridUniform(rng, C.effXLo + 2, C.effXHi - 2);
    const effZ0 = gridUniform(rng, 28.0, 44.0);

    const objects: ObjectSpec[] = [];
    for (let i = 0; i < nObjects; i++) {
      objects.push({ shape: shapes[i], colorIdx: i, x0: xs[i] as number });
    }
    return {
      sceneId: seedPath.replace(/\//g, "_"),
      seedPath,
      objects,
      targetIdx,
      goalX,
      band,
      effX0,
      effZ0,
    };
  }
  throw new Error(`scene generation failed for ${seedPath} band ${band}`);
}
