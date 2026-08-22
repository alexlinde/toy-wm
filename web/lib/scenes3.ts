/**
 * F3 pick_place scene generation: TS half of the contract with
 * toy_wm/world/scenes3.py. Contract draw order: shape, distractor?,
 * d, direction, ped_x, (distractor shape + x loop), eff_x, eff_z.
 * Golden fixtures: fixtures/scenes3.json.
 */

import { SceneRandom, gridUniform, rngFor } from "./rng";
import { C, ObjectSpec, SHAPES, Shape, objectHalfWidth } from "./scenes";

export const BANDS3: Record<string, [number, number]> = {
  A: [8.0, 16.0],
  B: [16.0, 28.0],
  C: [28.0, 38.0],
};

const MIN_GAP = 3.0;
const PED_X_LO = 14.0;
const PED_X_HI = 50.0;
const TARGET_X_LO = 12.0;
const TARGET_X_HI = 52.0;
const CLEAR = 16.0;
const PED_CLEAR = 12.0;

export interface Scene3Spec {
  sceneId: string;
  seedPath: string;
  objects: ObjectSpec[];
  targetIdx: number;
  pedX: number;
  goals: [number, number][];
  band: string;
  effX0: number;
  effZ0: number;
}

export async function generateScene3(
  seedPath: string,
  band: string,
): Promise<Scene3Spec> {
  const bandRange = BANDS3[band];
  if (!bandRange) throw new Error(`unknown band ${band}`);
  const rng: SceneRandom = await rngFor(seedPath);
  const [dLo, dHi] = bandRange;

  for (let attempt = 0; attempt < 200; attempt++) {
    const shape: Shape = rng.choice(SHAPES);
    const withDistractor = rng.randbelow(2) === 1;
    const d = gridUniform(rng, dLo, dHi);
    const direction = rng.choice([1, -1] as const);
    const pedX = gridUniform(rng, PED_X_LO, PED_X_HI + 0.25);
    const xT = pedX - direction * d;
    const wT = objectHalfWidth(shape);
    if (xT < TARGET_X_LO || xT > TARGET_X_HI) continue;
    if (Math.abs(xT - pedX) < C.pedHalfW + wT + MIN_GAP) continue;

    const objects: ObjectSpec[] = [{ shape, colorIdx: 0, x0: xT }];
    if (withDistractor) {
      const dshape: Shape = rng.choice(SHAPES);
      const wD = objectHalfWidth(dshape);
      let placed = false;
      for (let t = 0; t < 50; t++) {
        const xd = gridUniform(rng, 2.0 + MIN_GAP + wD,
                               62.0 - MIN_GAP - wD + 0.25);
        if (Math.abs(xd - xT) < CLEAR) continue;
        if (Math.abs(xd - pedX) < C.pedHalfW + wD + PED_CLEAR) continue;
        objects.push({ shape: dshape, colorIdx: 1, x0: xd });
        placed = true;
        break;
      }
      if (!placed) continue;
    }

    const effX0 = gridUniform(rng, C.effXLo + 2, C.effXHi - 2);
    const effZ0 = gridUniform(rng, 28.0, 44.0);
    return {
      sceneId: seedPath.replace(/\//g, "_"),
      seedPath,
      objects,
      targetIdx: 0,
      pedX,
      goals: [[0, pedX]],
      band,
      effX0,
      effZ0,
    };
  }
  throw new Error(`scene3 generation failed for ${seedPath} band ${band}`);
}
