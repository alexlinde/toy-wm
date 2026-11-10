/**
 * Two-stage scene generation: TS half of the contract with
 * toy_wm/world/scenes2.py (R2 amendment #1 constructive generator).
 * Contract draw order: shapes(2), D, d1, role, layout(when D<=21.75),
 * mirror, xA, xB, eff_x, eff_z. Golden fixtures: fixtures/scenes2.json.
 */

import { SceneRandom, gridUniform, rngFor } from "./rng";
import { C, ObjectSpec, Shape, SHAPES, objectHalfWidth } from "./scenes";

export const BANDS2: Record<string, [number, number]> = {
  A: [16.0, 19.0],
  B: [19.0, 22.0],
  C: [22.0, 24.0],
};

const STAGE_D_LO = 8.0;
const STAGE_D_HI = 16.0;
const MIN_GAP = 3.0;
const MARKER_GAP = 4.0;
const CORR = 16.0;

export interface Scene2Spec {
  sceneId: string;
  seedPath: string;
  objects: ObjectSpec[];
  goals: [number, number][]; // [targetIdx, goalX]
  band: string;
  effX0: number;
  effZ0: number;
}

export type AnyScene = Scene2Spec | import("./scenes").SceneSpec |
  import("./scenes3").Scene3Spec | import("./scenes4").Task4Spec |
  import("./scenes6").Scene6Spec;

export function goalsOf(scene: AnyScene): [number, number][] {
  if ("goals" in scene) return scene.goals;
  return [[scene.targetIdx, scene.goalX]];
}

export function pedXOf(scene: AnyScene): number | null {
  return "pedX" in scene ? scene.pedX : null;
}

export async function generateScene2(
  seedPath: string,
  band: string,
): Promise<Scene2Spec> {
  const bandRange = BANDS2[band];
  if (!bandRange) throw new Error(`unknown band ${band}`);
  const rng: SceneRandom = await rngFor(seedPath);
  const [tLo, tHi] = bandRange;

  for (let attempt = 0; attempt < 50; attempt++) {
    const shapes: Shape[] = [rng.choice(SHAPES), rng.choice(SHAPES)];
    const D = gridUniform(rng, tLo, tHi);
    const d1Lo = Math.max(STAGE_D_LO, D - (STAGE_D_HI - 0.25));
    const d1Hi = Math.min(STAGE_D_HI - 0.25, D - STAGE_D_LO);
    const d1 = gridUniform(rng, d1Lo, d1Hi + 0.25);
    const d2 = D - d1;
    const role = rng.choice([0, 1] as const);
    const useSame = D <= 21.75 && rng.randbelow(2) === 1;
    const mirror = rng.choice([1, -1] as const);

    const wA = objectHalfWidth(shapes[role]);
    const wB = objectHalfWidth(shapes[1 - role]);
    const dA = role === 0 ? d1 : d2;
    const dB = role === 0 ? d2 : d1;
    const sep = Math.max(CORR + 0.25, wA + wB + MIN_GAP + 0.25);

    let xA: number, gA: number, xB: number, gB: number;
    if (useSame) {
      const xaHi = 52.0 - dB - sep - dA;
      if (xaHi < 14.0) continue;
      xA = gridUniform(rng, 14.0, xaHi + 0.25);
      gA = xA + dA;
      xB = gridUniform(rng, gA + sep, 52.0 - dB + 0.25);
      gB = xB + dB;
    } else {
      const xaHi = 52.0 - dB - sep;
      if (xaHi < 12.0 + dA) continue;
      xA = gridUniform(rng, 12.0 + dA, xaHi + 0.25);
      gA = xA - dA;
      xB = gridUniform(rng, xA + sep, 52.0 - dB + 0.25);
      gB = xB + dB;
    }

    if (mirror === -1) {
      xA = 64.0 - xA; gA = 64.0 - gA; xB = 64.0 - xB; gB = 64.0 - gB;
    }

    if (Math.abs(gA - gB) < MARKER_GAP ||
        Math.abs(xA - xB) < wA + wB + MIN_GAP) continue;

    let x0: number, g0: number, x1: number, g1: number;
    if (role === 0) {
      x0 = xA; g0 = gA; x1 = xB; g1 = gB;
    } else {
      x0 = xB; g0 = gB; x1 = xA; g1 = gA;
    }

    const effX0 = gridUniform(rng, C.effXLo + 2, C.effXHi - 2);
    const effZ0 = gridUniform(rng, 28.0, 44.0);

    return {
      sceneId: seedPath.replace(/\//g, "_"),
      seedPath,
      objects: [
        { shape: shapes[0], colorIdx: 0, x0 },
        { shape: shapes[1], colorIdx: 1, x0: x1 },
      ],
      goals: [[0, g0], [1, g1]],
      band,
      effX0,
      effZ0,
    };
  }
  throw new Error(`scene2 generation failed for ${seedPath} band ${band}`);
}
