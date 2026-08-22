/**
 * F4 commanded scenes: TS half of the contract with
 * toy_wm/world/scenes4.py (constructive flank layout). Contract draw
 * order: shapes(2), side, ped_x, tile_lo, tile_hi, swap, obj_x0,
 * obj_x1 (50-try rejection each), eff_x, eff_z. Golden fixtures:
 * fixtures/scenes4.json. The web deploys the MARKER variant (goal in
 * pixels) — the R4.5 binding-trunk demo.
 */

import { SceneRandom, gridUniform, rngFor } from "./rng";
import { C, ObjectSpec, SHAPES, Shape } from "./scenes";

export const GOALS4 = ["tile_a", "tile_b", "ped"] as const;
export type Goal4 = (typeof GOALS4)[number];

const TILE_MIN_SEP = 13.0;
const TILE_PED_SEP = 14.0;
const PED_FLANK: [number, number] = [14.0, 20.0];
const OBJ_X_LO = 9.0;
const OBJ_X_HI = 55.0;
const OBJ_TILE_CLEAR = 6.0;
const OBJ_PED_CLEAR = 13.0;
const OBJ_MUTUAL_GAP = 17.0;

export interface Scene4Spec {
  sceneId: string;
  seedPath: string;
  objects: ObjectSpec[];
  tileXa: number;
  tileXb: number;
  pedX: number;
  effX0: number;
  effZ0: number;
}

export interface Task4Spec extends Scene4Spec {
  objSlot: number;
  goalSlot: Goal4;
  marker: boolean;
  goals: [number, number][];
  goalKind: "tile" | "ped";
}

export function bindInstruction(s: Scene4Spec, objSlot: number,
                                goalSlot: Goal4,
                                marker: boolean): Task4Spec {
  const goalX = goalSlot === "tile_a" ? s.tileXa
    : goalSlot === "tile_b" ? s.tileXb : s.pedX;
  return {
    ...s,
    sceneId: `${s.sceneId}__${objSlot}_${goalSlot}`,
    objSlot, goalSlot, marker,
    goals: [[objSlot, goalX]],
    goalKind: goalSlot === "ped" ? "ped" : "tile",
  };
}

export async function generateScene4(seedPath: string):
    Promise<Scene4Spec> {
  const rng: SceneRandom = await rngFor(seedPath);
  for (let attempt = 0; attempt < 300; attempt++) {
    const shapes: Shape[] = [rng.choice(SHAPES), rng.choice(SHAPES)];
    const side = rng.choice([1, -1] as const);
    let pedX: number, tLo: number, tHi: number;
    if (side === 1) {
      pedX = gridUniform(rng, PED_FLANK[0], PED_FLANK[1] + 0.25);
      tLo = pedX + TILE_PED_SEP;
      tHi = 52.0;
    } else {
      pedX = gridUniform(rng, 64.0 - PED_FLANK[1],
                         64.0 - PED_FLANK[0] + 0.25);
      tLo = 12.0;
      tHi = pedX - TILE_PED_SEP;
    }
    const tileLo = gridUniform(rng, tLo, tHi - TILE_MIN_SEP + 0.25);
    const tileHi = gridUniform(rng, tileLo + TILE_MIN_SEP, tHi + 0.25);
    const swap = rng.randbelow(2) === 1;
    const [tileXa, tileXb] = swap ? [tileHi, tileLo] : [tileLo, tileHi];
    const oLo = side === 1 ? Math.max(OBJ_X_LO, pedX + OBJ_PED_CLEAR)
      : OBJ_X_LO;
    const oHi = side === 1 ? OBJ_X_HI
      : Math.min(OBJ_X_HI, pedX - OBJ_PED_CLEAR);
    const xs: number[] = [];
    let ok = true;
    for (let i = 0; i < 2; i++) {
      let placed = false;
      for (let t = 0; t < 50; t++) {
        const x = gridUniform(rng, oLo, oHi + 0.25);
        if (Math.abs(x - tileXa) < OBJ_TILE_CLEAR) continue;
        if (Math.abs(x - tileXb) < OBJ_TILE_CLEAR) continue;
        if (xs.length && Math.abs(x - xs[0]) < OBJ_MUTUAL_GAP) continue;
        xs.push(x);
        placed = true;
        break;
      }
      if (!placed) { ok = false; break; }
    }
    if (!ok) continue;
    const effX0 = gridUniform(rng, C.effXLo + 2, C.effXHi - 2);
    const effZ0 = gridUniform(rng, 28.0, 44.0);
    return {
      sceneId: seedPath.replace(/\//g, "_"),
      seedPath,
      objects: [
        { shape: shapes[0], colorIdx: 0, x0: xs[0] },
        { shape: shapes[1], colorIdx: 1, x0: xs[1] },
      ],
      tileXa, tileXb, pedX, effX0, effZ0,
    };
  }
  throw new Error(`scene4 generation failed for ${seedPath}`);
}
