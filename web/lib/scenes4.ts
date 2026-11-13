/**
 * F4 commanded scenes: TS half of the contract with
 * toy_wm/world/scenes4.py (constructive flank layout). Contract draw
 * order: shapes(2), side, ped_x, tile_lo, tile_hi, swap, obj_x0,
 * obj_x1 (50-try rejection each), eff_x, eff_z. Golden fixtures:
 * fixtures/scenes4.json. The web runs the MARKER variant (the goal is
 * conveyed only in pixels). recoveryScene4 twins the R7 amendment #12
 * near-miss starts (fixtures/scenes4_rec.json).
 */

import { SceneRandom, gridUniform, rngFor } from "./rng";
import { C, ObjectSpec, SHAPES, Shape, objectHalfWidth } from "./scenes";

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


// ---- R7 amendment #12: near-miss recovery starts ------------------------
const REC4_OFFSET: [number, number] = [3.25, 8.0];
const REC4_PED_MODES = ["on", "beside"] as const;

/** No legal near-miss position for this (scene, instruction): the wall or
 * the other object blocks all 50 draws (python: RecoveryInfeasible). */
export class RecoveryInfeasible extends Error {
  constructor(msg: string) {
    super(msg);
    this.name = "RecoveryInfeasible";
  }
}

/** Base scene (unchanged) with the TARGET object left 3.25-8 u from its
 * goal. Draw order after the base: ped mode (always drawn), then up to
 * 50 x (side, offset). Twin of scenes4.recovery_scene4. */
export async function recoveryScene4(seedPath: string, objSlot: number,
                                     goalSlot: Goal4): Promise<Scene4Spec> {
  if ((objSlot !== 0 && objSlot !== 1) || !GOALS4.includes(goalSlot)) {
    throw new Error(`bad instruction (${objSlot}, ${goalSlot})`);
  }
  const base = await generateScene4(seedPath);
  const rng: SceneRandom = await rngFor(seedPath + "/recovery");
  const mode = rng.choice(REC4_PED_MODES);
  const target = base.objects[objSlot];
  const other = base.objects[1 - objSlot];
  const w = objectHalfWidth(target.shape);
  const wOther = objectHalfWidth(other.shape);
  const goalX = goalSlot === "tile_a" ? base.tileXa
    : goalSlot === "tile_b" ? base.tileXb : base.pedX;
  for (let t = 0; t < 50; t++) {
    const side = rng.choice([1, -1] as const);
    const offset = gridUniform(rng, REC4_OFFSET[0], REC4_OFFSET[1] + 0.25);
    let x: number;
    if (goalSlot !== "ped" || mode === "on") {
      x = goalX + side * offset;
    } else {
      const openSide = base.pedX < 32.0 ? 1 : -1;
      x = base.pedX + openSide * (
        C.pedHalfW + w + (offset - REC4_OFFSET[0]) + 0.25);
    }
    if (!(C.wallXLo + w + 1.0 <= x && x <= C.wallXHi - w - 1.0)) continue;
    if (Math.abs(x - other.x0) < w + wOther + 1.0) continue;
    if ((goalSlot !== "ped" || mode === "beside")
        && Math.abs(x - base.pedX) < C.pedHalfW + w) continue;
    const objects = base.objects.map((o, i) => i === objSlot
      ? { ...o, x0: x } : o);
    return { ...base, objects, sceneId: base.sceneId + "_rec" };
  }
  throw new RecoveryInfeasible(
    `recoveryScene4: no legal near-miss for ${seedPath} `
    + `(${objSlot}, ${goalSlot})`);
}
