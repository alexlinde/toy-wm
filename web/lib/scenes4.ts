/**
 * F4 commanded scenes, world v6: TS half of the contract with
 * toy_wm/world/scenes4.py (constructive flank layout + the colour
 * family). Contract draw order, from rngFor(seedPath): per attempt
 * (<= GEN4_MAX_ATTEMPTS) shapes(2), side, ped_x, tile_lo, tile_hi, swap,
 * obj_x0, obj_x1 (50-try rejection each); after an accepted attempt
 * eff_x, eff_z, then the two object colours, then the two tile colours,
 * each pair as c0 = randbelow(4), c1 = (c0 + 1 + randbelow(3)) % 4.
 *
 * Nothing in the image says which object goes where: the task is ONE
 * bound instruction (object slot -> goal slot: a tile, the pedestal, or
 * "obj", on the other object, R9 design #44), given to the policy as the
 * colour pairing [object colour id, destination id] (instrIds;
 * destination id DEST_OBJ = 5 for a stack, DEST_NULL = 6).
 * recoveryScene4 twins the near-miss starts. Golden fixtures:
 * fixtures/scenes4.json, fixtures/scenes4_rec.json; constants:
 * fixtures/constants.json (tests/constants.test.ts).
 */

import { SceneRandom, gridUniform, rngFor } from "./rng";
import { C, ObjectSpec, SHAPES, Shape, objectHalfWidth } from "./scenes";

/** The placement goal slots (scenes4.PLACE_GOALS4). */
export const PLACE_GOALS4 = ["tile_a", "tile_b", "ped"] as const;
/** Goal-slot order; "obj" (R9 design #44, world v6) = on the other
 * object, a stack: legal only when the other object is a block. */
export const GOALS4 = [...PLACE_GOALS4, "obj"] as const;
export type Goal4 = (typeof GOALS4)[number];
export type PlaceGoal4 = (typeof PLACE_GOALS4)[number];

/** The six placement slot instructions, in the lab's order
 * (scenes4.INSTRUCTIONS4). */
export const INSTRUCTIONS4: [number, Goal4][] = [0, 1].flatMap(
  (o) => PLACE_GOALS4.map((g) => [o, g] as [number, Goal4]));
/** The stack slot instructions (scenes4.INSTRUCTIONS4_STACK); a scene's
 * legal ones are those stackLegal allows. */
export const INSTRUCTIONS4_STACK: [number, Goal4][] = [[0, "obj"], [1, "obj"]];

// ---- colours and pairings (world v5, R8 amendment #5) --------------------
export const OBJ_COLOR_NAMES = ["red", "green", "blue", "pink"] as const;
export const TILE_COLOR_NAMES = ["yellow", "magenta", "cyan", "brown"] as const;
export const N_OBJ_COLORS = OBJ_COLOR_NAMES.length;
export const N_TILE_COLORS = TILE_COLOR_NAMES.length;
/** destination id of the pedestal (tile colour ids are 0-3) */
export const DEST_PED = N_TILE_COLORS;
/** destination id of "on the other object" (a stack, R9 design #44) */
export const DEST_OBJ = DEST_PED + 1;
export const DEST_NAMES = [...TILE_COLOR_NAMES, "ped", "obj"] as const;
export const N_DESTS = DEST_NAMES.length;

/** A colour pairing: [object colour id, destination id]. */
export type Pairing = [number, number];

/** The pairings that never enter training data (scenes4.NEVER_TRAINED). */
export const NEVER_TRAINED: Pairing[] = [[1, 1], [0, 2], [2, DEST_PED], [3, 0]];

export function pairLabel(p: Pairing): string {
  return `${OBJ_COLOR_NAMES[p[0]]}-${DEST_NAMES[p[1]]}`;
}

/** All 24 pairings in the lab's order, and their labels (PAIR_LABELS). */
export const PAIRINGS: Pairing[] = Array.from({ length: N_OBJ_COLORS },
  (_, o) => Array.from({ length: N_DESTS }, (_, d) => [o, d] as Pairing))
  .flat();
export const PAIR_LABELS = PAIRINGS.map(pairLabel);

export function isHeldout(p: Pairing): boolean {
  if (!PAIRINGS.some(([o, d]) => o === p[0] && d === p[1])) {
    throw new Error(`not a pairing: ${JSON.stringify(p)}`);
  }
  return NEVER_TRAINED.some(([o, d]) => o === p[0] && d === p[1]);
}

// ---- generator constants (scenes4.py) ------------------------------------
export const TILE_MIN_SEP = 13.0;
export const TILE_PED_SEP = 14.0;
export const PED_FLANK: [number, number] = [14.0, 20.0];
export const OBJ_X_LO = 9.0;
export const OBJ_X_HI = 55.0;
export const OBJ_TILE_CLEAR = 7.0;
export const GEN4_MAX_ATTEMPTS = 2000;
export const OBJ_PED_CLEAR = 13.0;
export const OBJ_MUTUAL_GAP = 17.0;
export const REC4_OFFSET: [number, number] = [7.0, 12.0];

export interface Scene4Spec {
  sceneId: string;
  seedPath: string;
  /** 2 objects; colorIdx = object colour id */
  objects: ObjectSpec[];
  tileXa: number;
  tileXb: number;
  /** [tile_a colour id, tile_b colour id] */
  tileColors: [number, number];
  pedX: number;
  effX0: number;
  effZ0: number;
}

/** A Scene4 with one bound instruction (scenes4.Task4Spec). */
export interface Task4 extends Scene4Spec {
  objSlot: number;
  goalSlot: Goal4;
  /** the goal's x (tile centre, pedestal centre, or a stack base's
   * start x) */
  goalX: number;
  /** the colour pairing [object colour id, destination id] */
  pair: Pairing;
  /** pairing label, e.g. red-cyan (Task4Spec.band) */
  band: string;
  heldout: boolean;
}

/** The destination's x (Task4Spec.goal_x). A stack's destination moves
 * with the base: this is the base's START x; truth uses its current x. */
export function goalX(s: Scene4Spec, g: Goal4, objSlot: number): number {
  return g === "tile_a" ? s.tileXa : g === "tile_b" ? s.tileXb
    : g === "obj" ? s.objects[1 - objSlot].x0 : s.pedX;
}

/** Destination id of a goal slot in this scene (scenes4._dest_id). */
export function destId(s: Scene4Spec, g: Goal4): number {
  return g === "tile_a" ? s.tileColors[0] : g === "tile_b" ? s.tileColors[1]
    : g === "obj" ? DEST_OBJ : DEST_PED;
}

/** scenes4.stack_legal: "put object objSlot on the other object" is
 * legal iff the other object (the base) is a block (world v6: a ball
 * rests on a block's flat top, nothing rests on a ball). */
export function stackLegal(s: Scene4Spec, objSlot: number): boolean {
  if (objSlot !== 0 && objSlot !== 1) {
    throw new Error(`bad object slot ${objSlot}`);
  }
  return s.objects[1 - objSlot].shape === "block";
}

/** scenes4.bind_instruction twin; a bad slot or an illegal stack
 * throws. */
export function bindInstruction(s: Scene4Spec, objSlot: number,
                                goalSlot: Goal4): Task4 {
  if ((objSlot !== 0 && objSlot !== 1) || !GOALS4.includes(goalSlot)) {
    throw new Error(`bad instruction (${objSlot}, ${goalSlot})`);
  }
  if (goalSlot === "obj" && !stackLegal(s, objSlot)) {
    throw new Error(`illegal stack instruction (${objSlot}, obj): the base `
                    + `is a ${s.objects[1 - objSlot].shape}, not a block`);
  }
  const pair: Pairing = [s.objects[objSlot].colorIdx, destId(s, goalSlot)];
  return {
    ...s,
    sceneId: `${s.sceneId}__${objSlot}_${goalSlot}`,
    objSlot, goalSlot, goalX: goalX(s, goalSlot, objSlot), pair,
    band: pairLabel(pair), heldout: isHeldout(pair),
  };
}

/** The scene's object slot of an object colour id (null: absent). */
export function slotOfColor(s: Scene4Spec, colorIdx: number): number | null {
  const i = s.objects.findIndex((o) => o.colorIdx === colorIdx);
  return i < 0 ? null : i;
}

/** The scene's goal slot of a destination id (null: absent). DEST_OBJ is
 * "obj" whatever the object (legality is bindInstruction's). */
export function goalOfDest(s: Scene4Spec, dest: number): Goal4 | null {
  if (dest === DEST_PED) return "ped";
  if (dest === DEST_OBJ) return "obj";
  if (dest === s.tileColors[0]) return "tile_a";
  if (dest === s.tileColors[1]) return "tile_b";
  return null;
}

export const OBJ_NULL = N_OBJ_COLORS;
export const DEST_NULL = N_DESTS;
export const INSTR_LEN = 2;

/** The policy's instruction input (train/dataset.py instr_ids):
 * [object colour id, destination id]. */
export function instrIds(t: Task4): number[] {
  return [t.pair[0], t.pair[1]];
}

/** Two distinct ids of 4 (scenes4._two_distinct4; no rejection). */
function twoDistinct4(rng: SceneRandom): [number, number] {
  const c0 = rng.randbelow(4);
  const c1 = (c0 + 1 + rng.randbelow(3)) % 4;
  return [c0, c1];
}

export async function generateScene4(seedPath: string):
    Promise<Scene4Spec> {
  const rng: SceneRandom = await rngFor(seedPath);
  for (let attempt = 0; attempt < GEN4_MAX_ATTEMPTS; attempt++) {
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
    const objC = twoDistinct4(rng);
    const tileC = twoDistinct4(rng);
    return {
      sceneId: seedPath.replace(/\//g, "_"),
      seedPath,
      objects: [
        { shape: shapes[0], colorIdx: objC[0], x0: xs[0] },
        { shape: shapes[1], colorIdx: objC[1], x0: xs[1] },
      ],
      tileXa, tileXb, tileColors: tileC, pedX, effX0, effZ0,
    };
  }
  throw new Error(`scene4 generation failed for ${seedPath}`);
}


// ---- near-miss recovery starts (R7 amendment #12; v5: R8 amendment #5) --

/** No legal near-miss position for this (scene, instruction): the wall,
 * the pedestal or the other object blocks all 50 draws (python:
 * RecoveryInfeasible). */
export class RecoveryInfeasible extends Error {
  constructor(msg: string) {
    super(msg);
    this.name = "RecoveryInfeasible";
  }
}

/** Base scene (unchanged) with the TARGET object left 7-12 u from its
 * tile goal, or beside the pedestal on its open side for a pedestal goal
 * (never on it). Draw order after the base, from rngFor(seedPath +
 * "/recovery"): up to 50 x (side, offset). Twin of
 * scenes4.recovery_scene4. */
export async function recoveryScene4(seedPath: string, objSlot: number,
                                     goalSlot: Goal4): Promise<Scene4Spec> {
  if ((objSlot !== 0 && objSlot !== 1)
      || !(PLACE_GOALS4 as readonly string[]).includes(goalSlot)) {
    throw new Error(`bad near-miss instruction (${objSlot}, ${goalSlot})`);
  }
  const base = await generateScene4(seedPath);
  const rng: SceneRandom = await rngFor(seedPath + "/recovery");
  const target = base.objects[objSlot];
  const other = base.objects[1 - objSlot];
  const w = objectHalfWidth(target.shape);
  const wOther = objectHalfWidth(other.shape);
  const gx = goalX(base, goalSlot, objSlot);
  for (let t = 0; t < 50; t++) {
    const side = rng.choice([1, -1] as const);
    const offset = gridUniform(rng, REC4_OFFSET[0], REC4_OFFSET[1] + 0.25);
    let x: number;
    if (goalSlot !== "ped") {
      x = gx + side * offset;
    } else {
      const openSide = base.pedX < 32.0 ? 1 : -1;
      x = base.pedX + openSide * (
        C.pedHalfW + w + (offset - REC4_OFFSET[0]) + 0.25);
    }
    if (!(C.wallXLo + w + 1.0 <= x && x <= C.wallXHi - w - 1.0)) continue;
    if (Math.abs(x - other.x0) < w + wOther + 1.0) continue;
    if (Math.abs(x - base.pedX) < C.pedHalfW + w) continue;
    const objects = base.objects.map((o, i) => i === objSlot
      ? { ...o, x0: x } : o);
    return { ...base, objects, sceneId: base.sceneId + "_rec" };
  }
  throw new RecoveryInfeasible(
    `recoveryScene4: no legal near-miss for ${seedPath} `
    + `(${objSlot}, ${goalSlot})`);
}
