import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  DEST_OBJ, DEST_PED, Goal4, INSTRUCTIONS4, INSTRUCTIONS4_STACK,
  NEVER_TRAINED, OBJ_COLOR_NAMES, PAIR_LABELS, Scene4Spec, bindInstruction,
  destId, generateScene4, goalOfDest, instrIds, isHeldout, slotOfColor,
  stackLegal,
} from "../lib/scenes4";

const fx = JSON.parse(readFileSync("fixtures/scenes4.json", "utf8"));

interface Row {
  seed_path: string; obj_slot: number; goal_slot: Goal4;
  high_attempts: boolean; instr_ids: number[]; pair: number[];
  band: string; heldout: boolean;
  scene: { scene_id: string; tile_xa: number; tile_xb: number;
           tile_colors: number[]; ped_x: number; eff_x0: number;
           eff_z0: number;
           objects: { shape: string; color_idx: number; x0: number }[] };
}

function sameScene(s: Scene4Spec, g: Row["scene"]) {
  expect(s.effX0).toBe(g.eff_x0);
  expect(s.effZ0).toBe(g.eff_z0);
  expect(s.tileXa).toBe(g.tile_xa);
  expect(s.tileXb).toBe(g.tile_xb);
  expect(s.tileColors).toEqual(g.tile_colors);
  expect(s.pedX).toBe(g.ped_x);
  for (let i = 0; i < 2; i++) {
    expect(s.objects[i].shape).toBe(g.objects[i].shape);
    expect(s.objects[i].colorIdx).toBe(g.objects[i].color_idx);
    expect(s.objects[i].x0).toBe(g.objects[i].x0);
  }
}

describe("scene4 generation + instruction binding contract (exact)", () => {
  const rows: Row[] = fx.rows;

  it("fixture covers every colour, both shapes, both pedestal sides, "
     + "held-out pairings and the attempt cap", () => {
    const obj = new Set(rows.flatMap((r) => r.scene.objects.map(
      (o) => o.color_idx)));
    const tile = new Set(rows.flatMap((r) => r.scene.tile_colors));
    const shapes = new Set(rows.flatMap((r) => r.scene.objects.map(
      (o) => o.shape)));
    const sides = new Set(rows.map((r) => r.scene.ped_x < 32));
    expect([...obj].sort()).toEqual([0, 1, 2, 3]);
    expect([...tile].sort()).toEqual([0, 1, 2, 3]);
    expect([...shapes].sort()).toEqual(["ball", "block"]);
    expect(sides.size).toBe(2);
    expect(rows.some((r) => r.heldout)).toBe(true);
    expect(rows.some((r) => r.high_attempts)).toBe(true);
    const cells = new Set(rows.map((r) => `${r.obj_slot}_${r.goal_slot}`));
    expect(cells.size).toBe(INSTRUCTIONS4.length);
  });

  it("reproduces every golden scene, id, pairing and instruction ids",
     async () => {
    for (const row of rows) {
      const t = bindInstruction(await generateScene4(row.seed_path),
                                row.obj_slot, row.goal_slot);
      sameScene(t, row.scene);
      expect(t.sceneId).toBe(row.scene.scene_id);
      expect(t.pair).toEqual(row.pair);
      expect(t.band).toBe(row.band);
      expect(t.heldout).toBe(row.heldout);
      expect(instrIds(t)).toEqual(row.instr_ids);
    }
  });

  it("colour lookups invert the binding", async () => {
    for (const row of rows) {
      const s = await generateScene4(row.seed_path);
      const [oc, d] = row.pair;
      expect(slotOfColor(s, oc)).toBe(row.obj_slot);
      expect(goalOfDest(s, d)).toBe(row.goal_slot);
      expect(destId(s, row.goal_slot)).toBe(d);
    }
    const s = await generateScene4(rows[0].seed_path);
    const absentObj = [0, 1, 2, 3].find(
      (c) => !s.objects.some((o) => o.colorIdx === c)) as number;
    const absentTile = [0, 1, 2, 3].find(
      (c) => !s.tileColors.includes(c)) as number;
    expect(slotOfColor(s, absentObj)).toBeNull();
    expect(goalOfDest(s, absentTile)).toBeNull();
    expect(goalOfDest(s, DEST_PED)).toBe("ped");
  });

  it("held-out rule: exactly the four never-trained pairings", () => {
    expect(NEVER_TRAINED.length).toBe(4);
    expect(PAIR_LABELS.length).toBe(24);
    let n = 0;
    for (let o = 0; o < 4; o++) for (let d = 0; d < 6; d++) {
      if (isHeldout([o, d])) n++;
    }
    expect(n).toBe(4);
    for (let o = 0; o < 4; o++) expect(isHeldout([o, DEST_OBJ])).toBe(false);
    expect(() => isHeldout([4, 0])).toThrow();
    expect(() => isHeldout([0, 6])).toThrow();
  });

  it("a stack instruction: legal only on a block, ids [colour, 5]",
     async () => {
    for (const row of rows.filter((r) => r.goal_slot === "tile_a")) {
      const base = await generateScene4(row.seed_path);
      for (const [o] of INSTRUCTIONS4_STACK) {
        const legal = base.objects[1 - o].shape === "block";
        expect(stackLegal(base, o)).toBe(legal);
        if (legal) {
          const t = bindInstruction(base, o, "obj");
          expect(instrIds(t)).toEqual([base.objects[o].colorIdx, DEST_OBJ]);
          expect(t.goalX).toBe(base.objects[1 - o].x0);
          expect(t.band).toBe(`${OBJ_COLOR_NAMES[base.objects[o].colorIdx]}-obj`);
          expect(destId(base, "obj")).toBe(5);
          expect(goalOfDest(base, DEST_OBJ)).toBe("obj");
        } else {
          expect(() => bindInstruction(base, o, "obj")).toThrow(/not a block/);
        }
      }
    }
  });

  it("refuses an out-of-range instruction", async () => {
    const base = await generateScene4(rows[0].seed_path);
    expect(() => bindInstruction(base, 2, "ped")).toThrow();
    expect(() => bindInstruction(base, 0, "floor" as Goal4)).toThrow();
  });
});
