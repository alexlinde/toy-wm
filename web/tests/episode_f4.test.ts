import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Episode } from "../lib/episode";
import { C, restZ } from "../lib/scenes";
import { bindInstruction, generateScene4, recoveryScene4 } from "../lib/scenes4";

const ped = JSON.parse(readFileSync("fixtures/engine_ped_start.json", "utf8"));

function state(ep: Episode): number[] {
  const out = [ep.engine.effX, ep.engine.effZ];
  for (const b of ep.engine.bodies) out.push(b.x, b.z, b.vx, b.vz);
  return out;
}

describe("pedestal start-height rule (engine golden, bit-exact)", () => {
  for (const g of ped) {
    it(`${g.seed_path} ${g.goal_slot} (${g.ped_mode}): ${g.n_steps} zero steps`,
       async () => {
      const base = await recoveryScene4(g.seed_path, g.obj_slot, g.goal_slot);
      const ep = new Episode(bindInstruction(base, g.obj_slot, g.goal_slot, true));
      const check = (t: string) => {
        const got = state(ep);
        const want = g.checks[t] as number[];
        expect(got.length).toBe(want.length);
        for (let i = 0; i < want.length; i++) {
          if (got[i] !== want[i]) {
            throw new Error(`t=${t} idx=${i}: got ${got[i]} want ${want[i]}`);
          }
        }
      };
      check("0");
      for (let t = 0; t < g.n_steps; t++) {
        ep.engine.controlStep(0, 0, false);
        if (g.checks[String(t + 1)]) check(String(t + 1));
      }
    });
  }

  it("a ped-on start rests on the pedestal top, a ground start at rest height",
     async () => {
    const on = ped.find((g: { ped_mode: string; goal_slot: string }) =>
      g.goal_slot === "ped" && g.ped_mode === "on");
    const base = await recoveryScene4(on.seed_path, on.obj_slot, on.goal_slot);
    const ep = new Episode(bindInstruction(base, on.obj_slot, on.goal_slot, true));
    const b = ep.engine.bodies[on.obj_slot];
    expect(b.z).toBe(restZ(b.shape) + C.pedHeight);
    const tile = ped.find((g: { goal_slot: string }) => g.goal_slot === "tile_a");
    const bt = await recoveryScene4(tile.seed_path, tile.obj_slot, "tile_a");
    const et = new Episode(bindInstruction(bt, tile.obj_slot, "tile_a", true));
    const t = et.engine.bodies[tile.obj_slot];
    expect(t.z).toBe(restZ(t.shape));
  });
});

describe("F4 success scoring (truth.py make_tracker contract)", () => {
  it("tile goal: on the ground within tolerance, held and settled", async () => {
    const base = await generateScene4("webfix4/0");
    const s = bindInstruction(base, 0, "tile_a", true);
    const ep = new Episode(s);
    expect(ep.tracker.update(ep.engine)).toBe(false);
    const b = ep.engine.bodies[0];
    b.x = s.tileXa + 1.0;
    let done = false;
    for (let k = 0; k < C.holdSteps; k++) done = ep.tracker.update(ep.engine);
    expect(done).toBe(true);
  });

  it("pedestal goal: x at the pedestal is not enough, it must be on top",
     async () => {
    const base = await generateScene4("webfix4/0");
    const s = bindInstruction(base, 0, "ped", true);
    const ep = new Episode(s);
    const b = ep.engine.bodies[0];
    b.x = s.pedX; b.z = restZ(b.shape);       // on the ground (inside) -> no
    let done = false;
    for (let k = 0; k < C.holdSteps + 2; k++) done = ep.tracker.update(ep.engine);
    expect(done).toBe(false);
    b.z = restZ(b.shape) + C.pedHeight;       // on top -> yes
    for (let k = 0; k < C.holdSteps; k++) done = ep.tracker.update(ep.engine);
    expect(done).toBe(true);
  });

  it("a tile goal does not demand elevation although the scene has a pedestal",
     async () => {
    const base = await generateScene4("webfix4/1");
    const ep = new Episode(bindInstruction(base, 1, "tile_b", true));
    const x = ep.engine.pedX;
    expect(x).not.toBeNull();
    ep.engine.bodies[1].x = bindInstruction(base, 1, "tile_b", true).tileXb;
    let done = false;
    for (let k = 0; k < C.holdSteps; k++) done = ep.tracker.update(ep.engine);
    expect(done).toBe(true);
  });
});

describe("Episode.nudge invariants (interactive, no Python twin)", () => {
  const wallLo = C.wallXLo, wallHi = C.wallXHi;

  async function f4(seed: string, o: number, g: "tile_a" | "tile_b" | "ped") {
    return new Episode(bindInstruction(await generateScene4(seed), o, g, true));
  }

  it("puts the target `offset` from its goal, zeroes velocity, resets the "
     + "clock and hold",
     async () => {
    const ep = await f4("webfix4/0", 0, "tile_a");
    const b = ep.engine.bodies[0];
    b.vx = 3; b.vz = -2;
    ep.engine.latchedIdx = 0;
    const x0 = b.x;
    const applied = ep.nudge(4.5);
    expect(applied).toBeCloseTo(b.x - x0, 12);
    // out of tolerance whichever side it started on
    expect(Math.abs(ep.status.dist)).toBeGreaterThan(C.tolSuccess);
    expect(b.vx).toBe(0);
    expect(b.vz).toBe(0);
    expect(ep.engine.latchedIdx).toBeNull();
    expect(ep.status.t).toBe(0);
    expect(ep.status.done).toBe(false);
    expect(b.z).toBe(restZ(b.shape));
    // hold restarted: needs a full holdSteps again
    expect(ep.tracker.update(ep.engine)).toBe(false);
  });

  it("stays inside the walls and clear of the other object", async () => {
    for (const seed of ["webfix4/0", "webfix4/1", "webfix4/2", "webfix4/3"]) {
      for (const dx of [-7, -4, 4, 7]) {
        const ep = await f4(seed, 0, "tile_a");
        const [t, o] = ep.engine.bodies;
        ep.nudge(dx);
        expect(t.x).toBeGreaterThanOrEqual(wallLo + t.half);
        expect(t.x).toBeLessThanOrEqual(wallHi - t.half);
        expect(Math.abs(t.x - o.x)).toBeGreaterThanOrEqual(t.half + o.half);
      }
    }
  });

  it("clamps at a wall", async () => {
    const ep = await f4("webfix4/0", 0, "tile_a");
    const b = ep.engine.bodies[0];
    ep.nudge(60);                           // far past the right wall
    expect(b.x).toBeLessThanOrEqual(wallHi - b.half);
    expect(b.x).toBeGreaterThan(wallHi - b.half - 1.5);
  });

  it("an object on the pedestal stays on top while over it, else drops "
     + "to ground rest height", async () => {
    const base = await recoveryScene4("webfix4r/1", 0, "ped");
    const s = bindInstruction(base, 0, "ped", true);
    const small = new Episode(s);
    const b = small.engine.bodies[0];
    const topZ = restZ(b.shape) + C.pedHeight;
    expect(b.z).toBe(topZ);
    b.x = s.pedX;                          // centred: a 1 u nudge stays on
    small.nudge(1);
    expect(b.z).toBe(topZ);
    expect(Math.abs(b.x - s.pedX)).toBeLessThan(C.pedHalfW + b.half);
    const big = new Episode(s);
    const bb = big.engine.bodies[0];
    const away = s.pedX < 32 ? 1 : -1;       // toward the open side
    bb.x = s.pedX + away * 4;
    big.nudge(away * 12);                    // off the footprint
    expect(bb.z).toBe(restZ(bb.shape));
    expect(Math.abs(bb.x - s.pedX)).toBeGreaterThanOrEqual(C.pedHalfW + bb.half);
  });

  it("never drops a ground object into the pedestal body", async () => {
    const base = await generateScene4("webfix4/0");
    const s = bindInstruction(base, 0, "tile_a", true);
    // approach the pedestal from its open side, nudging toward it
    const open = s.pedX < 32 ? 1 : -1;
    for (const mag of [5, 7]) {
      const ep = new Episode(s);
      const b = ep.engine.bodies[0];
      ep.nudge(-open * mag);                 // from the tile toward the pedestal
      expect(Math.abs(b.x - s.pedX)).toBeGreaterThanOrEqual(C.pedHalfW + b.half);
    }
    // nudging away from the pedestal leaves it clear of the body too
    const sq = new Episode(s);
    const sb = sq.engine.bodies[0];
    sq.nudge(open * 7);
    expect(Math.abs(sb.x - s.pedX)).toBeGreaterThanOrEqual(C.pedHalfW + sb.half);
  });
});
