import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Episode } from "../lib/episode";
import { C, restZ } from "../lib/scenes";
import {
  bindInstruction, bindInstructions2, generateScene4, recoveryScene4,
} from "../lib/scenes4";
import { sceneOf } from "./helpers";

const fx = JSON.parse(readFileSync("fixtures/engine_goldens.json", "utf8"));

function state(ep: Episode): number[] {
  const out = [ep.engine.effX, ep.engine.effZ];
  for (const b of ep.engine.bodies) out.push(b.x, b.z, b.vx, b.vz);
  return out;
}

function sameExact(got: number[], want: number[], where: string) {
  expect(got.length).toBe(want.length);
  for (let i = 0; i < want.length; i++) {
    if (got[i] !== want[i]) {
      throw new Error(`${where} idx=${i}: got ${got[i]} want ${want[i]}`);
    }
  }
}

/** Teacher episodes replayed through the TS Episode: its constructor
 * (scene twins + the pedestal spawn rule) must give the lab's initial
 * engine state, the engine must stay bit-exact, and the TS tracker must
 * fire on the same step as eval/truth.py make_tracker (incl. the
 * per-instruction completion steps of Commanded2Tracker). */
describe("episodes vs the lab (engine bit-exact + truth tracker)", () => {
  for (const name of Object.keys(fx)) {
    it(name, async () => {
      const g = fx[name];
      const ep = new Episode(await sceneOf(g.scene));
      expect(ep.maxSteps).toBe(g.truth.t_max);
      sameExact(state(ep), g.checks["0"], `${name} t=0`);
      let tSuccess = -1;
      for (let t = 0; t < g.inputs.length; t++) {
        const [dxU, dzU, grip] = g.inputs[t];
        ep.engine.controlStep(dxU, dzU, grip === 1);
        const done = ep.tracker.update(ep.engine);
        const key = String(t + 1);
        if (g.checks[key]) sameExact(state(ep), g.checks[key], `${name} t=${key}`);
        if (g.truth.dists[key]) {
          const d = ep.tracker.dists(ep.engine);
          for (let k = 0; k < d.length; k++) {
            expect(Math.abs(d[k] - g.truth.dists[key][k])).toBeLessThan(1e-12);
          }
        }
        if (done) { tSuccess = t; break; }
      }
      expect(tSuccess).toBe(g.truth.t_success);
      if (g.truth.stage_done_t) {
        expect(ep.tracker.stageDoneT).toEqual(g.truth.stage_done_t);
      }
    });
  }

  it("covers placing, carrying, near-miss starts and two instructions", () => {
    const names = Object.keys(fx);
    expect(names.filter((n) => fx[n].scene.pairs.length === 2).length)
      .toBeGreaterThanOrEqual(2);
    expect(names.some((n) => fx[n].scene.near_miss
      && fx[n].scene.pairs[0][1] === "ped")).toBe(true);
    expect(names.some((n) => fx[n].inputs.some((a: number[]) => a[2] === 1)))
      .toBe(true);
  });

  it("a near-miss start on the pedestal rests on its top", async () => {
    const n = Object.keys(fx).find((k) => fx[k].scene.near_miss
      && fx[k].scene.pairs[0][1] === "ped") as string;
    const ep = new Episode(await sceneOf(fx[n].scene));
    const b = ep.engine.bodies[fx[n].scene.pairs[0][0]];
    expect(b.z).toBe(restZ(b.shape) + C.pedHeight);
  });
});

describe("two instructions: tracker semantics", () => {
  it("needs both at once; the first done alone is not success", async () => {
    const s = bindInstructions2(await generateScene4("webfix4x2/0"),
                                [[0, "tile_a"], [1, "tile_b"]]);
    const ep = new Episode(s);
    expect(ep.maxSteps).toBe(C.tMaxTwoStage);
    expect(ep.instr).toEqual([0, 0, 1, 1]);
    ep.engine.bodies[0].x = s.tileXa;
    let done = false;
    for (let k = 0; k < C.holdSteps + 5; k++) done = ep.tracker.update(ep.engine);
    expect(done).toBe(false);
    expect(ep.tracker.stageDoneT[0]).toBe(C.holdSteps - 1);
    expect(ep.tracker.stageDoneT[1]).toBe(-1);
    ep.engine.bodies[1].x = s.tileXb;
    for (let k = 0; k < C.holdSteps; k++) done = ep.tracker.update(ep.engine);
    expect(done).toBe(true);
  });
});

describe("F4 success scoring (truth.py make_tracker contract)", () => {
  it("tile goal: on the ground within tolerance, held and settled", async () => {
    const base = await generateScene4("webfix4/0");
    const s = bindInstruction(base, 0, "tile_a");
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
    const s = bindInstruction(base, 0, "ped");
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
    const ep = new Episode(bindInstruction(base, 1, "tile_b"));
    const x = ep.engine.pedX;
    expect(x).not.toBeNull();
    ep.engine.bodies[1].x = bindInstruction(base, 1, "tile_b").tileXb;
    let done = false;
    for (let k = 0; k < C.holdSteps; k++) done = ep.tracker.update(ep.engine);
    expect(done).toBe(true);
  });
});

describe("Episode.nudge invariants (interactive, no Python twin)", () => {
  const wallLo = C.wallXLo, wallHi = C.wallXHi;

  async function f4(seed: string, o: number, g: "tile_a" | "tile_b" | "ped") {
    return new Episode(bindInstruction(await generateScene4(seed), o, g));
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
    const s = bindInstruction(base, 0, "ped");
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
    const s = bindInstruction(base, 0, "tile_a");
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
