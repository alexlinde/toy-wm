import { describe, expect, it } from "vitest";
import {
  KEY_STEP, SETTLE_CAP, Settle, TOUCH_SLOP, canvasToWorld, dragTo, hitTest,
} from "../lib/drag";
import {
  E, Engine, gripperSeparationAt, overlapsAt, placeBody, releaseLatch,
} from "../lib/engine";
import { World } from "../lib/episode";
import { restZ } from "../lib/scenes";
import { generateScene4 } from "../lib/scenes4";
import { seedPathFor } from "../app/tasks";

// Dragging is a page feature outside the lab contract: these test the
// web-only engine edits and lib/drag.ts. A normal step is untouched
// (tests/engine.test.ts and episode_f4.test.ts hold that).

/** a hand-built engine: block (half 3) at x = 15, ball (r 2.5) at x = 45,
 * pedestal at 30, gripper high up at x = 50 */
function eng(): Engine {
  return new Engine([["block", 3, 1, 15, E.groundZ + 3],
                     ["ball", 2.5, 1, 45, E.groundZ + 2.5]],
                    50, 50, 30);
}

const pedLeftEdge = (e: Engine, i: number) =>
  (e.pedX as number) - E.pedHalfW - e.bodies[i].half;

describe("hit testing against the real shape", () => {
  it("a block's corner is a hit, a ball's bounding-box corner is not", () => {
    const e = eng();
    const [blk, ball] = e.bodies;
    expect(hitTest(e, { x: blk.x + 2.9, z: blk.z + 2.9 }, 0)).toBe(0);
    expect(hitTest(e, { x: ball.x + 2.2, z: ball.z + 2.2 }, 0)).toBeNull();
    expect(hitTest(e, { x: ball.x + 2.2, z: ball.z }, 0)).toBe(1);
    expect(hitTest(e, { x: 30, z: 40 }, TOUCH_SLOP)).toBeNull();
  });

  it("touch slop reaches a little further", () => {
    const e = eng();
    const blk = e.bodies[0];
    const p = { x: blk.x + 3 + 1.2, z: blk.z };
    expect(hitTest(e, p, 0)).toBeNull();
    expect(hitTest(e, p, TOUCH_SLOP)).toBe(0);
  });

  it("when both qualify, the nearer centre wins", () => {
    const e = eng();
    placeBody(e, 1, 21.5, E.groundZ + 2.5);   // touching the block's right
    const mid = (e.bodies[0].x + 3 + e.bodies[1].x - 2.5) / 2;
    expect(hitTest(e, { x: mid - 0.3, z: E.groundZ + 2.5 }, 2)).toBe(0);
    expect(hitTest(e, { x: mid + 0.3, z: E.groundZ + 2.5 }, 2)).toBe(1);
  });

  it("canvas px -> world units (z up)", () => {
    expect(canvasToWorld(0, 0, 400, 400)).toEqual({ x: 0, z: 64 });
    expect(canvasToWorld(200, 300, 400, 400)).toEqual({ x: 32, z: 16 });
  });
});

describe("kinematic drag: never overlapping, sliding, clamped", () => {
  it("the gripper separation matches the engine's own", () => {
    const e = eng();
    placeBody(e, 0, 48, 44);
    for (const i of [0, 1]) {
      expect(gripperSeparationAt(e, i, e.bodies[i].x, e.bodies[i].z))
        .toBeCloseTo(e.separation(i), 12);
    }
  });

  it("stops at the pedestal's side and does not tunnel through it", () => {
    const e = eng();
    const p = dragTo(e, 0, { x: 45, z: E.groundZ + 3 });   // far side
    expect(p.x).toBeLessThanOrEqual(pedLeftEdge(e, 0));
    expect(p.x).toBeGreaterThan(pedLeftEdge(e, 0) - 0.6);
    expect(overlapsAt(e, 0, p.x, p.z)).toBe(false);
  });

  it("slides: pushed diagonally into the ground it still moves along x", () => {
    const e = eng();
    const p = dragTo(e, 0, { x: 8, z: 0 });
    expect(p.x).toBeCloseTo(8, 9);
    expect(p.z).toBe(E.groundZ + 3);
  });

  it("clamps to the walls and the top of the view", () => {
    const e = eng();
    const p = dragTo(e, 0, { x: -50, z: 200 });
    expect(p).toEqual({ x: E.wallXLo + 3, z: 64 - 3 });
  });

  it("up and over the pedestal onto its top is allowed", () => {
    const e = eng();
    dragTo(e, 0, { x: 15, z: 30 });
    const p = dragTo(e, 0, { x: 30, z: E.groundZ + E.pedHeight + 3 });
    expect(p.x).toBeCloseTo(30, 9);
    expect(p.z).toBeCloseTo(E.groundZ + E.pedHeight + 3, 9);
  });

  it("never overlaps anything over many random drags (and is at rest)",
     async () => {
    for (const seed of ["1", "2", "3", "35"]) {
      const w = new World(await generateScene4(seedPathFor(seed)));
      let r = Number(seed) * 7919 + 1;
      const rnd = () => ((r = (r * 48271) % 2147483647) / 2147483647);
      for (let k = 0; k < 300; k++) {
        const i = k % 2;
        const p = dragTo(w.engine, i, { x: rnd() * 70 - 3, z: rnd() * 70 - 3 });
        const b = w.engine.bodies[i];
        expect(overlapsAt(w.engine, i, p.x, p.z)).toBe(false);
        expect([b.x, b.z, b.vx, b.vz]).toEqual([p.x, p.z, 0, 0]);
      }
    }
  });

  it("keyboard steps are plain small drags", () => {
    const e = eng();
    const x0 = e.bodies[0].x;
    expect(dragTo(e, 0, { x: x0 + KEY_STEP, z: e.bodies[0].z }).x)
      .toBeCloseTo(x0 + KEY_STEP, 12);
  });
});

describe("after a drop", () => {
  it("a lifted object falls and the settle ends at rest, under the cap",
     async () => {
    const w = new World(await generateScene4(seedPathFor("35")));
    const b = w.engine.bodies[0];
    dragTo(w.engine, 0, { x: b.x, z: 40 });
    const s = new Settle();
    let done = false;
    while (!done) {
      w.step([0, 0, w.gripPrev ? 1 : 0]);
      done = s.stepped(w.engine);
    }
    expect(s.steps).toBeLessThan(SETTLE_CAP);
    expect(b.z).toBeCloseTo(restZ(b.shape), 6);
  });

  it("a carried object pulled out of the gripper drops, and a closed grip "
     + "takes it again only if it is left touching", async () => {
    const w = new World(await generateScene4(seedPathFor("35")));
    const e = w.engine;
    const b = e.bodies[0];
    // carry it: the gripper sits on top and closes (the engine's latch rule)
    e.effX = b.x;
    e.effZ = b.z + b.half + E.effectorRadius + 0.2;
    w.step([0, 0, 1]);
    expect(e.latchedIdx).toBe(0);
    for (let k = 0; k < 6; k++) w.step([0, 1, 1]);   // lift
    expect(b.z).toBeGreaterThan(restZ(b.shape) + 5);
    // pull it out sideways, far from the gripper; grip stays closed
    releaseLatch(e, 0);
    const away = b.x < (e.pedX as number) ? -15 : 15;
    dragTo(e, 0, { x: b.x + away, z: b.z });
    expect(Math.abs(e.bodies[0].x - (e.pedX as number)))
      .toBeGreaterThan(E.pedHalfW + b.half);
    expect(e.latchedIdx).toBeNull();
    const s = new Settle();
    while (!s.stepped(e)) w.step([0, 0, w.gripPrev ? 1 : 0]);
    expect(e.latchedIdx).toBeNull();
    expect(b.z).toBeCloseTo(restZ(b.shape), 6);
    // left touching the closed gripper instead: the normal rule takes it
    dragTo(e, 0, { x: e.effX, z: e.effZ - E.effectorRadius - b.half - 0.2 });
    expect(gripperSeparationAt(e, 0, b.x, b.z)).toBeLessThanOrEqual(E.latchGap);
    w.step([0, 0, w.gripPrev ? 1 : 0]);
    expect(e.latchedIdx).toBe(0);
  });
});
