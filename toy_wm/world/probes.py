"""Physics probes P1-P4 (design §3): shared by the one-time sweep and the
test suite. Each probe returns (pass, details)."""

import numpy as np

from toy_wm.world.constants import PhysicsConstants
from dataclasses import dataclass

from toy_wm.world.scenes import ObjectSpec, rest_z
from toy_wm.world.world import World

ZERO = np.zeros(3, dtype=np.float32)


@dataclass(frozen=True)
class ProbeScene:
    """The minimal scene World needs: bodies, start pose, one goal."""
    objects: tuple
    eff_x0: float
    eff_z0: float
    goals: tuple


def _probe_scene(objects: tuple, c: PhysicsConstants, eff_x0: float,
                 eff_z0: float) -> ProbeScene:
    return ProbeScene(objects=objects, eff_x0=eff_x0, eff_z0=eff_z0,
                      goals=((0, 48.0),))


def _run_ctrl_seconds(world: World, seconds: float, action: np.ndarray) -> int:
    n = int(round(seconds / world.c.control_dt()))
    for _ in range(n):
        world.step(action)
    return n


def _obj_speeds(world: World) -> list:
    return [float(np.hypot(b.vx, b.vz)) for b in world.engine.bodies]


def probe_settle(c: PhysicsConstants) -> tuple:
    """P1: bodies dropped from z=30 settle within 1.5 s and stay at rest."""
    scene = _probe_scene((ObjectSpec("ball", 0, 20.0), ObjectSpec("block", 1, 44.0)),
                         c, 32.0, 40.0)
    world = World(scene, c)
    for b in world.engine.bodies:
        b.z = 30.0
    _run_ctrl_seconds(world, 1.5, ZERO)
    settled = all(v < 0.05 for v in _obj_speeds(world))
    pos0 = [(b.x, b.z) for b in world.engine.bodies]
    max_v = 0.0
    for _ in range(int(round(0.5 / c.control_dt()))):
        world.step(ZERO)
        max_v = max(max_v, *_obj_speeds(world))
    drift = max(float(np.hypot(b.x - p[0], b.z - p[1]))
                for b, p in zip(world.engine.bodies, pos0))
    ok = settled and max_v < 0.05 and drift < 0.1
    return ok, {"settled": settled, "rest_max_v": round(max_v, 4),
                "drift": round(drift, 4)}


def probe_tunneling(c: PhysicsConstants) -> tuple:
    """P2: max-speed effector never tunnels through an object; a fast-dropped
    ball never tunnels through the ground."""
    results = {}
    ok = True
    for shape in ("ball", "block"):
        scene = _probe_scene((ObjectSpec(shape, 0, 32.0),), c, 10.0,
                             c.ground_z + 4.0)
        world = World(scene, c)
        min_sep = 0.0
        for _ in range(15):
            world.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
            min_sep = min(min_sep, world._separation(0))
        passed_through = world.engine.bodies[0].x < world.engine.eff_x
        results[shape] = {"min_sep": round(min_sep, 3),
                          "passed_through": passed_through}
        ok = ok and (min_sep > -1.0) and not passed_through

    scene = _probe_scene((ObjectSpec("ball", 0, 32.0),), c, 10.0, 40.0)
    world = World(scene, c)
    world.engine.bodies[0].z = 60.0
    _run_ctrl_seconds(world, 2.0, ZERO)
    zb = float(world.engine.bodies[0].z)
    ground_ok = abs(zb - rest_z("ball", c)) < 1.0
    results["ball_drop_z"] = round(zb, 3)
    return ok and ground_ok, results


def probe_push(c: PhysicsConstants) -> tuple:
    """P3: pushes are controllable at the teacher's push cap — monotone
    advance under push; bounded coast after stop (block < 2 u, ball < 6 u);
    both come to rest."""
    from toy_wm.teachers.push import PUSH_CAP
    results = {}
    ok = True
    push_cmd = np.array([PUSH_CAP / c.max_step, 0.0, 0.0], dtype=np.float32)
    for shape, coast_lim in (("block", 2.0), ("ball", 6.0)):
        scene = _probe_scene((ObjectSpec(shape, 0, 32.0),), c,
                             32.0 - (4.0 + c.effector_radius + 1.0),
                             c.ground_z + 4.0)
        world = World(scene, c)
        xs = [float(world.engine.bodies[0].x)]
        for _ in range(15):
            world.step(push_cmd)
            xs.append(float(world.engine.bodies[0].x))
        monotone = all(b >= a - 0.05 for a, b in zip(xs, xs[1:]))
        x_stop = xs[-1]
        for _ in range(45):  # 3 s: the ball's exponential settle needs ~2.7 s
            world.step(ZERO)
        coast = float(world.engine.bodies[0].x) - x_stop
        at_rest = _obj_speeds(world)[0] < 0.1
        moved = x_stop - xs[0] > 2.0
        results[shape] = {"moved": round(x_stop - xs[0], 3),
                          "monotone": monotone, "coast": round(coast, 3),
                          "at_rest": at_rest}
        ok = ok and monotone and moved and coast < coast_lim and at_rest
    return ok, results


def probe_latch(c: PhysicsConstants) -> tuple:
    """P4: grip latch attaches, carries, releases; object settles."""
    scene = _probe_scene((ObjectSpec("ball", 0, 32.0),), c,
                         32.0 - (4.0 + c.effector_radius + 1.0),
                         c.ground_z + 4.0)
    world = World(scene, c)
    for _ in range(3):
        world.step(np.array([1.0, 0.0, 1.0], dtype=np.float32))
    latched = world.latched_idx == 0
    for _ in range(10):
        world.step(np.array([0.0, 1.0, 1.0], dtype=np.float32))
    z_carry = float(world.engine.bodies[0].z)
    lifted = z_carry > rest_z("ball", c) + 5.0
    for _ in range(10):
        world.step(np.array([1.0, 0.0, 1.0], dtype=np.float32))
    still_latched = world.latched_idx == 0
    world.step(ZERO)  # grip released
    released = world.latched_idx is None
    _run_ctrl_seconds(world, 1.0, ZERO)
    settled = abs(float(world.engine.bodies[0].z) - rest_z("ball", c)) < 1.0
    ok = latched and lifted and still_latched and released and settled
    return ok, {"latched": latched, "z_carry": round(z_carry, 2),
                "lifted": lifted, "released": released, "settled": settled}


def run_all(c: PhysicsConstants) -> dict:
    out = {}
    for name, fn in (("P1_settle", probe_settle), ("P2_tunneling", probe_tunneling),
                     ("P3_push", probe_push), ("P4_latch", probe_latch)):
        ok, details = fn(c)
        out[name] = {"pass": ok, **details}
    out["all_pass"] = all(out[k]["pass"] for k in
                          ("P1_settle", "P2_tunneling", "P3_push", "P4_latch"))
    return out
