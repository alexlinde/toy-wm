"""Engine golden vectors for the world-v6 ball-over-block branch
(web/fixtures/engine_v6_goldens.json). Same row format as
engine_goldens.json minus the scene: construction spec, per-step control
inputs, engine state (exact doubles) at checkpoints. Run from the repo
root: uv run python web/scripts/export_engine_v6_goldens.py"""
import json
import os

from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.engine import Engine

OUT = os.path.join(os.path.dirname(__file__), "..", "fixtures",
                   "engine_v6_goldens.json")
STEPS = 150
BLOCK = ["block", 4.0, 1.4, 20.0, 10.0]


def state(e):
    out = [e.eff_x, e.eff_z]
    for b in e.bodies:
        out.extend([b.x, b.z, b.vx, b.vz])
    return out


def run(objects, eff, inputs):
    e = Engine(C, [list(o) for o in objects], eff[0], eff[1], 49.5)
    checks = {"0": state(e)}
    for t, (dx, dz, g) in enumerate(inputs):
        e.control_step(dx, dz, bool(g))
        if (t + 1) % 10 == 0 or t + 1 == len(inputs):
            checks[str(t + 1)] = state(e)
    return {"spec": {"objects": [list(o) for o in objects],
                     "eff_x0": eff[0], "eff_z0": eff[1], "ped_x": 49.5},
            "inputs": [list(i) for i in inputs], "checks": checks}


def main():
    rows = {}
    idle = [[0.0, 0.0, 0]] * STEPS
    for off in (0.0, 2.0, 3.9, 5.0, -3.9, -5.0):
        ball = ["ball", 4.0, 1.0, 20.0 + off, 30.0]
        rows[f"v6_drop_{off}"] = run([ball, BLOCK], (5.5, 9.5), idle)
        # object order swapped: the ball is body 0, block body 1 above;
        # here the block comes first so the pair normal flips
        rows[f"v6_drop_blockfirst_{off}"] = run([BLOCK, ball], (5.5, 9.5),
                                                idle)
    # carried and released onto the block: the gripper sits just above
    # the ball (latches on it), lifts it, carries it over the block and
    # lets go; the gripper then climbs clear. The corner case releases
    # the ball 4.5 u off the block's centre line.
    ball = ["ball", 4.0, 1.0, 40.0, 10.0]
    r = C.effector_radius + 4.0
    for name, moves in (
            ("v6_carry_release", [[-2.5, 0.0, 1]] * 8),
            ("v6_carry_release_corner",
             [[-2.5, 0.0, 1]] * 6 + [[-0.5, 0.0, 1]])):
        ins = [[0.0, 0.0, 1]] * 3 + [[0.0, 2.5, 1]] * 8 + moves
        ins += [[0.0, 0.0, 1]] * 6   # hold still so the carry's speed dies
        ins += [[0.0, 2.5, 0]] * 4
        ins += [[0.0, 0.0, 0]] * (STEPS - len(ins))
        rows[name] = run([BLOCK, ball], (40.0, 10.0 + r), ins)
    with open(OUT, "w") as f:
        json.dump(rows, f)
    for k, v in rows.items():
        b = v["checks"][str(STEPS)]
        print(k, [round(x, 3) for x in b[2:]])


main()
