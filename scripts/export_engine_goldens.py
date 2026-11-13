"""Bit-exact engine goldens (R3 design §1): teacher episodes per family
+ a drop scenario, recorded at the ENGINE interface (exact doubles for
control inputs and state checkpoints). JSON round-trips doubles exactly
in both languages; the TS test asserts strict equality.
"""

import argparse
import json

import numpy as np

from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import STOP_FRAC_V1, PushTeacher
from toy_wm.teachers.push2 import REOPEN_FRAC_V1, Push2Teacher
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import generate_scene, object_half_width, rest_z
from toy_wm.world.scenes2 import generate_scene2
from toy_wm.world.scenes3 import generate_scene3
from toy_wm.world.world import World


def engine_spec(scene, c):
    objs = []
    for spec in scene.objects:
        half = object_half_width(spec.shape, c)
        mass = c.ball_mass if spec.shape == "ball" else c.block_mass
        objs.append([spec.shape, half, mass, spec.x0, rest_z(spec.shape, c)])
    return {"objects": objs, "eff_x0": scene.eff_x0, "eff_z0": scene.eff_z0,
            "ped_x": getattr(scene, "ped_x", None)}


def engine_state(world):
    e = world.engine
    out = [e.eff_x, e.eff_z]
    for b in e.bodies:
        out.extend([b.x, b.z, b.vx, b.vz])
    return out


def run_scenario(scene, policy, c, t_max):
    world = World(scene, c)
    inputs, checks = [], {}
    checks["0"] = engine_state(world)
    for t in range(t_max):
        out = policy.act(world.observable_state())
        a = out[0]
        dx_u = float(np.clip(a[0], -1.0, 1.0)) * c.max_step
        dz_u = float(np.clip(a[1], -1.0, 1.0)) * c.max_step
        grip = bool(a[2] > 0.5)
        inputs.append([dx_u, dz_u, 1 if grip else 0])
        world.step(a)
        if (t + 1) % 10 == 0 or t == t_max - 1:
            checks[str(t + 1)] = engine_state(world)
    return {"spec": engine_spec(scene, c), "inputs": inputs, "checks": checks}


def main():
    p = argparse.ArgumentParser(description="export bit-exact engine goldens")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    c = CONSTANTS
    rows = {}
    s1 = generate_scene("golden/push/B/0", "B", c)
    rows["push"] = run_scenario(s1, PushTeacher(c, STOP_FRAC_V1), c, 100)
    s2 = generate_scene2("golden/push2/B/0", "B", c)
    rows["push2"] = run_scenario(s2, Push2Teacher(c, "color", s2.seed_path,
                                           STOP_FRAC_V1, REOPEN_FRAC_V1),
                                 c, 160)
    s3 = generate_scene3("golden/pick/B/0", "B", c)
    rows["pick"] = run_scenario(s3, PickPlaceTeacher(c, c.ground_z + c.ped_height), c, 120)
    with open(a.out, "w") as f:
        json.dump(rows, f)
    print(f"goldens -> {a.out}",
          {k: len(v["inputs"]) for k, v in rows.items()})


if __name__ == "__main__":
    main()
