"""The one-time world-v2 sweep (R3 design §1). Re-pins the v2 engine
constants. Writes research/artifacts/r3_sweep_v2.json; the chosen cell is
pinned into constants.py by hand as an R3 amendment.

Selection rule (fixed in advance): among cells passing P1-P4 + P6 + P7,
take the highest combined P5 teacher success (push + push2 + pick);
ties -> fewer substeps, then LOWER v_max_object (stronger anti-launch).
"""

import argparse
import dataclasses
import json
import os
import time

import numpy as np

from toy_wm.data.rollout import rollout
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import PushTeacher
from toy_wm.teachers.push2 import Push2Teacher
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.probes import _probe_scene, run_all
from toy_wm.world.scenes import BANDS, ObjectSpec, generate_scene, rest_z
from toy_wm.world.scenes2 import BANDS2, generate_scene2
from toy_wm.world.scenes3 import BANDS3, generate_scene3
from toy_wm.world.world import World

GRID = {
    "substeps": [8, 12],
    "mu_block_ground": [0.18, 0.24, 0.30],
    "ball_roll_decay_sub": [0.86, 0.889, 0.92],
    "v_max_object": [20.0, 24.0, 28.0],
}


def probe_launch_cap(c) -> tuple:
    """P6: a full-speed diagonal descent onto a ball's edge must not send
    it further than a bounded shove (the wedge-launch killer)."""
    scene = _probe_scene((ObjectSpec("ball", 0, 30.0),), c, 36.0, 24.0)
    world = World(scene, c)
    for _ in range(12):
        world.step(np.array([-0.6, -1.0, 0.0], dtype=np.float32))
    b = world.engine.bodies[0]
    x_contact_end = b.x
    for _ in range(45):
        world.step(np.zeros(3, dtype=np.float32))
    coast = abs(b.x - x_contact_end)
    ok = coast <= 8.0
    return ok, {"coast_after_contact": round(coast, 2)}


def probe_pedestal(c) -> tuple:
    """P7: an object released on the pedestal rests; a pushed object does
    not mount it from the side."""
    from toy_wm.world.scenes3 import Scene3Spec
    sc = Scene3Spec(scene_id="p7", seed_path="p7",
                    objects=(ObjectSpec("block", 0, 20.0),), target_idx=0,
                    ped_x=40.0, band="A", eff_x0=10.0, eff_z0=30.0)
    world = World(sc, c)
    b = world.engine.bodies[0]
    # drop onto the pedestal top
    b.x = 40.0
    b.z = c.ground_z + c.ped_height + 10.0
    for _ in range(30):
        world.step(np.zeros(3, dtype=np.float32))
    top_rest = c.ground_z + c.ped_height + c.block_half
    rests = abs(b.z - top_rest) < 0.6 and abs(b.x - 40.0) < 1.0
    # side push cannot mount
    b.x = 30.0
    b.z = rest_z("block", c)
    b.vx = 0.0
    b.vz = 0.0
    world.engine.eff_x = 22.0
    world.engine.eff_z = c.ground_z + 4.0
    for _ in range(20):
        world.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    mounted = b.z > rest_z("block", c) + 1.0
    ok = rests and not mounted
    return ok, {"rests": rests, "mounted": mounted}


def p5_teachers(c) -> dict:
    total = succ = 0
    detail = {}
    for fam, bands, gen, mk in (
        ("push", BANDS, generate_scene, lambda sp: PushTeacher(c)),
        ("push2", BANDS2, generate_scene2,
         lambda sp: Push2Teacher(c, "color", sp)),
        ("pick", BANDS3, generate_scene3, lambda sp: PickPlaceTeacher(c, c.ground_z + c.ped_height)),
    ):
        s_f = n_f = 0
        for band in sorted(bands):
            for i in range(8):
                sp = f"sweepv2/{fam}/{band}/{i}"
                scene = gen(sp, band, c)
                res = rollout(scene, mk(sp), c, 0.0, sp, False)
                n_f += 1
                s_f += int(res.success)
        detail[fam] = f"{s_f}/{n_f}"
        total += n_f
        succ += s_f
    return {"rate": succ / total, "successes": succ, "total": total,
            "detail": detail}


def main():
    p = argparse.ArgumentParser(description="world v2 sweep")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cells = []
    t0 = time.time()
    for ss in GRID["substeps"]:
        for mu in GRID["mu_block_ground"]:
            for rd in GRID["ball_roll_decay_sub"]:
                for vm in GRID["v_max_object"]:
                    c = dataclasses.replace(
                        CONSTANTS, substeps=ss, mu_block_ground=mu,
                        ball_roll_decay_sub=rd, v_max_object=vm)
                    probes = run_all(c)
                    ok6, d6 = probe_launch_cap(c)
                    ok7, d7 = probe_pedestal(c)
                    cell = {"substeps": ss, "mu_block_ground": mu,
                            "ball_roll_decay_sub": rd, "v_max_object": vm,
                            "probes": probes, "P6": {"pass": ok6, **d6},
                            "P7": {"pass": ok7, **d7}}
                    if probes["all_pass"] and ok6 and ok7:
                        cell["P5"] = p5_teachers(c)
                    cells.append(cell)
    eligible = [x for x in cells if "P5" in x]
    chosen = sorted(eligible, key=lambda x: (-x["P5"]["rate"], x["substeps"],
                                             x["v_max_object"]))[0] \
        if eligible else None
    out = {"grid": GRID, "selection_rule":
           "max P5 among P1-P7 passers; ties -> fewer substeps, lower v_max",
           "cells": cells, "chosen": chosen,
           "wall_clock_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    if chosen:
        print("CHOSEN:", {k: chosen[k] for k in
                          ("substeps", "mu_block_ground",
                           "ball_roll_decay_sub", "v_max_object")},
              chosen["P5"])
    else:
        print("NO CELL PASSED")


if __name__ == "__main__":
    main()
