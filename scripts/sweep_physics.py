"""The one-time R0 physics sweep (design §3). Writes
research/artifacts/r0_sweep.json; the selected cell is pinned into
toy_wm/world/constants.py by hand as design amendment #1.

Selection rule (fixed in advance): among cells passing P1-P4, take the
highest P5 teacher success; ties -> fewer substeps, then smaller max_step.
"""

import argparse
import dataclasses
import json
import os
import time

from toy_wm.data.rollout import rollout
from toy_wm.teachers.push import PushTeacher
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.probes import run_all
from toy_wm.world.scenes import BANDS, generate_scene

GRID = {
    "substeps": [4, 8, 12],
    "max_step": [1.5, 2.0, 2.5],
    "friction_object": [0.4, 0.7, 1.0],
    "ball_angular_damping": [0.95, 0.99],
}


def p5_teacher(c) -> dict:
    n_per_band = 20
    successes = 0
    total = 0
    per_band = {}
    for band in sorted(BANDS):
        s_band = 0
        for i in range(n_per_band):
            scene = generate_scene(f"sweep/p5/{band}/{i}", band, c)
            res = rollout(scene, PushTeacher(c), c, 0.0, scene.seed_path, False)
            s_band += int(res.success)
        per_band[band] = s_band
        successes += s_band
        total += n_per_band
    return {"rate": successes / total, "successes": successes, "total": total,
            "per_band": per_band}


def main():
    p = argparse.ArgumentParser(description="R0 one-time physics sweep")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    cells = []
    t0 = time.time()
    for ss in GRID["substeps"]:
        for ms in GRID["max_step"]:
            for fo in GRID["friction_object"]:
                for ad in GRID["ball_angular_damping"]:
                    c = dataclasses.replace(
                        CONSTANTS, substeps=ss, max_step=ms,
                        friction_object=fo, ball_angular_damping=ad)
                    probes = run_all(c)
                    cell = {"substeps": ss, "max_step": ms,
                            "friction_object": fo, "ball_angular_damping": ad,
                            "probes": probes}
                    if probes["all_pass"]:
                        cell["P5_teacher"] = p5_teacher(c)
                    cells.append(cell)
                    tag = (f"ss={ss} ms={ms} fo={fo} ad={ad}: "
                           f"P1-P4={'PASS' if probes['all_pass'] else 'fail'}")
                    if "P5_teacher" in cell:
                        tag += f" P5={cell['P5_teacher']['rate']:.3f}"
                    print(tag, flush=True)

    eligible = [c_ for c_ in cells if c_["probes"]["all_pass"]]
    chosen = None
    if eligible:
        chosen = sorted(
            eligible,
            key=lambda c_: (-c_["P5_teacher"]["rate"], c_["substeps"],
                            c_["max_step"]),
        )[0]

    out = {
        "grid": GRID,
        "selection_rule": "max P5 rate among P1-P4 passers; ties -> fewer "
                          "substeps, then smaller max_step",
        "base_constants_note": "non-swept fields taken from constants.py at "
                               "sweep time",
        "cells": cells,
        "chosen": chosen,
        "wall_clock_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    if chosen:
        print("\nCHOSEN:", {k: chosen[k] for k in
                            ("substeps", "max_step", "friction_object",
                             "ball_angular_damping")},
              "P5", chosen["P5_teacher"])
    else:
        print("\nNO CELL PASSED P1-P4")


if __name__ == "__main__":
    main()
