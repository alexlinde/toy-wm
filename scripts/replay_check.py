"""Replay every recorded episode's actions through the CURRENT engine and
compare the recorded privileged state at every step (exact, float32).

Reproduction recipe (rollout.py / collect.py): World(scene) -> optional
start arrangement (re-applied, its still steps run on the current engine)
-> per recorded step: shake impulses (recorded schedule), then the
EXECUTED action (exec_actions under a perturbation, else actions).
Takeover episodes record only the takeover segment (the driver's steps
before takeover_t, a checkpoint policy, are not recorded and do not
reproduce off its GPU): the engine is restarted from the recorded step-0
state (float32; grip and latch from proprio) and the recorded actions are
stepped. That proves the segment only, not the driver's part.
priv_state is read here as evaluation truth only.
"""

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np



def replay_one(path: str, tol: float) -> dict:
    """{"id", "first_diff": step or None} or {"id", "error": str}."""
    from toy_wm.data.collect import CONSTANTS, any_scene_from_dict
    from toy_wm.data.rollout import (ArrangeSpec, _apply_shake,
                                     apply_arrangement)
    from toy_wm.data.schema import read_episode
    from toy_wm.world.world import World
    ep_id = os.path.basename(path)[:-4]
    try:
        arrays, meta = read_episode(path)
        scene = any_scene_from_dict(meta["scene"])
        priv = arrays["priv_state"]
        acts = arrays["exec_actions"] if "exec_actions" in arrays \
            else arrays["actions"]
    except Exception as e:  # unreadable episode or scene
        return {"id": ep_id, "error": f"{type(e).__name__}: {e}"}
    world = World(scene, CONSTANTS)
    shake = None
    if "takeover_t" in meta:
        # the driver segment is not recorded and its checkpoint policy does
        # not reproduce off the GPU it ran on: restart the engine from the
        # recorded step-0 state (float32 positions/velocities, grip and
        # latch from proprio) and replay the recorded actions from there
        eng = world.engine
        eng.eff_x, eng.eff_z = float(priv[0][0]), float(priv[0][1])
        for i, bd in enumerate(eng.bodies):
            o = 2 + 5 * i
            bd.x, bd.z = float(priv[0][o]), float(priv[0][o + 1])
            bd.vx, bd.vz = float(priv[0][o + 3]), float(priv[0][o + 4])
        world.grip_cmd_prev = float(arrays["proprio"][0][2])
        if arrays["proprio"][0][3] > 0.5:
            best = min(range(len(eng.bodies)), key=eng.separation)
            eng.latched_idx = best
            eng.latch_dx = eng.bodies[best].x - eng.eff_x
            eng.latch_dz = eng.bodies[best].z - eng.eff_z
    else:
        if "arrange" in meta:
            apply_arrangement(world, scene, CONSTANTS,
                              ArrangeSpec(meta["arrange"]["kind"]),
                              scene.seed_path)
        if "shake" in meta:
            shake = meta["shake"]["schedule"]
    seg = "takeover_t" in meta
    if not seg and not np.array_equal(
            world.priv_state().astype(np.float32), priv[0]):
        return {"id": ep_id, "first_diff": 0, "max_dev": None}
    worst = 0.0
    for t in range(len(acts)):
        if shake is not None:
            _apply_shake(world, shake, t)
        world.step(acts[t])
        now = world.priv_state().astype(np.float32)
        if seg:
            # restarted from float32 state: exactness is impossible, so a
            # step differs when any entry is off by more than `tol`
            dev = float(np.abs(now - priv[t + 1]).max())
            worst = max(worst, dev)
            if dev > tol:
                return {"id": ep_id, "first_diff": t + 1, "max_dev": dev}
        elif not np.array_equal(now, priv[t + 1]):
            return {"id": ep_id, "first_diff": t + 1, "max_dev": None}
    return {"id": ep_id, "first_diff": None, "max_dev": worst if seg else 0.0}


def _worker(args: tuple) -> dict:
    return replay_one(*args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", required=True, help="dir[,dir...]")
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--takeover-tol", type=float, required=True,
                   help="takeover segments restart from float32 state: a "
                        "step differs above this max-abs deviation (u)")
    p.add_argument("--v5-report", required=True,
                   help="a report written with --physics v5 on the same "
                        "sets, or 'none': a differing episode that also "
                        "differs there is 'unverifiable' (the restart "
                        "from float32 state could not reproduce it even "
                        "under v5), not counted as differing")
    p.add_argument("--physics", required=True, choices=["current", "v5"],
                   help="v5 = checker self-test: disable the world-v6 "
                        "contact (monkeypatch, tree untouched)")
    a = p.parse_args()
    if a.physics == "v5":
        from toy_wm.world.engine import Engine
        Engine._ball_over_block = staticmethod(lambda x, y: False)
    base = None
    if a.v5_report != "none":
        with open(a.v5_report) as f:
            base = json.load(f)["sets"]
    report = {"physics": a.physics, "sets": {}}
    for d in a.src.split(","):
        files = sorted(glob.glob(os.path.join(d, "*.npz")))
        if not files:
            raise FileNotFoundError(f"no episodes in {d}")
        t0 = time.time()
        with Pool(a.workers) as pool:
            res = pool.map(_worker, [(f, a.takeover_tol) for f in files],
                           chunksize=4)
        same = [r for r in res if r.get("first_diff", 1) is None
                and "error" not in r]
        diff = [{"id": r["id"], "first_step": r["first_diff"], "max_dev": r["max_dev"]} for r in res
                if "error" not in r and r["first_diff"] is not None]
        unver = []
        if base is not None:
            v5bad = {x["id"] for x in base[d]["differing"]}
            unver = [x for x in diff if x["id"] in v5bad]
            diff = [x for x in diff if x["id"] not in v5bad]
        bad = [{"id": r["id"], "error": r["error"]} for r in res
               if "error" in r]
        report["sets"][d] = {"episodes": len(files), "identical": len(same),
                             "max_dev_over_identical": max(
                                 [r["max_dev"] for r in same] or [0.0]),
                             "differing": diff,
                             "unverifiable_under_v5": unver, "unreadable": bad}
        print(f"{d}: {len(files)} episodes, {len(same)} identical, "
              f"{len(diff)} differing, {len(unver)} unverifiable, "
              f"{len(bad)} unreadable "
              f"({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
