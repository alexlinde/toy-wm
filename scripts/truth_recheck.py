"""Re-score recorded episodes with the CURRENT truth trackers (R9 design
#45): which already-collected sets does a truth change touch?

For every episode (<id>.npz) of each --src directory: build the tracker
the rollout would build for the episode's scene (make_tracker), feed it
the RECORDED post-step privileged states in recording order (priv_state
[1:], exactly what rollout._run_steps feeds: the tracker is created after
any start arrangement and never sees the start state; a takeover segment's
tracker starts fresh at the segment's first recorded state, which is what
is recorded), and compare the first step it fires with the recorded
outcome (success / t_success). Reading priv_state here is evaluation use.

  unchanged   recorded success at t_s and the tracker first fires at t_s,
              or recorded no success and the tracker never fires
  changed     anything else (ids listed)
  not checkable  task-free play episodes (play:v1 never terminates on
              the tracker; there is no outcome to compare)
"""

import argparse
import glob
import json
import os

import numpy as np

from toy_wm.data.collect import any_scene_from_dict
from toy_wm.eval.truth import make_tracker
from toy_wm.world.constants import CONSTANTS


def first_fire(scene, priv: np.ndarray) -> int:
    """Index t of the first post-step state priv[t + 1] at which the
    current tracker fires; -1 if never."""
    tr = make_tracker(CONSTANTS, scene)
    for t in range(priv.shape[0] - 1):
        if tr.update(priv[t + 1]):
            return t
    return -1


def recheck_dir(d: str) -> dict:
    paths = sorted(glob.glob(os.path.join(d, "*.npz")))
    if not paths:
        raise SystemExit(f"{d}: no episodes")
    out = {"episodes": len(paths), "unchanged": 0, "changed": [],
           "not_checkable": []}
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            priv = z["priv_state"]
        ep = os.path.basename(p)[:-4]
        if meta["policy_id"].startswith("play:"):
            out["not_checkable"].append(
                {"id": ep, "reason": "task-free play episode"})
            continue
        scene = any_scene_from_dict(meta["scene"])
        t_new = first_fire(scene, priv)
        t_rec = meta["t_success"] if meta["success"] else -1
        if t_new == t_rec:
            out["unchanged"] += 1
        else:
            out["changed"].append({"id": ep, "band": meta["band"],
                                   "recorded_t_success": t_rec,
                                   "current_t_success": t_new})
    out["n_changed"] = len(out["changed"])
    out["n_not_checkable"] = len(out["not_checkable"])
    return out


def main():
    p = argparse.ArgumentParser(description="re-score recorded episodes "
                                "with the current truth trackers")
    p.add_argument("--src", required=True,
                   help="comma list of episode directories")
    p.add_argument("--out", required=True, help="report JSON path")
    a = p.parse_args()
    report = {}
    for d in a.src.split(","):
        r = recheck_dir(d)
        report[d] = r
        print(f"{d}: {r['episodes']} episodes, {r['unchanged']} unchanged, "
              f"{r['n_changed']} changed, {r['n_not_checkable']} not "
              "checkable")
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
