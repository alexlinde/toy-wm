"""R7c Phase 3 descriptive: failed trained-row episodes in which a commanded delivery condition
(at goal within tol and settled, the tracker's per-step test) was true at some step and is false at
the last step = "delivered then disturbed". Run from repo root: python p3_disturbed.py <out.json>"""
import glob, json, sys
import numpy as np
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.eval.truth import make_tracker, Commanded2Tracker
from toy_wm.data.collect import any_scene_from_dict
ARMS = {"take": "p2b", "coh": "p3", "short": "p3", "cohshort": "p3"}
CENS = {"f4": "heldout_f4", "rec": "heldout_rec", "x2": "heldout_x2", "f4_both": "pert_f4_both"}
def ok_series(scene, pv):
    """per goal: list of per-step condition booleans"""
    tr = make_tracker(C, scene)
    if isinstance(tr, Commanded2Tracker):
        out = [[] for _ in tr.goals]
        for p in pv:
            tr.update(p)
            for k in range(len(tr.goals)): out[k].append(tr.goal_hold[k] > 0)
        return out
    out = []
    for p in pv:
        tr.update(p); out.append(tr.hold > 0)
    return [out]
res = {}
for a, root in ARMS.items():
    res[a] = {}
    for c, d in CENS.items():
        n_fail = n_dd = n_in = n_never = 0
        for s in (0, 1, 2):
            for p in sorted(glob.glob(f"runs/r7c/{root}/{a}_s{s}/{d}/*.npz")):
                z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"]))
                if m["success"] or "o1_tile_b" in m["band"]: continue
                n_fail += 1
                ser = ok_series(any_scene_from_dict(m["scene"]), z["priv_state"])
                dd = any(any(x) and not x[-1] for x in ser)
                if dd: n_dd += 1
                elif all(x[-1] for x in ser): n_in += 1
                else: n_never += 1
        res[a][c] = {"failed": n_fail, "delivered_then_disturbed": n_dd, "at_goal_at_end_hold_incomplete": n_in, "never_delivered": n_never}
        print(a.ljust(9), c.ljust(8), res[a][c])
json.dump(res, open(sys.argv[1], "w"), indent=1)
