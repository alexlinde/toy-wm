"""Re-score TAKE's failed trained episodes under the coarse finish rule (|x - goal| <= 5 u, settled; pedestal: also on top),
applied to the last 10 steps (the hold), per census."""
import glob, json, sys
import numpy as np
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.eval.truth import make_tracker, Commanded2Tracker, target_slice
from toy_wm.data.collect import any_scene_from_dict
TOL = float(sys.argv[1])
def ok_end(scene, pv):
    tr = make_tracker(C, scene)
    if isinstance(tr, Commanded2Tracker): prs = [(t, gx, mz) for (t, gx), mz in zip(tr.goals, tr.min_zs)]
    else: prs = [(scene.target_idx, tr.goal_x, getattr(tr, "min_z", None))]
    for t, gx, mz in prs:
        ix, ivx, ivz = target_slice(t)
        for p in pv[-C.hold_steps:]:
            if abs(p[ix] - gx) > TOL or np.hypot(p[ivx], p[ivz]) > C.v_settle or (mz is not None and p[ix + 1] < mz): return False
    return True
tot = [0, 0]
for cen, d in (("f4", "heldout_f4"), ("rec", "heldout_rec"), ("x2", "heldout_x2")):
    n = k = 0
    for s in (0, 1, 2):
        for p in sorted(glob.glob(f"runs/r7c/p2b/take_s{s}/{d}/*.npz")):
            z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"]))
            if m["success"] or "o1_tile_b" in m["band"]: continue
            n += 1; k += ok_end(any_scene_from_dict(m["scene"]), z["priv_state"])
    print(cen, "failed", n, f"meet the {TOL} u rule over the last {C.hold_steps} steps:", k); tot[0] += n; tot[1] += k
print("total", tot)
