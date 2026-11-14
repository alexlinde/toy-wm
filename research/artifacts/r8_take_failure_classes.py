"""Failure classes on TAKE's trained-row failures (R7c p2b censuses, 3 seeds): how each ends."""
import glob, json, sys
from collections import Counter
import numpy as np
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.eval.truth import make_tracker, Commanded2Tracker, target_slice
from toy_wm.data.collect import any_scene_from_dict
N = 50
def pairs_of(scene):
    tr = make_tracker(C, scene)
    if isinstance(tr, Commanded2Tracker): return [(t, gx) for t, gx in tr.goals], tr
    return [(scene.target_idx, tr.goal_x)], tr
def classify(pv, tidx, gx):
    ix = target_slice(tidx)[0]; x = pv[:, ix]; z = pv[:, ix + 1]; ex, ez = pv[:, 0], pv[:, 1]
    d = x - gx; side0 = np.sign(d[0]) if d[0] != 0 else 1.0
    tol = C.tol_success
    past_any = bool(((np.sign(d) == -side0) & (np.abs(d) > tol)).any())
    inside_any = bool((np.abs(d) <= tol).any())
    end = "inside" if abs(d[-1]) <= tol else ("past" if np.sign(d[-1]) == -side0 else "short")
    xr = float(x[-N:].max() - x[-N:].min()); zr = float(z[-N:].max() - z[-N:].min())
    near = float((np.hypot(ex[-N:] - x[-N:], ez[-N:] - z[-N:]) < 14).mean())
    dex = np.diff(ex[-N:]); sg = np.sign(dex[np.abs(dex) > 0.05]); rev = int((np.diff(sg) != 0).sum()) if len(sg) > 1 else 0
    dez = np.diff(ez[-N:]); sgz = np.sign(dez[np.abs(dez) > 0.05]); revz = int((np.diff(sgz) != 0).sum()) if len(sgz) > 1 else 0
    path = float(np.hypot(dex, dez).sum()); box = float(max(ex[-N:].max() - ex[-N:].min(), ez[-N:].max() - ez[-N:].min()))
    moved_total = float(np.abs(x - x[0]).max())
    return dict(end=end, d0=float(d[0]), dend=float(d[-1]), past_any=past_any, inside_any=inside_any, obj_range=xr + zr,
                near=near, rev=rev + revz, path=path, box=box, moved_total=moved_total, T=len(pv) - 1)
def label(r):
    still = r["obj_range"] < 1.0
    loop = still and r["near"] >= 0.6 and r["rev"] >= 6      # repeating a small movement beside a stationary object
    if r["moved_total"] < 1.0: base = "never moved it"
    elif r["end"] == "past": base = "ended past the target"
    elif r["end"] == "short" and r["inside_any"]: base = "was at target, ended back short"
    elif r["end"] == "short": base = "ended short"
    else: base = "inside tolerance, not held"
    return base, ("repeating small moves beside it" if loop else ("object still, effector elsewhere/steady" if still else "object still moving"))
if __name__ == '__main__':
    out = {}
    for cen, d in (("f4", "heldout_f4"), ("rec", "heldout_rec"), ("x2", "heldout_x2")):
        cnt = Counter(); rows = []
        for s in (0, 1, 2):
            for p in sorted(glob.glob(f"runs/r7c/p2b/take_s{s}/{d}/*.npz")):
                z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"]))
                if m["success"] or "o1_tile_b" in m["band"]: continue
                scene = any_scene_from_dict(m["scene"]); prs, tr = pairs_of(scene); pv = z["priv_state"]
                rs = [classify(pv, t, gx) for t, gx in prs]
                # the failing pair: the one furthest outside tolerance at the end (two-instruction), else the only one
                r = max(rs, key=lambda q: abs(q["dend"]))
                b, l = label(r); cnt[(b, l)] += 1; rows.append({"seed": s, "band": m["band"], **r, "class": b, "tail": l})
        out[cen] = rows
        print(f"== {cen}: {len(rows)} failed trained episodes")
        for (b, l), n in sorted(cnt.items(), key=lambda kv: -kv[1]): print(f"  {n:3d}  {b:34s} | {l}")
    json.dump(out, open(sys.argv[1], "w"), indent=1)

