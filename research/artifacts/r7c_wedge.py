"""Wedge test: replay each failed FILMG-J episode (trained tile cells, f4 + rec, 3 seeds)
to its final state, then hand over to (a) the push teacher, (b) the carry teacher."""
import glob, json, sys
from collections import Counter
import numpy as np
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.world import World
from toy_wm.world.scenes import object_half_width
from toy_wm.eval.truth import make_tracker
from toy_wm.teachers.push import PushTeacher, STOP_FRAC_V2
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
import toy_wm.world.scenes4 as S4
load = [getattr(S4, n) for n in dir(S4) if n.endswith("from_dict")]
def scene_of(d):
    from toy_wm.data.collect import any_scene_from_dict
    return any_scene_from_dict(d)
def replay(scene, actions):
    w = World(scene, C)
    for a in actions: w.step(np.asarray(a, dtype=np.float32))
    return w
def cont(scene, actions, teacher, n):
    w = replay(scene, actions); tr = make_tracker(C, scene)
    for t in range(n):
        a = np.asarray(teacher.act(w.observable_state())[0], dtype=np.float32)
        w.step(a)
        if tr.update(w.priv_state()): return t + 1
    return -1
rows = []
for s in (0, 1, 2):
    for f in ("f4", "rec"):
        for p in sorted(glob.glob(f"runs/r7c/p0b/filmg_j_s{s}/heldout_{f}/*.npz")):
            z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"]))
            if m["success"] or m["band"] == "o1_tile_b": continue
            sc = m["scene"]; scene = scene_of(sc)
            if scene.goal_kind != "tile": 
                rows.append({"suite": f, "band": m["band"], "kind": "ped"}); continue
            o = sc["obj_slot"]; gx = scene.goal_x; pv = z["priv_state"]
            w = replay(scene, z["actions"])
            assert np.allclose(w.priv_state(), pv[-1], atol=1e-4), p
            xt, zt = pv[-1, 2 + 5 * o], pv[-1, 3 + 5 * o]
            xo, zo = pv[-1, 2 + 5 * (1 - o)], pv[-1, 3 + 5 * (1 - o)]
            wt = object_half_width(sc["objects"][o]["shape"], C); wo = object_half_width(sc["objects"][1 - o]["shape"], C)
            gap = abs(xt - xo) - (wt + wo); dist = abs(xt - gx)
            ahead = np.sign(gx - xt) == np.sign(xo - xt)
            lifted_t = bool((pv[:, 3 + 5 * o] > pv[0, 3 + 5 * o] + 1.5).any())
            lifted_o = bool((pv[:, 3 + 5 * (1 - o)] > pv[0, 3 + 5 * (1 - o)] + 1.5).any())
            moved_o = abs(xo - sc["objects"][1 - o]["x0"]) > 2.0
            method = "carry" if auto4_corridor_blocked(sc["objects"][o]["x0"], gx, (sc["objects"][1 - o]["x0"],)) else "push"
            rp = cont(scene, z["actions"], PushTeacher(C, STOP_FRAC_V2), 150)
            rc = cont(scene, z["actions"], PickPlaceTeacher(C, C.ground_z), 150)
            rows.append({"suite": f, "seed": s, "band": m["band"], "kind": "tile", "method": method, "file": p,
                         "dist": float(dist), "gap": float(gap), "other_ahead": bool(ahead), "tgt_z_up": float(zt - pv[0, 3 + 5 * o]),
                         "lifted_t": lifted_t, "lifted_o": lifted_o, "moved_o": bool(moved_o),
                         "eff": [float(pv[-1, 0]), float(pv[-1, 1])], "xt": float(xt), "xo": float(xo), "gx": float(gx),
                         "push_rescue": rp, "carry_rescue": rc})
json.dump(rows, open(sys.argv[1], "w"), indent=1)
T = [r for r in rows if r["kind"] == "tile"]
print("failures: tile", len(T), "ped", len(rows) - len(T))
def cls(r):
    if r["dist"] <= 3.0: return "inside tolerance, not held"
    if r["gap"] < 1.0: return "touching other, other " + ("ahead (in the way)" if r["other_ahead"] else "behind (approach side)")
    if r["gap"] < 6.0: return "other within 6u, " + ("ahead" if r["other_ahead"] else "behind")
    return "other far"
for key in ("method",):
    print(Counter(r[key] for r in T))
C2 = Counter(); P = Counter(); K = Counter(); L = Counter()
for r in T:
    k = (r["method"], cls(r)); C2[k] += 1; P[k] += r["push_rescue"] > 0; K[k] += r["carry_rescue"] > 0; L[k] += r["lifted_t"]
for k, n in C2.most_common():
    print(f"{k[0]:5s} | {k[1]:45s} n={n:3d} push-teacher rescues {P[k]:3d}  carry-teacher rescues {K[k]:3d}  policy had lifted target {L[k]:3d}")
print("total push rescues", sum(r["push_rescue"] > 0 for r in T), "carry rescues", sum(r["carry_rescue"] > 0 for r in T), "of", len(T))
