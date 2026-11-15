"""R8 Phase 1 RES read (amendment #2). Run from a checkout of branch r8-res with runs/ present:
  python res_read.py <base|take> <out.json> <seeds> <scripts dir>
base: RES-base vs FILMG-J (64 px) on f4/rec/x2 -> R-base.  take: RES-TAKE vs TAKE -> R-i, R-ii, H-contact."""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[4])
import r6_read as r6
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.eval.truth import make_tracker, Commanded2Tracker, target_slice
from toy_wm.data.collect import any_scene_from_dict
STAGE, OUT, S = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
HO = "o1_tile_b"
CENS = {"f4": "heldout_f4", "rec": "heldout_rec", "x2": "heldout_x2"}
if STAGE == "take": CENS["f4_both"] = "pert_f4_both"
NEW = {"base": "runs/r8/res/base_s{s}", "take": "runs/r8/res/take_s{s}"}[STAGE]
OLD = {"base": "runs/r7c/p0b/filmg_j_s{s}", "take": "runs/r7c/p2b/take_s{s}"}[STAGE]
def load(d):
    out = {}
    for s in S:
        for sid, rec in r6.load_cell(d.format(s=s), True).items():
            out[(s, sid)] = (r6.view_excl(rec), rec["row"]["band"], rec["exploit"])
    return out
def arm(root):
    D = {k: load(root + "/" + v) for k, v in CENS.items()}
    D["unperturbed"] = {(k[0], f + "|" + k[1]): v for f in ("f4", "rec", "x2") for k, v in D[f].items()}
    return D
new, old = arm(NEW), arm(OLD)
def sub(pool, ho): return {k: v[0] for k, v in pool.items() if (HO in v[1]) == ho}
def tot(pool, ho): m = sub(pool, ho); return [sum(m.values()), len(m)]
def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
out = {"stage": STAGE, "seeds": S, "table": {}, "vs_ref": {}, "exploits": sum(v[2] for k in CENS for v in new[k].values())}
for k in new:
    assert set(new[k]) == set(old[k]), (k, len(new[k]), len(old[k]))
    out["table"][k] = {"res": {"trained": tot(new[k], False), "never_trained": tot(new[k], True)},
                       "ref": {"trained": tot(old[k], False), "never_trained": tot(old[k], True)}}
    c = r6.compare(sub(new[k], False), sub(old[k], False)); c["regress"] = bool(r6.regress_flag(c)); out["vs_ref"][k] = c
    cn = r6.compare(sub(new[k], True), sub(old[k], True)); out["vs_ref"][k + "_never_trained"] = cn
    print(f"{k:12s} trained {fm(c)} {'REGRESS' if c['regress'] else ''} | never-trained {fm(cn)}")
p = out["vs_ref"]["unperturbed"]
verdict = "REGRESS" if p["regress"] else ("LEVER" if (p["delta"] > 0 and p["p"] < 0.05) else "NULL")
out["R_base" if STAGE == "base" else "R_i"] = verdict
print(("R-base" if STAGE == "base" else "R-i"), verdict)
if STAGE == "take":
    reg = {k: out["vs_ref"][k]["regress"] for k in ("f4", "rec", "x2", "f4_both")}
    out["R_ii"] = {"regress": reg, "held": not any(reg.values())}; print("R-ii", out["R_ii"])
# failure classes (amendment #2) + re-score under the 5 u rule, both resolutions, unperturbed censuses
import glob
def classes(root):
    n = stall = over = both = within5 = 0
    for cen in ("heldout_f4", "heldout_rec", "heldout_x2"):
        for s in S:
            for path in sorted(glob.glob(root.format(s=s) + f"/{cen}/*.npz")):
                z = np.load(path, allow_pickle=True); m = json.loads(str(z["meta"]))
                if m["success"] or HO in m["band"]: continue
                scene = any_scene_from_dict(m["scene"]); tr = make_tracker(C, scene); pv = z["priv_state"]
                if isinstance(tr, Commanded2Tracker): prs = [(t, gx, mz) for (t, gx), mz in zip(tr.goals, tr.min_zs)]
                else: prs = [(scene.target_idx, tr.goal_x, getattr(tr, "min_z", None))]
                best = None
                for t, gx, mz in prs:
                    ix = target_slice(t)[0]; x = pv[:, ix]; zz = pv[:, ix + 1]; d = x - gx
                    side0 = np.sign(d[0]) if d[0] != 0 else 1.0
                    r = (abs(d[-1]), float(x[-50:].max() - x[-50:].min() + zz[-50:].max() - zz[-50:].min()) < 1.0,
                         bool(abs(d[-1]) > C.tol_success and np.sign(d[-1]) == -side0))
                    if best is None or r[0] > best[0]: best = r
                ok5 = True
                for t, gx, mz in prs:
                    ix, ivx, ivz = target_slice(t)
                    for q in pv[-C.hold_steps:]:
                        if abs(q[ix] - gx) > 5.0 or np.hypot(q[ivx], q[ivz]) > C.v_settle or (mz is not None and q[ix + 1] < mz): ok5 = False
                n += 1; stall += best[1]; over += best[2]; both += best[1] and best[2]; within5 += ok5
    return {"failed": n, "stall": int(stall), "overshoot": int(over), "both": int(both), "rest_within_5u": int(within5)}
out["classes"] = {"res": classes(NEW), "ref": classes(OLD)}
print("classes", out["classes"])
if STAGE == "take":
    out["H_contact"] = "SUPPORTED" if out["classes"]["res"]["stall"] <= out["classes"]["ref"]["stall"] / 2 else "NOT SUPPORTED"
    print("H-contact", out["H_contact"])
json.dump(out, open(OUT, "w"), indent=1, default=str)
