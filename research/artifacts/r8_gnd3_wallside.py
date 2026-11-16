import sys, json, collections, numpy as np; sys.path.insert(0, 'scripts')
import r6_read as r6
SEEDS = (0, 1, 2); CENS = {"f5": ("heldout_f5", "suite_f5_heldout_v1"), "rec": ("heldout_rec", "suite_f5_recovery_v1")}
SU = {c: {r["scene_hash"]: r["scene"] for r in json.load(open(f"suites/{n}.json"))["scenes"]} for c, (_, n) in CENS.items()}
def gx(sc): return sc["ped_x"] if sc["goal_slot"] == "ped" else (sc["tile_xa"] if sc["goal_slot"] == "tile_a" else sc["tile_xb"])
def wallside(sc):
    if sc["goal_slot"] == "ped": return False
    o = sc["objects"][sc["obj_slot"]]["x0"]; g = gx(sc)
    return (o <= 11 and g > o) or (o >= 53 and g < o)     # object by a side wall, tile inward
ARMS = {"F": "runs/bind/F/base_s{s}", "GND3": "runs/bind/GND3/base_s{s}", "WIDE-base": "runs/r8/wide/base_s{s}", "WIDE-take": "runs/r8/wide/take_s{s}"}
for arm, fmt in ARMS.items():
    w = [0, 0]; rest = [0, 0]; det = collections.Counter()
    for c, (d, _) in CENS.items():
        for s in SEEDS:
            root = fmt.format(s=s) + "/" + d
            eps = {e["scene_hash"]: e for e in json.load(open(root + "/index.json"))["episodes"]}
            for sid, rec in r6.load_cell(root, True).items():
                h = rec["row"]["scene_hash"]; sc = SU[c][h]; ok = bool(r6.view_excl(rec))
                if sc["goal_slot"] == "ped": continue
                t = w if wallside(sc) else rest; t[0] += ok; t[1] += 1
                if wallside(sc) and not ok and arm == "GND3":
                    z = np.load(f"{root}/{eps[h]['episode_id']}.npz", allow_pickle=True); ps = z["priv_state"]
                    o = sc["obj_slot"]; g = gx(sc)
                    tx, ox = ps[:, 2 + 5 * o], ps[:, 2 + 5 * (1 - o)]
                    other_moved = float(abs(ox[-1] - ox[0])); other_to_goal0, other_to_goal1 = abs(ox[0] - g), abs(ox[-1] - g)
                    det["other object pushed toward the tile (>3u closer)" if other_to_goal0 - other_to_goal1 > 3 else "other object not moved toward tile"] += 1
                    det["target ends farther from tile than start" if abs(tx[-1] - g) > abs(tx[0] - g) + 1 else "target not farther"] += 1
    print(f"{arm}: wall-side tile rows {w[0]}/{w[1]}; all other tile rows {rest[0]}/{rest[1]}", dict(det))
