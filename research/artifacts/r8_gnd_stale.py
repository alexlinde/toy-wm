"""R8 pilot GND (amendment #35): why near-miss pedestal rows were lost. cwd = repo root, PYTHONPATH=.
Part 1: near-miss pedestal outcomes split by whether the start puts the object on a tile (arm F vs GND).
Part 2 (ANALYSIS ONLY — reads priv_state, which training never may): share of frames of the two training
corpora on which an object is no longer at its start position, i.e. on which the co-training target of #33
(the commanded object's START x) was false."""
import collections, glob, json, sys
import numpy as np
sys.path.insert(0, "scripts")
import r6_read as r6

suite = {r["scene_hash"]: r["scene"] for r in json.load(open("suites/suite_f5_recovery_v1.json"))["scenes"]}
for arm in ("F", "GND"):
    tab = collections.defaultdict(lambda: [0, 0])
    for s in (0, 1, 2):
        for sid, rec in r6.load_cell(f"runs/bind/{arm}/base_s{s}/heldout_rec", True).items():
            sc = suite[rec["row"]["scene_hash"]]
            if sc["goal_slot"] != "ped": continue
            o = sc["objects"][sc["obj_slot"]]
            dt = min(abs(o["x0"] - sc["tile_xa"]), abs(o["x0"] - sc["tile_xb"]))
            k = "on a tile (<=3u from its centre)" if dt <= 3 else "off the tiles"
            tab[k][0] += bool(r6.view_excl(rec)); tab[k][1] += 1
    print(arm, {k: v for k, v in sorted(tab.items())})

tot = collections.Counter()
for corp in ("corpus_f5", "corpus_f5rec"):
    for f in sorted(glob.glob(f"runs/r8p4/{corp}/*.npz")):
        z = np.load(f, allow_pickle=True); sc = json.loads(str(z["meta"]))["scene"]
        T = len(z["actions"]); ps = z["priv_state"][:T]; o = sc["obj_slot"]
        st = [(np.abs(ps[:, 2 + 5 * i] - sc["objects"][i]["x0"]) > 1.0) | (np.abs(ps[:, 3 + 5 * i] - ps[0, 3 + 5 * i]) > 1.0) for i in (0, 1)]
        tot["frames"] += T; tot["own"] += int(st[o].sum()); tot["other"] += int(st[1 - o].sum())
        tot["episodes"] += 1; tot["eps_other_moved"] += int(st[1 - o].any())
f = tot["frames"]
print(dict(tot))
print("frames with the demonstration's own object away from its start: %.3f; the other object: %.4f; share of #33's samples with a false target: %.3f"
      % (tot["own"] / f, tot["other"] / f, (tot["own"] + tot["other"]) / (2 * f)))
