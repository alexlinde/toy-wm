"""R8 pilot GND3 (#38) read-out: grounded commanded-object x against the object's CURRENT x on every frame of census
episodes (evaluation read from priv_state), split by whether the object is off the ground. cwd = repo root, PYTHONPATH=.
usage: carried_diag.py <out.json> <arm root e.g. runs/bind/GND3> [<every-nth trained row, e.g. 5>]"""
import json, sys, collections, numpy as np, torch
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.train.dataset import norm_pixels, norm_proprio, instr_ids, AUX_DIM_INSTR
OUT, ROOT, NTH = sys.argv[1], sys.argv[2], int(sys.argv[3])
suite = {r["scene_hash"]: r["scene"] for r in json.load(open("suites/suite_f5_heldout_v1.json"))["scenes"]}
res = {}
for s in (0, 1, 2):
    ck = torch.load(f"{ROOT}/base_s{s}/ckpt_274000.pt", map_location="cpu", weights_only=False)
    ck["config"].pop("film", None)
    m = PolicyModel(config_from_dict(ck["config"]))
    m.load_state_dict(ck["ema_state"] if ck.get("ema_state") is not None else ck["model_state"]); m.eval()
    d = f"{ROOT}/base_s{s}/heldout_f5"
    acc = collections.defaultdict(list); k = 0
    for ep in json.load(open(d + "/index.json"))["episodes"]:
        sc = suite[ep["scene_hash"]]
        grp = "blue-ped" if sc["band"] == "blue-ped" else ("trained" if not sc["heldout"] else None)
        if grp is None: continue
        if grp == "trained":
            k += 1
            if k % NTH: continue
        z = np.load(f"{d}/{ep['episode_id']}.npz", allow_pickle=True)
        obs, pr, ps = z["obs"], z["proprio"], z["priv_state"]; n = len(obs); o = sc["obj_slot"]
        with torch.no_grad():
            f = norm_pixels(torch.from_numpy(obs)); fm1 = torch.cat([f[:1], f[:-1]])
            ins = torch.from_numpy(np.tile(instr_ids(sc), (n, 1)))
            pg = m.aux_head(m.encode(f, fm1, norm_proprio(torch.from_numpy(pr[:n])), ins)["cond"])[:, AUX_DIM_INSTR:].numpy()
        x, zz = ps[:n, 2 + 5 * o], ps[:n, 3 + 5 * o]
        err = np.abs((pg[:, 1] + 1.0) * 32.0 - x)
        air = zz > zz[0] + 1.0; moved = (np.abs(x - x[0]) > 1.0) & ~air
        for name, ix in (("in the air", air), ("resting, moved", moved), ("resting at start", ~air & ~moved)):
            acc[(grp, name)].extend(err[ix].tolist())
    res[s] = {f"{g} | {n}": {"frames": len(v), "median_u": round(float(np.median(v)), 2), "p90_u": round(float(np.percentile(v, 90)), 2),
                             "within_3u": round(float((np.array(v) <= 3).mean()), 3)} for (g, n), v in sorted(acc.items()) if v}
    print("seed", s); [print("  ", k2, v) for k2, v in res[s].items()]
json.dump(res, open(OUT, "w"), indent=1)
