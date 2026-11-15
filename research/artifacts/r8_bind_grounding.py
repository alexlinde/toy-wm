"""Grounding diagnostic: on the first frame of each heldout-census row, the policy's grounded aux output
(predicted x of the commanded object, x of the commanded destination) vs truth, per pairing group and seed."""
import json, sys, collections, numpy as np, torch
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.train.dataset import norm_pixels, norm_proprio, instr_ids, aux_targets_ground, AUX_DIM_INSTR
suite = json.load(open("suites/suite_f5_heldout_v1.json"))
out = {}
ROOT, CK = sys.argv[2], sys.argv[3]
for s in (0, 1, 2):
    ck = torch.load(f"{ROOT}/base_s{s}/{CK}", map_location="cpu", weights_only=False)
    m = PolicyModel(config_from_dict(ck["config"]))
    m.load_state_dict(ck["ema_state"] if ck.get("ema_state") is not None else ck["model_state"]); m.eval()
    d = f"{ROOT}/base_s{s}/heldout_f5"
    eps = json.load(open(d + "/index.json"))["episodes"]
    F, P, I, T, G, OTH = [], [], [], [], [], []
    for ep, r in zip(eps, suite["scenes"]):
        assert ep["scene_hash"] == r["scene_hash"]
        sc = r["scene"]
        if not sc["band"].endswith("-ped") and sc["band"] not in ("green-magenta", "red-cyan", "pink-yellow"): continue
        z = np.load(f"{d}/{ep['episode_id']}.npz", allow_pickle=True)
        F.append(z["obs"][0]); P.append(z["proprio"][0]); I.append(instr_ids(sc)); T.append(aux_targets_ground(sc))
        G.append((sc["band"], bool(ep["success"]))); OTH.append(sc["objects"][1 - sc["obj_slot"]]["x0"] / 32.0 - 1.0)
    with torch.no_grad():
        f = norm_pixels(torch.from_numpy(np.stack(F)))
        feats = m.encode(f, f, norm_proprio(torch.from_numpy(np.stack(P))), torch.from_numpy(np.stack(I)))
        pg = m.aux_head(feats["cond"])[:, AUX_DIM_INSTR:].numpy()
    T = np.stack(T); OTH = np.array(OTH)
    eo = np.abs(pg[:, 1] - T[:, 1]) * 32.0          # error on the commanded object's x, in world units
    ed = np.abs(pg[:, 2] - T[:, 2]) * 32.0          # error on the destination's x
    to_other = np.abs(pg[:, 1] - OTH) * 32.0        # distance of the predicted object x from the OTHER object
    res = {}
    groups = {"blue-ped": lambda b: b == "blue-ped", "other colours to ped (trained)": lambda b: b.endswith("-ped") and b != "blue-ped",
              "held-out tile pairings": lambda b: not b.endswith("-ped")}
    for name, fn in groups.items():
        ix = np.array([fn(b) for b, _ in G])
        res[name] = {"n": int(ix.sum()), "obj_err_median_u": round(float(np.median(eo[ix])), 2), "obj_err_p90_u": round(float(np.percentile(eo[ix], 90)), 2),
                     "obj_within_3u": int((eo[ix] <= 3).sum()), "points_at_other_object": int(((to_other[ix] < eo[ix]) & (eo[ix] > 3)).sum()),
                     "dest_err_median_u": round(float(np.median(ed[ix])), 2), "dest_within_3u": int((ed[ix] <= 3).sum())}
    ix = np.array([b == "blue-ped" for b, _ in G]); ok = np.array([k for _, k in G])
    res["blue-ped by outcome"] = {"success": {"n": int((ix & ok).sum()), "obj_within_3u": int((eo[ix & ok] <= 3).sum())},
                                  "fail": {"n": int((ix & ~ok).sum()), "obj_within_3u": int((eo[ix & ~ok] <= 3).sum())}}
    out[s] = res
    print("seed", s); [print("  ", k, v) for k, v in res.items()]
json.dump(out, open(sys.argv[1], "w"), indent=1)
