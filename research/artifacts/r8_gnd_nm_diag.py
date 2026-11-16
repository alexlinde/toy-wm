"""near-miss (recovery census) rows: outcome by start geometry and the grounded read-out on first frames, F vs GND."""
import json, sys, collections, numpy as np, torch
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.train.dataset import norm_pixels, norm_proprio, instr_ids, aux_targets_ground, AUX_DIM_INSTR
suite = json.load(open("suites/suite_f5_recovery_v1.json"))
for arm in ("F", "GND"):
    tot = collections.defaultdict(lambda: [0, 0]); errs = collections.defaultdict(list)
    for s in (0, 1, 2):
        ck = torch.load(f"runs/bind/{arm}/base_s{s}/ckpt_274000.pt", map_location="cpu", weights_only=False)
        ck["config"].pop("film", None)
        m = PolicyModel(config_from_dict(ck["config"]))
        m.load_state_dict(ck["ema_state"] if ck.get("ema_state") is not None else ck["model_state"]); m.eval()
        d = f"runs/bind/{arm}/base_s{s}/heldout_rec"
        eps = {e["scene_hash"]: e for e in json.load(open(d + "/index.json"))["episodes"]}
        F, P, I, T, G = [], [], [], [], []
        for r in suite["scenes"]:
            if r["scene_hash"] not in eps: continue
            ep = eps[r["scene_hash"]]; sc = r["scene"]
            z = np.load(f"{d}/{ep['episode_id']}.npz", allow_pickle=True)
            F.append(z["obs"][0]); P.append(z["proprio"][0]); I.append(instr_ids(sc)); T.append(aux_targets_ground(sc))
            o = sc["objects"][sc["obj_slot"]]; ped = sc["goal_slot"] == "ped"
            gap = abs(o["x0"] - sc["ped_x"])
            G.append((ped, sc["band"], bool(ep["success"]), gap, o["shape"], abs(o["x0"] - sc["objects"][1 - sc["obj_slot"]]["x0"])))
        with torch.no_grad():
            f = norm_pixels(torch.from_numpy(np.stack(F)))
            pg = m.aux_head(m.encode(f, f, norm_proprio(torch.from_numpy(np.stack(P))), torch.from_numpy(np.stack(I)))["cond"])[:, AUX_DIM_INSTR:].numpy()
        T = np.stack(T); eo = np.abs(pg[:, 1] - T[:, 1]) * 32; ed = np.abs(pg[:, 2] - T[:, 2]) * 32
        for (ped, band, ok, gap, shape, sep), a, b in zip(G, eo, ed):
            if ped:
                k = ("ped start gap", "<12" if gap < 12 else ("12-13" if gap < 13 else ("13-14" if gap < 14 else ">=14")))
                tot[k][0] += ok; tot[k][1] += 1
                tot[("ped shape", shape)][0] += ok; tot[("ped shape", shape)][1] += 1
                tot[("ped other-object sep", "<8" if sep < 8 else ("8-16" if sep < 16 else ">=16"))][0] += ok; tot[("ped other-object sep", "<8" if sep < 8 else ("8-16" if sep < 16 else ">=16"))][1] += 1
                tot[("ped obj", band.split("-")[0])][0] += ok; tot[("ped obj", band.split("-")[0])][1] += 1
            errs[("ped" if ped else "tile", "ok" if ok else "fail")].append((a, b))
    print(arm)
    for k in sorted(tot): print("   ", k, tot[k])
    for k in sorted(errs):
        e = np.array(errs[k]); print("   ground", k, "n", len(e), "obj err median/p90/max %.2f %.2f %.2f" % (np.median(e[:, 0]), np.percentile(e[:, 0], 90), e[:, 0].max()), "dest median/max %.2f %.2f" % (np.median(e[:, 1]), e[:, 1].max()))
