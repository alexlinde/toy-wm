"""R7b Phase 2 stall diagnostic (exploratory). uv run python p2_stall.py <out.json>"""
import json, sys, collections
import numpy as np
S = (0, 1, 2)
ARMS = {"r3": lambda s, f: f"runs/r7b/p1/r3_s{s}/" + ("recsuite" if f == "rec" else "heldout_f4"),
        **{k: (lambda s, f, k=k: f"runs/r7b/p2/rl_s{s}/eval_{k}/{f}") for k in ("d00", "d05", "d10")}}
out = {}
for a, dd in ARMS.items():
    C = collections.Counter(); M = collections.defaultdict(list); rev = collections.Counter()
    for s in S:
        for f in ("f4", "rec"):
            d = dd(s, f)
            for e in json.load(open(d + "/index.json"))["episodes"]:
                z = np.load(f"{d}/{e['episode_id']}.npz", allow_pickle=True); m = json.loads(str(z["meta"])); sc = m["scene"]
                pv = z["priv_state"]; act = z["actions"]; pr = z["proprio"]; o = sc["obj_slot"]
                held = pr[1:, 3] > 0.5; ce = (act[:, 2] > 0.5) & ~held
                M["closed_empty_share_all_eps"].append(float(ce.mean()))
                if e["success"]: continue
                C["fail"] += 1; T = len(act)
                ox = pv[:, 2 + 5 * o]; oz = pv[:, 3 + 5 * o]; ex, ez = pv[-51:, 0], pv[-51:, 1]
                C["closed_empty_last50"] += bool(ce[-50:].mean() > 0.5)
                C["ever_held"] += bool(held.any())
                C["target_never_moved"] += bool(np.abs(ox - ox[0]).max() < 0.5 and np.abs(oz - oz[0]).max() < 0.5)
                C["final_lt_8u"] += bool(m["final_dist"] < 8)
                path = float(np.abs(np.diff(ex)).sum() + np.abs(np.diff(ez)).sum())
                C["gripper_idle_last50"] += bool(path < 10)
                M["path_last50"].append(path); M["net_last50"].append(float(abs(ex[-1] - ex[0]) + abs(ez[-1] - ez[0])))
                M["dx_to_target"].append(float(np.median(np.abs(ex - ox[-51:])))); M["dz_above_target"].append(float(np.median(ez - oz[-51:])))
                M["final_dist"].append(m["final_dist"])
                M["grip_toggles_last96"].append(int((np.diff((act[-96:, 2] > 0.5).astype(int)) != 0).sum()))
                dx = act[:, 0]; sg = np.sign(np.where(np.abs(dx) > 0.2, dx, 0)); last = None
                for t in range(max(T - 96, 0), T):
                    if sg[t] == 0: continue
                    if last is not None and sg[t] != last: rev[t % 8] += 1
                    last = sg[t]
    tot = sum(rev.values())
    out[a] = {**dict(C), **{k: round(float(np.median(v)), 2) for k, v in M.items() if k != "closed_empty_share_all_eps"},
              "closed_empty_share_all_eps_mean": round(float(np.mean(M["closed_empty_share_all_eps"])), 3),
              "reversals_by_t_mod_8": [rev[i] for i in range(8)], "reversal_share_at_replan": round(rev[0] / max(tot, 1), 2)}
    print(a, out[a])
json.dump(out, open(sys.argv[1], "w"), indent=1)
