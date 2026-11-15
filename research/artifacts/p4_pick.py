"""Box-side W-i gate and median policy seed for R8 Phase 4 (bars: amendment #25; rule: #8).
usage: python3 -I p4_pick.py <runs/r8p4/wide> <out.json>.  exit 0 = W-i met, 3 = W-i missed, other = error.
Counts raw census successes from index.json (the lab's success flag per row); the read of record is done locally."""
import json, math, sys
root, out = sys.argv[1], sys.argv[2]
SEEDS = (0, 1, 2)
N = {"f5": 896, "rec": 180}            # trained rows per seed under #25's split
BAR = {"f5": 0.97, "rec": 0.92}
per = {}
for s in SEEDS:
    per[s] = {}
    for k, d in (("f5", "heldout_f5"), ("rec", "heldout_rec")):
        eps = json.load(open(f"{root}/take_s{s}/{d}/index.json"))["episodes"]
        tr = [e for e in eps if not e["heldout"]]
        nt = [e for e in eps if e["heldout"]]
        assert len(tr) == N[k], (s, k, len(tr))
        per[s][k] = [sum(bool(e["success"]) for e in tr), len(tr)]
        per[s][k + "_never"] = [sum(bool(e["success"]) for e in nt), len(nt)]
pooled = {k: [sum(per[s][k][0] for s in SEEDS), sum(per[s][k][1] for s in SEEDS)] for k in ("f5", "rec", "f5_never", "rec_never")}
need = {k: math.ceil(BAR[k] * pooled[k][1] - 1e-9) for k in ("f5", "rec")}
met = all(pooled[k][0] >= need[k] for k in ("f5", "rec"))
tot = {s: per[s]["f5"][0] + per[s]["rec"][0] for s in SEEDS}
med = sorted(tot.values())[1]
M = min(s for s in SEEDS if tot[s] == med)
res = {"per_seed": per, "pooled": pooled, "need": need, "w_i_met": met, "trained_total": tot, "median_seed": M}
json.dump(res, open(out, "w"), indent=1)
print("PICK", json.dumps({"pooled": pooled, "need": need, "w_i_met": met, "trained_total": tot, "median_seed": M}))
sys.exit(0 if met else 3)
