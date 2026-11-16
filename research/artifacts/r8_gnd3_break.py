"""R8 pilot GND3 (amendment #40): breakdown of the two censuses for arms F, GND, GND3. cwd = repo root."""
import sys, json, collections; sys.path.insert(0, 'scripts')
import r6_read as r6
SEEDS = (0, 1, 2); CENS = {"f5": "heldout_f5", "rec": "heldout_rec"}
def load(root):
    D = {}
    for k, n in CENS.items():
        for s in SEEDS:
            for sid, rec in r6.load_cell(f"{root}/base_s{s}/{n}", True).items():
                D[(k, s, sid)] = (bool(r6.view_excl(rec)), rec["row"])
    return D
A = {a: load(f"runs/bind/{a}") for a in ("F", "GND", "GND3")}
F, G, N = A["F"], A["GND"], A["GND3"]
assert set(F) == set(N) == set(G)
out = {}
tr = [k for k in F if not F[k][1]["heldout"]]
def goal(r): return "ped" if r["band"].endswith("-ped") else "tile"
print("trained by census x seed (F / GND / GND3 of n):")
for c in CENS:
    for s in SEEDS:
        ks = [k for k in tr if k[0] == c and k[1] == s]
        v = [sum(D[k][0] for k in ks) for D in (F, G, N)] + [len(ks)]
        out[f"trained_{c}_s{s}"] = v; print(f"  {c} s{s}: {v}")
print("trained by census x goal (F / GND / GND3 of n; GND3 vs F +/-):")
for c in CENS:
    for g in ("tile", "ped"):
        ks = [k for k in tr if k[0] == c and goal(F[k][1]) == g]
        v = [sum(D[k][0] for k in ks) for D in (F, G, N)] + [len(ks), sum(N[k][0] and not F[k][0] for k in ks), sum(F[k][0] and not N[k][0] for k in ks)]
        out[f"trained_{c}_{g}"] = v; print(f"  {c} {g}: {v[0]} / {v[1]} / {v[2]} of {v[3]}  +{v[4]}/-{v[5]}")
print("held-out by band x census (F / GND / GND3 of n), per seed GND3:")
ho = [k for k in F if F[k][1]["heldout"]]
for c in CENS:
    for b in sorted({F[k][1]["band"] for k in ho}):
        ks = [k for k in ho if k[0] == c and F[k][1]["band"] == b]
        v = [sum(D[k][0] for k in ks) for D in (F, G, N)] + [len(ks)]
        ps = [sum(N[k][0] for k in ks if k[1] == s) for s in SEEDS]
        out[f"heldout_{c}_{b}"] = v + ps; print(f"  {c} {b}: {v[0]} / {v[1]} / {v[2]} of {v[3]}  GND3 seeds {ps}")
ks = [k for k in ho if k[0] == "f5" and F[k][1]["band"] == "blue-ped"]
print("blue-ped standard GND3 vs GND: +%d/-%d" % (sum(N[k][0] and not G[k][0] for k in ks), sum(G[k][0] and not N[k][0] for k in ks)))
suite = {r["scene_hash"]: r["scene"] for r in json.load(open("suites/suite_f5_recovery_v1.json"))["scenes"]}
print("near-miss pedestal TRAINED rows by start (F / GND / GND3 of n):")
tab = collections.defaultdict(lambda: [0, 0, 0, 0])
for k in tr:
    if k[0] != "rec": continue
    sc = suite[F[k][1]["scene_hash"]]
    if sc["goal_slot"] != "ped": continue
    o = sc["objects"][sc["obj_slot"]]
    dt = min(abs(o["x0"] - sc["tile_xa"]), abs(o["x0"] - sc["tile_xb"]))
    key = "on_tile" if dt <= 3 else "off_tiles"
    t = tab[key]; t[0] += F[k][0]; t[1] += G[k][0]; t[2] += N[k][0]; t[3] += 1
for k2, v in sorted(tab.items()): out[f"nm_ped_trained_{k2}"] = v; print("  ", k2, v)
print("GND3 failures: (census, heldout, termination, shape) counts")
def shape(r):
    moved = abs(r["final_dist"] - r["initial_dist"]) > 1.0
    return "never moved" if not moved else ("<=10u" if r["final_dist"] <= 10 else ">10u")
cc = collections.Counter((k[0], N[k][1]["heldout"], N[k][1]["termination"], shape(N[k][1])) for k in N if not N[k][0])
for k2, v in sorted(cc.items(), key=str): print("  ", k2, v)
out["gnd3_failures"] = {str(k2): v for k2, v in cc.items()}
cc = collections.Counter((k[0], F[k][1]["heldout"], F[k][1]["termination"], shape(F[k][1])) for k in F if not F[k][0])
print("F failures:"); [print("  ", k2, v) for k2, v in sorted(cc.items(), key=str)]
fb = collections.Counter((k[0], N[k][1]["band"]) for k in N if not N[k][0])
print("GND3 failures by band:", sorted(fb.items(), key=lambda x: -x[1])[:14])
json.dump(out, open(sys.argv[1], "w"), indent=1)
