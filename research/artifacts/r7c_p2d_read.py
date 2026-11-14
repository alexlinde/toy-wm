"""R7c Phase 2d read (amendment #8): TAKE3 (v3 teacher) vs TAKE (v2 teacher), same seeds and scenes.
Run from repo root: python p2d_read.py <out.json> <seeds> <scripts dir>"""
import json, sys
sys.path.insert(0, sys.argv[3])
import r6_read as r6
S = [int(x) for x in sys.argv[2].split(",")]
HO = "o1_tile_b"; UNP = ("f4", "rec", "x2"); PF4 = ("shk", "bst", "both", "strong")
def load(d):
    out = {}
    for s in S:
        for sid, rec in r6.load_cell(d.format(s=s), True).items():
            out[(s, sid)] = (r6.view_excl(rec), rec["row"]["band"], rec["exploit"])
    return out
def arm(root, a):
    return {**{f: load(f"runs/r7c/{root}/{a}_s{{s}}/heldout_{f}") for f in UNP},
            **{f"f4_{c}": load(f"runs/r7c/{root}/{a}_s{{s}}/pert_f4_{c}") for c in PF4},
            "x2_both": load(f"runs/r7c/{root}/{a}_s{{s}}/pert_x2_both")}
D = {"base": arm("p2", "base"), "ctl": arm("p2", "ctl"), "take": arm("p2b", "take"), "take3": arm("p2d", "take3")}
for a in D:   # pooled single-instruction rows: F4 + recovery (suite tag keeps scene ids distinct)
    D[a]["singles"] = {**{(k[0], "f4|" + k[1]): v for k, v in D[a]["f4"].items()},
                       **{(k[0], "rec|" + k[1]): v for k, v in D[a]["rec"].items()}}
MARK = {f: {(int(k.split("|")[0]), k.split("|")[1]): (bool(v[0]), v[1], v[2]) for k, v in c.items() if int(k.split("|")[0]) in S}
        for f, c in json.load(open("research/artifacts/r7c_mark_census.json"))["census"].items()}
def sub(pool, ho): return {k: v[0] for k, v in pool.items() if (HO in v[1]) == ho}
def tot(pool, ho): m = sub(pool, ho); return [sum(m.values()), len(m)]
def cmp(x, y, ho): return r6.compare(sub(x, ho), sub(y, ho))
def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
out = {"seeds": S}
out["table"] = {a: {k: {"trained": tot(D[a][k], False), "never_trained": tot(D[a][k], True)} for k in D[a]} for a in D}
V = {k: {"trained": cmp(D["take3"][k], D["take"][k], False), "never_trained": cmp(D["take3"][k], D["take"][k], True)} for k in D["take3"]}
out["take3_vs_take"] = V
p = V["singles"]["trained"]
wi = "REGRESS" if r6.regress_flag(p) else ("LEVER" if (p["delta"] > 0 and p["p"] < 0.05) else "NULL")
wii_rows = ("f4", "rec", "x2", "f4_both")
wii = {k: bool(r6.regress_flag(V[k]["trained"])) for k in wii_rows}
out["W_i"] = {"verdict": wi, "singles": p}
out["W_ii"] = {"regress": wii, "held": not any(wii.values())}
out["vs_mark_rec"] = cmp(D["take3"]["rec"], MARK["rec"], False)
out["vs_ctl"] = {k: cmp(D["take3"][k], D["ctl"][k], False) for k in D["take3"] if k != "singles"}
out["adopt_v3"] = wi == "LEVER" and out["W_ii"]["held"]
out["exploits"] = sum(v[2] for k in D["take3"] if k != "singles" for v in D["take3"][k].values())
out["per_seed"] = {k: {str(s): [sum(v for kk, v in sub(D["take3"][k], h).items() if kk[0] == s) for h in (False, True)] for s in S} for k in ("f4", "rec", "x2")}
out["rec_by_cell"] = {a: {b: [sum(v[0] for v in D[a]["rec"].values() if v[1] == b), sum(1 for v in D[a]["rec"].values() if v[1] == b)]
                          for b in sorted({v[1] for v in D[a]["rec"].values()})} for a in ("take", "take3")}
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print(f"W-i {wi} [singles {fm(p)}] | W-ii {'held' if out['W_ii']['held'] else 'REGRESS ' + str(wii)} | rec vs MARK {fm(out['vs_mark_rec'])} | ADOPT v3: {out['adopt_v3']} | exploits {out['exploits']}")
print("census".ljust(10), *[a.rjust(16) for a in D], "   take3 vs take (trained)")
for k in D["take3"]:
    print(k.ljust(10), *[f"{out['table'][a][k]['trained'][0]}/{out['table'][a][k]['trained'][1]} | {out['table'][a][k]['never_trained'][0]}".rjust(16) for a in D], "  ", fm(V[k]["trained"]))
print("rec by cell", out["rec_by_cell"])
