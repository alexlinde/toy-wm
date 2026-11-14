"""R7c Phase 2 read (amendment #4). Run from repo root:
python p2_read.py <out.json> <seeds e.g. 0,1,2>   (needs scripts/r6_read.py importable: pass its dir as argv[3])"""
import json, sys
sys.path.insert(0, sys.argv[3])
import r6_read as r6
S = [int(x) for x in sys.argv[2].split(",")]
ARMS = ("base", "ctl", "pert"); HO = "o1_tile_b"
UNP = ("f4", "rec", "x2"); PF4 = ("shk", "bst", "both", "strong")
def load(d):
    out = {}
    for s in S:
        for sid, rec in r6.load_cell(d.format(s=s), True).items():
            out[(s, sid)] = (r6.view_excl(rec), rec["row"]["band"], rec["exploit"])
    return out
D = {a: {**{f: load(f"runs/r7c/p2/{a}_s{{s}}/heldout_{f}") for f in UNP},
         **{f"f4_{c}": load(f"runs/r7c/p2/{a}_s{{s}}/pert_f4_{c}") for c in PF4},
         "x2_both": load(f"runs/r7c/p2/{a}_s{{s}}/pert_x2_both")} for a in ARMS}
MARK = {f: {(int(k.split("|")[0]), k.split("|")[1]): (bool(v[0]), v[1], v[2]) for k, v in c.items() if int(k.split("|")[0]) in S}
        for f, c in json.load(open("research/artifacts/r7c_mark_census.json"))["census"].items()}
P0B = {f: load(f"runs/r7c/p0b/filmg_j_s{{s}}/heldout_{f}") for f in UNP}
def sub(pool, ho): return {k: v[0] for k, v in pool.items() if (HO in v[1]) == ho}
def tot(pool, ho): m = sub(pool, ho); return [sum(m.values()), len(m)]
def cmp(x, y, ho): return r6.compare(sub(x, ho), sub(y, ho))
out = {"seeds": S}
# P-i
cu, cb, pb = tot(D["ctl"]["f4"], False), tot(D["ctl"]["f4_both"], False), tot(D["pert"]["f4_both"], False)
c = cmp(D["pert"]["f4_both"], D["ctl"]["f4_both"], False)
loss = cu[0] - cb[0]; gain = pb[0] - cb[0]
sig = c["p"] < 0.05 and c["delta"] > 0
out["P_i"] = {"ctl_unperturbed": cu, "ctl_both": cb, "pert_both": pb, "pert_vs_ctl_both": c, "ctl_loss": loss,
              "gain": gain, "verdict": "LEVER" if sig and gain >= 0.5 * loss else ("PARTIAL" if sig else "NULL")}
# P-ii
out["P_ii"] = {a: {"vs_mark": cmp(D[a]["rec"], MARK["rec"], False)} for a in ARMS}
for a in ARMS: out["P_ii"][a]["regress"] = r6.regress_flag(out["P_ii"][a]["vs_mark"])
out["P_ii"]["pert_vs_ctl"] = cmp(D["pert"]["rec"], D["ctl"]["rec"], False)
out["P_ii"]["pert_vs_base"] = cmp(D["pert"]["rec"], D["base"]["rec"], False)
out["P_ii"]["verdict"] = "NOT CLOSED" if out["P_ii"]["pert"]["regress"] else "CLOSED"
out["P_ii"]["by_cell"] = {a: {b: [sum(v[0] for v in D[a]["rec"].values() if v[1] == b), sum(1 for v in D[a]["rec"].values() if v[1] == b)]
                              for b in sorted({v[1] for v in D[a]["rec"].values()})} for a in ARMS}
out["P_ii"]["by_cell"]["mark"] = {b: [sum(v[0] for v in MARK["rec"].values() if v[1] == b), sum(1 for v in MARK["rec"].values() if v[1] == b)]
                                  for b in sorted({v[1] for v in MARK["rec"].values()})}
# P-iii
f4c, x2c = cmp(D["pert"]["f4"], D["ctl"]["f4"], False), cmp(D["pert"]["x2"], D["ctl"]["x2"], False)
x2t = tot(D["pert"]["x2"], False)
out["P_iii"] = {"f4": f4c, "x2": x2c, "regress": {"f4": r6.regress_flag(f4c), "x2": r6.regress_flag(x2c)},
                "pert_x2_trained": x2t, "pert_x2_rate": x2t[0] / x2t[1]}
out["P_iii"]["met"] = not any(out["P_iii"]["regress"].values()) and out["P_iii"]["pert_x2_rate"] >= 0.85
# reports
out["table"] = {a: {k: {"trained": tot(D[a][k], False), "never_trained": tot(D[a][k], True)} for k in D[a]} for a in ARMS}
out["mark_f4_vs"] = {a: cmp(D[a]["f4"], MARK["f4"], False) for a in ARMS}
out["pert_vs_ctl"] = {k: {"trained": cmp(D["pert"][k], D["ctl"][k], False), "never_trained": cmp(D["pert"][k], D["ctl"][k], True)} for k in D["pert"]}
out["pert_vs_base"] = {k: {"trained": cmp(D["pert"][k], D["base"][k], False), "never_trained": cmp(D["pert"][k], D["base"][k], True)} for k in D["pert"]}
out["base_repro"] = {f: {"agree": sum(D["base"][f][k][0] == P0B[f][k][0] for k in P0B[f]), "n": len(P0B[f]),
                         "new": sum(v[0] for v in D["base"][f].values()), "p0b": sum(v[0] for v in P0B[f].values())} for f in UNP}
out["exploits"] = {a: sum(v[2] for k in D[a] for v in D[a][k].values()) for a in ARMS}
out["per_seed"] = {a: {k: {str(s): [sum(v for kk, v in sub(D[a][k], h).items() if kk[0] == s) for h in (False, True)] for s in S} for k in D[a]} for a in ARMS}
pi, pii, piii = out["P_i"]["verdict"], out["P_ii"]["verdict"], out["P_iii"]["met"]
out["consequence"] = ("PERT not adopted; FILMG-J stands" if not piii else
                      "PERT recipe is the demo base recipe" if pii == "CLOSED" else
                      "PERT replaces FILMG-J as base; remaining gap to the user" if pi in ("LEVER", "PARTIAL") else
                      "not covered by a registered consequence (P-iii met, P-ii not closed, P-i NULL): to the user")
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
print("census".ljust(10), *[f"{a} tr | nt".rjust(18) for a in ARMS])
for k in D["pert"]:
    print(k.ljust(10), *[f"{out['table'][a][k]['trained'][0]}/{out['table'][a][k]['trained'][1]} | {out['table'][a][k]['never_trained'][0]}/{out['table'][a][k]['never_trained'][1]}".rjust(18) for a in ARMS])
print("P-i ", pi, "| ctl unpert", cu, "ctl both", cb, "pert both", pb, "| pert vs ctl both:", fm(c), f"| loss {loss} gain {gain}")
print("P-ii", pii, "|", {a: fm(out["P_ii"][a]["vs_mark"]) + (" REGRESS" if out["P_ii"][a]["regress"] else "") for a in ARMS})
print("     pert vs ctl rec:", fm(out["P_ii"]["pert_vs_ctl"]), "| pert vs base rec:", fm(out["P_ii"]["pert_vs_base"]))
print("     by cell", out["P_ii"]["by_cell"])
print("P-iii met:", piii, "| f4", fm(f4c), "| x2", fm(x2c), "| pert x2 rate", round(out["P_iii"]["pert_x2_rate"], 3), out["P_iii"]["regress"])
print("pert vs ctl:", {k: fm(v["trained"]) for k, v in out["pert_vs_ctl"].items()})
print("pert vs ctl never-trained:", {k: fm(v["never_trained"]) for k, v in out["pert_vs_ctl"].items()})
print("F4 trained vs mark:", {a: fm(v) for a, v in out["mark_f4_vs"].items()})
print("base repro vs p0b:", out["base_repro"], "| exploits", out["exploits"])
print("per seed [trained, never-trained]:", {a: {k: out["per_seed"][a][k] for k in ("f4", "rec", "x2", "f4_both")} for a in ARMS})
print("CONSEQUENCE:", out["consequence"])
