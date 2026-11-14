"""R7c Phase 2c read (amendment #7): PERT-M from p2c (mask in the loss), TAKE from p2b. Run from repo root: python p2c_read.py <out.json> <seeds> <scripts dir>"""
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
D = {"base": arm("p2", "base"), "ctl": arm("p2", "ctl"), "pert": arm("p2", "pert"),
     "pertm": arm("p2c", "pertm"), "take": arm("p2b", "take")}
MARK = {f: {(int(k.split("|")[0]), k.split("|")[1]): (bool(v[0]), v[1], v[2]) for k, v in c.items() if int(k.split("|")[0]) in S}
        for f, c in json.load(open("research/artifacts/r7c_mark_census.json"))["census"].items()}
def sub(pool, ho): return {k: v[0] for k, v in pool.items() if (HO in v[1]) == ho}
def tot(pool, ho): m = sub(pool, ho); return [sum(m.values()), len(m)]
def cmp(x, y, ho): return r6.compare(sub(x, ho), sub(y, ho))
def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
out = {"seeds": S, "arms": {}}
out["table"] = {a: {k: {"trained": tot(D[a][k], False), "never_trained": tot(D[a][k], True)} for k in D[a]} for a in D}
cu, cb = tot(D["ctl"]["f4"], False), tot(D["ctl"]["f4_both"], False); loss = cu[0] - cb[0]
for a in ("pertm", "take"):
    c = cmp(D[a]["f4_both"], D["ctl"]["f4_both"], False); gain = tot(D[a]["f4_both"], False)[0] - cb[0]
    sig = c["p"] < 0.05 and c["delta"] > 0
    pi = "LEVER" if sig and gain >= 0.5 * loss else ("PARTIAL" if sig else "NULL")
    vm = cmp(D[a]["rec"], MARK["rec"], False); pii = "NOT CLOSED" if r6.regress_flag(vm) else "CLOSED"
    f4c, x2c = cmp(D[a]["f4"], D["ctl"]["f4"], False), cmp(D[a]["x2"], D["ctl"]["x2"], False)
    x2t = tot(D[a]["x2"], False); rate = x2t[0] / x2t[1]
    piii = not r6.regress_flag(f4c) and not r6.regress_flag(x2c) and rate >= 0.85
    out["arms"][a] = {"P_i": {"verdict": pi, "vs_ctl_both": c, "ctl_loss": loss, "gain": gain},
                      "P_ii": {"verdict": pii, "vs_mark": vm, "vs_ctl": cmp(D[a]["rec"], D["ctl"]["rec"], False)},
                      "P_iii": {"met": piii, "f4": f4c, "x2": x2c, "x2_rate": rate},
                      "vs_ctl": {k: {"trained": cmp(D[a][k], D["ctl"][k], False), "never_trained": cmp(D[a][k], D["ctl"][k], True)} for k in D[a]},
                      "exploits": sum(v[2] for k in D[a] for v in D[a][k].values()),
                      "per_seed": {k: {str(s): [sum(v for kk, v in sub(D[a][k], h).items() if kk[0] == s) for h in (False, True)] for s in S} for k in D[a]},
                      "rec_by_cell": {b: [sum(v[0] for v in D[a]["rec"].values() if v[1] == b), sum(1 for v in D[a]["rec"].values() if v[1] == b)]
                                      for b in sorted({v[1] for v in D[a]["rec"].values()})}}
    print(f"== {a}: P-i {pi} [{fm(c)}; loss {loss} gain {gain}] | P-ii {pii} [{fm(vm)}; vs ctl {fm(out['arms'][a]['P_ii']['vs_ctl'])}] | "
          f"P-iii {'met' if piii else 'NOT met'} [f4 {fm(f4c)}; x2 {fm(x2c)}; rate {rate:.3f}]")
x = cmp(D["pertm"]["x2"], D["ctl"]["x2"], False)
out["flaw"] = {"pertm_x2_vs_ctl": x, "pertm_x2_vs_pert": cmp(D["pertm"]["x2"], D["pert"]["x2"], False),
               "verdict": "CONFIRMED" if not r6.regress_flag(x) else "NOT THE (WHOLE) CAUSE"}
out["pertm_vs_take"] = {k: cmp(D["pertm"][k], D["take"][k], False) for k in D["pertm"]}
ok = [a for a in ("pertm", "take") if out["arms"][a]["P_iii"]["met"]]
if not ok: sel = "none adoptable; FILMG-J stands"
elif len(ok) == 1: sel = ok[0]
else:
    c = out["pertm_vs_take"]["f4_both"]
    sel = "pertm" if (c["delta"] > 0 and c["p"] < 0.05) else "take"
out["adoptable"] = ok; out["selected"] = sel
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print("census".ljust(10), *[a.rjust(16) for a in D])
for k in D["pertm"]:
    print(k.ljust(10), *[f"{out['table'][a][k]['trained'][0]}/{out['table'][a][k]['trained'][1]} | {out['table'][a][k]['never_trained'][0]}".rjust(16) for a in D])
print("flaw:", out["flaw"]["verdict"], "| pertm x2 vs ctl", fm(x), "| vs phase-2 pert", fm(out["flaw"]["pertm_x2_vs_pert"]))
print("pertm vs take:", {k: fm(v) for k, v in out["pertm_vs_take"].items()})
for a in ("pertm", "take"):
    print(a, "vs ctl:", {k: fm(v["trained"]) for k, v in out["arms"][a]["vs_ctl"].items()})
    print(a, "rec by cell", out["arms"][a]["rec_by_cell"], "exploits", out["arms"][a]["exploits"], "per seed x2/rec", out["arms"][a]["per_seed"]["x2"], out["arms"][a]["per_seed"]["rec"])
print("ADOPTABLE:", ok, "| SELECTED:", sel)
