"""R7c Phase 3 read (amendment #10): sampler variants vs TAKE (K=1, execute 8), same checkpoints and scenes.
Run from repo root: python p3_read.py <out.json> <seeds> <scripts dir>"""
import json, sys
sys.path.insert(0, sys.argv[3])
import r6_read as r6
S = [int(x) for x in sys.argv[2].split(",")]
HO = "o1_tile_b"; CENS = {"f4": "heldout_f4", "rec": "heldout_rec", "x2": "heldout_x2", "f4_both": "pert_f4_both"}
def load(d, seeds):
    out = {}
    for s in seeds:
        for sid, rec in r6.load_cell(d.format(s=s), True).items():
            out[(s, sid)] = (r6.view_excl(rec), rec["row"]["band"], rec["exploit"])
    return out
def arm(root, a):
    D = {k: load(f"runs/r7c/{root}/{a}_s{{s}}/{v}", S) for k, v in CENS.items()}
    D["unperturbed"] = {(k[0], f + "|" + k[1]): v for f in ("f4", "rec", "x2") for k, v in D[f].items()}
    return D
D = {"take": arm("p2b", "take"), "coh": arm("p3", "coh"), "short": arm("p3", "short"), "cohshort": arm("p3", "cohshort")}
def sub(pool, ho): return {k: v[0] for k, v in pool.items() if (HO in v[1]) == ho}
def tot(pool, ho): m = sub(pool, ho); return [sum(m.values()), len(m)]
def cmp(x, y, ho): return r6.compare(sub(x, ho), sub(y, ho))
def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
out = {"seeds": S, "arms": {}}
# reproduction check: defaults == TAKE's stored census, scene for scene
ref = load(f"runs/r7c/p3/ref_s{{s}}/heldout_f4", S[:1]); tk = {k: v for k, v in D["take"]["f4"].items() if k[0] == S[0]}
out["repro"] = {"n": len(ref), "mismatch": sum(1 for k in ref if ref[k][0] != tk[k][0])}
print("reproduction of TAKE with default flags:", out["repro"])
out["table"] = {a: {k: {"trained": tot(D[a][k], False), "never_trained": tot(D[a][k], True)} for k in D[a]} for a in D}
lever = []
for a in ("coh", "short", "cohshort"):
    V = {k: {"trained": cmp(D[a][k], D["take"][k], False), "never_trained": cmp(D[a][k], D["take"][k], True)} for k in D[a]}
    p = V["unperturbed"]["trained"]
    ci = "REGRESS" if r6.regress_flag(p) else ("LEVER" if (p["delta"] > 0 and p["p"] < 0.05) else "NULL")
    reg = {k: bool(r6.regress_flag(V[k]["trained"])) for k in ("f4", "rec", "x2", "f4_both")}
    out["arms"][a] = {"C_i": ci, "C_ii_regress": reg, "C_ii_held": not any(reg.values()), "vs_take": V,
                      "exploits": sum(v[2] for k in CENS for v in D[a][k].values())}
    if ci == "LEVER" and not any(reg.values()): lever.append((p["s_arm"], a))
    print(f"== {a}: C-i {ci} [{fm(p)}] | C-ii {'held' if not any(reg.values()) else 'REGRESS ' + str(reg)} | " +
          " | ".join(f"{k} {fm(V[k]['trained'])}" for k in ("f4", "rec", "x2", "f4_both")))
# selection: best pooled score among qualifying arms; ties -> fewest changes (coh, short, cohshort order)
order = {"coh": 0, "short": 1, "cohshort": 2}
out["selected"] = sorted(lever, key=lambda t: (-t[0], order[t[1]]))[0][1] if lever else "none (deploy sampler unchanged)"
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print("census".ljust(12), *[a.rjust(18) for a in D])
for k in D["take"]:
    print(k.ljust(12), *[f"{out['table'][a][k]['trained'][0]}/{out['table'][a][k]['trained'][1]} | {out['table'][a][k]['never_trained'][0]}".rjust(18) for a in D])
print("SELECTED:", out["selected"])
