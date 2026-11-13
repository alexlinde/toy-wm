"""R7c Phase 0 read (design §3). Run from repo root:
uv run python p0_read.py <out.json> <seeds e.g. 0,1,2> [dry]
'dry' maps every arm to R3's marker evals (loader/pairing check only)."""
import json, sys
sys.path.insert(0, "scripts")
import r6_read as r6
S = [int(x) for x in sys.argv[2].split(",")]
DRY = len(sys.argv) > 3 and sys.argv[3] == "dry"
ARMS = ("mark", "late", "film"); SUITES = ("f4", "rec")
def r3_dir(s, f): return f"runs/r7b/p1/r3_s{s}/" + ("recsuite" if f == "rec" else "heldout_f4")
def arm_dir(a, s, f): return r3_dir(s, f) if (DRY or a == "r3") else f"runs/r7c/p0/{a}_s{s}/heldout_{f}"
def ho(sid): return sid.endswith("__1_tile_b")
def load(a, f):
    """-> {(seed, seed-and-instruction key): success excl. exploits}; keys are suite-name-free
    so marker and marker-free twins pair up."""
    out = {}
    for s in S:
        cell = r6.load_cell(arm_dir(a, s, f), True)
        for sid, rec in cell.items():
            sp = rec["row"].get("seed_path")
            key = sid.replace("_marker_v1", "_v1")
            out[(s, key)] = r6.view_excl(rec)
    return out
P = {a: {f: load(a, f) for f in SUITES} for a in ARMS + ("r3",)}
for a in ARMS:
    for f in SUITES:
        assert set(P[a][f]) == set(P["mark"][f]), (a, f, len(set(P[a][f]) ^ set(P["mark"][f])))
def sub(pool, want_ho): return {k: v for k, v in pool.items() if ho(k[1]) == want_ho}
def cmp(a, b, f, want_ho): return r6.compare(sub(P[a][f], want_ho), sub(P[b][f], want_ho))
def cmp_ho_pooled(a, b):
    x = {("f4",) + k: v for k, v in sub(P[a]["f4"], True).items()}; x.update({("rec",) + k: v for k, v in sub(P[a]["rec"], True).items()})
    y = {("f4",) + k: v for k, v in sub(P[b]["f4"], True).items()}; y.update({("rec",) + k: v for k, v in sub(P[b]["rec"], True).items()})
    return r6.compare(x, y)
out = {"seeds": S, "dry": DRY, "vs_mark": {}, "viable": {}}
for a in ("late", "film"):
    tr = {f: cmp(a, "mark", f, False) for f in SUITES}
    reg = {f: r6.regress_flag(tr[f]) for f in SUITES}
    out["vs_mark"][a] = {"trained": tr, "regress": reg, "heldout_pairing": {f: cmp(a, "mark", f, True) for f in SUITES},
                         "heldout_pairing_pooled": cmp_ho_pooled(a, "mark")}
    out["viable"][a] = not any(reg.values())
out["film_vs_late"] = {"trained": {f: cmp("film", "late", f, False) for f in SUITES}, "heldout_pairing_pooled": cmp_ho_pooled("film", "late")}
out["mark_vs_r3"] = {"trained": {f: cmp("mark", "r3", f, False) for f in SUITES}, "heldout_pairing_pooled": cmp_ho_pooled("mark", "r3")}
out["per_seed"] = {a: {f: {str(s): [sum(v for k, v in sub(P[a][f], h).items() if k[0] == s) for h in (False, True)] for s in S} for f in SUITES} for a in ARMS}
v = [a for a in ("late", "film") if out["viable"][a]]
if not v: sel = "K-i: neither arm viable"
elif len(v) == 1: sel = v[0]
else:
    c = out["film_vs_late"]["heldout_pairing_pooled"]
    sel = "film" if (c["delta"] > 0 and c["p"] < 0.05) else "late"
out["selection"] = sel
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
for a in ("late", "film"):
    x = out["vs_mark"][a]
    print(f"== {a} vs mark | VIABLE: {out['viable'][a]}")
    print("   trained:", {f: fm(c) + (" REGRESS" if x["regress"][f] else "") for f, c in x["trained"].items()})
    print("   never-trained pairing:", {f: fm(c) for f, c in x["heldout_pairing"].items()}, "| pooled", fm(x["heldout_pairing_pooled"]))
print("film vs late:", {f: fm(c) for f, c in out["film_vs_late"]["trained"].items()}, "| never-trained pooled", fm(out["film_vs_late"]["heldout_pairing_pooled"]))
print("mark (F4-only) vs R3 (joint):", {f: fm(c) for f, c in out["mark_vs_r3"]["trained"].items()}, "| never-trained pooled", fm(out["mark_vs_r3"]["heldout_pairing_pooled"]))
print("per seed [trained, never-trained]:", out["per_seed"])
print("SELECTION:", sel)
