"""R7c Phase 0b read (amendment #2). Run from repo root:
uv run python p0b_read.py <out.json> <seeds e.g. 0,1,2>"""
import json, sys
sys.path.insert(0, "scripts")
import r6_read as r6
S = [int(x) for x in sys.argv[2].split(",")]
NEW = ("filmg", "film_j", "filmg_j"); OLD = ("mark", "film", "late"); JOINT = ("film_j", "filmg_j")
def d(a, s, f): return f"runs/r7c/{'p0' if a in OLD else 'p0b'}/{a}_s{s}/heldout_{f}"
def load(a, f):
    out = {}
    for s in S:
        for sid, rec in r6.load_cell(d(a, s, f), True).items():
            out[(s, sid)] = (r6.view_excl(rec), rec["row"]["band"], rec["exploit"])
    return out
P = {a: {f: load(a, f) for f in ("f4", "rec")} for a in NEW + OLD}
X = {a: load(a, "x2") for a in NEW}
HO = "o1_tile_b"
def sub(pool, want_ho): return {k: v[0] for k, v in pool.items() if (HO in v[1]) == want_ho}
def cmp(a, b, f, want_ho): return r6.compare(sub(P[a][f], want_ho), sub(P[b][f], want_ho))
def merged(a, want_ho, with_x2):
    m = {}
    for f in ("f4", "rec"): m.update({(f,) + k: v for k, v in sub(P[a][f], want_ho).items()})
    if with_x2: m.update({("x2",) + k: v for k, v in sub(X[a], want_ho).items()})
    return m
out = {"seeds": S, "vs_mark": {}, "viable": {}, "doubles": {}, "exploits": {}}
for a in NEW + ("film",):
    tr = {f: cmp(a, "mark", f, False) for f in ("f4", "rec")}
    reg = {f: r6.regress_flag(tr[f]) for f in ("f4", "rec")}
    out["vs_mark"][a] = {"trained": tr, "regress": reg,
                         "never_trained_singles": r6.compare(merged(a, True, False), merged("mark", True, False))}
    out["viable"][a] = not any(reg.values())
for a in NEW:
    t = sub(X[a], False); h = sub(X[a], True)
    out["doubles"][a] = {"trained": [sum(t.values()), len(t)], "never_trained_cells": [sum(h.values()), len(h)],
                         "trained_rate": sum(t.values()) / len(t),
                         "per_seed_trained": {str(s): sum(v for k, v in t.items() if k[0] == s) for s in S},
                         "by_cell": {b: [sum(v[0] for v in X[a].values() if v[1] == b), sum(1 for v in X[a].values() if v[1] == b)]
                                     for b in sorted({v[1] for v in X[a].values()})}}
    out["exploits"][a] = sum(v[2] for f in ("f4", "rec") for v in P[a][f].values()) + sum(v[2] for v in X[a].values())
out["pairs"] = {"filmg_vs_film": {f: cmp("filmg", "film", f, False) for f in ("f4", "rec")},
                "filmg_j_vs_film_j": {f: cmp("filmg_j", "film_j", f, False) for f in ("f4", "rec")},
                "film_j_vs_film": {f: cmp("film_j", "film", f, False) for f in ("f4", "rec")},
                "filmg_j_vs_film_j_doubles_trained": r6.compare(sub(X["filmg_j"], False), sub(X["film_j"], False)),
                "filmg_j_vs_film_j_never_trained_all": r6.compare(merged("filmg_j", True, True), merged("film_j", True, True))}
q = [a for a in JOINT if out["viable"][a] and out["doubles"][a]["trained_rate"] >= 0.85]
if not q: sel = "none qualifies"
elif len(q) == 1: sel = q[0]
else:
    c = out["pairs"]["filmg_j_vs_film_j_never_trained_all"]
    sel = "filmg_j" if (c["delta"] > 0 and c["p"] < 0.05) else "film_j"
out["qualifies"] = q; out["retrained_base"] = sel
out["per_seed_singles"] = {a: {f: {str(s): [sum(v for k, v in sub(P[a][f], h).items() if k[0] == s) for h in (False, True)] for s in S} for f in ("f4", "rec")} for a in NEW + OLD}
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
for a in NEW + ("film",):
    x = out["vs_mark"][a]
    print(f"== {a} vs mark | VIABLE: {out['viable'][a]} | trained:", {f: fm(c) + (" REGRESS" if x["regress"][f] else "") for f, c in x["trained"].items()},
          "| never-trained singles", fm(x["never_trained_singles"]))
for a in NEW:
    dd = out["doubles"][a]
    print(f"   doubles {a}: trained {dd['trained'][0]}/{dd['trained'][1]} ({dd['trained_rate']:.3f}) per seed {dd['per_seed_trained']} | never-trained cells {dd['never_trained_cells'][0]}/{dd['never_trained_cells'][1]} | exploits {out['exploits'][a]}")
    print("      by cell", {k: f"{v[0]}/{v[1]}" for k, v in dd["by_cell"].items()})
for k, v in out["pairs"].items(): print(k, {f: fm(c) for f, c in v.items()} if "n" not in v else fm(v))
print("per seed singles [trained, never-trained]:", {a: out["per_seed_singles"][a] for a in NEW})
print("QUALIFIES:", q, "| RETRAINED BASE:", sel)
