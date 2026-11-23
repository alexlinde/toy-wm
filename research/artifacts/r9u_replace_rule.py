"""R9 #50 replacement rule: stku100 (runs/r9u/census/stk100_s<k>) against stk100
(runs/r9t/census/stk100_s<k>), paired by scene, three seeds pooled."""
import json, sys
from math import comb
def exact_p(g, l):
    n = g + l
    if n == 0:
        return 1.0
    k = min(g, l)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
def load(root, k, c):
    m = json.load(open(f"{root}/census/stk100_s{k}/{c}/index.json"))
    out = {(e["seed_path"], e["band"]): bool(e["success"]) for e in m["episodes"]}
    assert len(out) == len(m["episodes"]), (root, k, c)  # one row per (scene, instruction)
    return out
out = {}
for c in ["arr_top", "stack", "arr_under", "disturbed", "heldout", "nearmiss", "arr_onped", "stack_dist", "stack_arr_parked", "stack_arr_wall", "stack_arr_onped", "arr_wall", "arr_occupied", "arr_parked", "arr_ontile"]:
    g = l = n = a_s = b_s = 0; per = []
    for k in range(3):
        a = load("runs/r9u", k, c); b = load("runs/r9t", k, c)
        assert set(a) == set(b), (c, k)
        gk = sum(1 for s in a if a[s] and not b[s]); lk = sum(1 for s in a if b[s] and not a[s])
        per.append((sum(a.values()), sum(b.values()), len(a)))
        g += gk; l += lk; n += len(a); a_s += sum(a.values()); b_s += sum(b.values())
    p = exact_p(g, l)
    out[c] = {"stku100": a_s, "stk100": b_s, "n": n, "gained": g, "lost": l, "points": round(100 * (g - l) / n, 2), "p": p, "per_seed": per}
    print(f"{c:17s} stku100 {a_s:5d} stk100 {b_s:5d} of {n:5d}  +{g}/-{l}  {100*(g-l)/n:+.2f} pts  p={p:.3g}   per seed {per}")
r = out
ok2 = r["arr_top"]["gained"] > r["arr_top"]["lost"] and r["arr_top"]["p"] < 0.05
ok3 = r["stack"]["points"] >= -1.0
ok4 = r["arr_under"]["points"] >= -2.0 and r["disturbed"]["points"] >= -2.0
print(f"RULE (2) unstacking higher, p<0.05: {ok2}; (3) fresh stacking not lower by more than 1.0: {ok3}; (4) under / disturbed not lower by more than 2.0: {ok4}")
json.dump(out, open("runs/r9u/replace_rule.json", "w"), indent=1)
