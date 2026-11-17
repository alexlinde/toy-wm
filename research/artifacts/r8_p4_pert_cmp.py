"""Phase 4: disturbed census, fine-tuned (take) vs base, paired per scene and seed.
PYTHONPATH=<repo> python pert_cmp.py <out.json> <scripts dir> <runs root>"""
import json, os, sys
OUT, SCRIPTS, ROOT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, SCRIPTS)
import r6_read as r6
def load(stage, s):
    d = f"{ROOT}/{stage}_s{s}/pert_f5_both"; assert os.path.isfile(d + "/index.json"), d
    return {sid: (bool(r6.view_excl(rec)), rec["row"]["band"], bool(rec["row"]["heldout"])) for sid, rec in r6.load_cell(d, True).items()}
res = {}; T = {}; B = {}
for s in (0, 1, 2):
    t, b = load("take", s), load("base", s); assert set(t) == set(b)
    for sid in t:
        T[(s, sid)] = t[sid]; B[(s, sid)] = b[sid]
def cmp(sel, label):
    a = {k: v[0] for k, v in T.items() if sel(k, v)}; r = {k: B[k][0] for k in a}
    cm = r6.compare(a, r); cm["regress"] = r6.regress_flag(cm); res[label] = cm
    print(f"{label}: take {cm['s_arm']} vs base {cm['s_ref']} of {cm['n']} (+{cm['arm_only']}/-{cm['ref_only']}, p={cm['p']:.3g}) regress={cm['regress']}")
cmp(lambda k, v: not v[2], "trained pooled")
cmp(lambda k, v: v[2], "never-trained pooled")
cmp(lambda k, v: v[1] == "blue-ped", "blue-ped")
cmp(lambda k, v: True, "all rows")
for s in (0, 1, 2):
    cmp(lambda k, v, s=s: k[0] == s and not v[2], f"trained s{s}")
json.dump(res, open(OUT, "w"), indent=1)
