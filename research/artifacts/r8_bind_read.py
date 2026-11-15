"""R8 pilot BIND read (design 2026-11-14_r8_design.md amendment #29). Run with cwd = repo root:
  PYTHONPATH=<repo> python bind_read.py <out.json> <scripts dir> <control root: runs/r8/wide> <bind root: runs/bind> <arms e.g. F,G,FG>
Reads <root>/base_s{0,1,2}/{heldout_f5,heldout_rec}. Bars: FIXED iff blue-ped >= 273/303 pooled and >= 81/101 on every seed;
HELPS iff not FIXED and above the control on those rows at exact McNemar p < 0.05; guard = trained rows pooled (3,072) no REGRESS
against the control and the three tile hold-outs >= 368/387."""
import json, os, sys
OUT, SCRIPTS, CTRL, BIND, ARMS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(",")
sys.path.insert(0, SCRIPTS)
import r6_read as r6
SEEDS = (0, 1, 2); CENS = {"f5": "heldout_f5", "rec": "heldout_rec"}
TILE_NT = ("green-magenta", "red-cyan", "pink-yellow")


def load(root):
    """-> D[census][seed] = {sid: (success_excl, band, heldout)}"""
    D = {}
    for k, name in CENS.items():
        D[k] = {}
        for s in SEEDS:
            d = f"{root}/base_s{s}/{name}"
            assert os.path.isfile(d + "/index.json"), f"missing census {d}"
            D[k][s] = {sid: (bool(r6.view_excl(rec)), rec["row"]["band"], bool(rec["row"]["heldout"])) for sid, rec in r6.load_cell(d, True).items()}
    return D


def rows(D, cens, pred):
    return {(k, s, sid): v[0] for k in cens for s in SEEDS for sid, v in D[k][s].items() if pred(v)}


def frac(m): return [sum(m.values()), len(m)]
def by_seed(m): return {s: frac({k: v for k, v in m.items() if k[1] == s}) for s in SEEDS}


C = load(CTRL)
out = {"control": {}, "arms": {}}
bp = lambda v: v[1] == "blue-ped"
tr = lambda v: not v[2]
tile = lambda v: v[1] in TILE_NT
cb, ct, ctile = rows(C, ["f5"], bp), rows(C, ["f5", "rec"], tr), rows(C, ["f5"], tile)
assert frac(cb)[1] == 303 and frac(ct)[1] == 3072 and frac(ctile)[1] == 387, (frac(cb), frac(ct), frac(ctile))
out["control"] = {"blue_ped": frac(cb), "blue_ped_by_seed": by_seed(cb), "trained": frac(ct), "tile_holdouts": frac(ctile),
                  "blue_ped_near_miss": frac(rows(C, ["rec"], bp))}
print("control", out["control"])
for arm in ARMS:
    A = load(f"{BIND}/{arm}")
    for k in CENS:
        for s in SEEDS: assert {sid: v[1:] for sid, v in A[k][s].items()} == {sid: v[1:] for sid, v in C[k][s].items()}, f"rows differ {arm} {k} s{s}"
    ab, at, atile = rows(A, ["f5"], bp), rows(A, ["f5", "rec"], tr), rows(A, ["f5"], tile)
    seeds = by_seed(ab); pooled = frac(ab)
    fixed = pooled[0] >= 273 and all(seeds[s][0] >= 81 for s in SEEDS)
    cm = r6.compare(ab, cb)
    helps = (not fixed) and cm["delta"] > 0 and cm["p"] < 0.05
    g = r6.compare(at, ct); g["regress"] = bool(r6.regress_flag(g))
    tile_ok = frac(atile)[0] >= 368
    guard = (not g["regress"]) and tile_ok
    res = {"blue_ped": pooled, "blue_ped_by_seed": seeds, "verdict": "FIXED" if fixed else ("HELPS" if helps else "NO EFFECT"),
           "blue_ped_vs_control": cm, "trained": frac(at), "trained_by_census": {k: frac(rows(A, [k], tr)) for k in CENS},
           "trained_vs_control": g, "tile_holdouts": frac(atile), "tile_by_pairing": {l: frac(rows(A, ["f5"], lambda v, l=l: v[1] == l)) for l in TILE_NT},
           "guard": "HELD" if guard else "BROKEN", "blue_ped_near_miss": frac(rows(A, ["rec"], bp)),
           "adopt": bool(fixed and guard)}
    out["arms"][arm] = res
    print(f"arm {arm}: blue-ped {pooled} seeds {seeds} -> {res['verdict']} (vs control {cm['s_arm']} vs {cm['s_ref']}, +{cm['arm_only']}/-{cm['ref_only']}, p={cm['p']:.2e})")
    print(f"   guard {res['guard']}: trained {frac(at)} vs control {frac(ct)} (+{g['arm_only']}/-{g['ref_only']}, p={g['p']:.3f}, regress={g['regress']}); tile hold-outs {frac(atile)}; near-miss blue-ped {res['blue_ped_near_miss']}")
json.dump(out, open(OUT, "w"), indent=1, default=str)
print("wrote", OUT)
