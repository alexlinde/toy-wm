"""R8 Phase 1 WIDE read (design 2026-11-14_r8_design.md, amendment #8). Run with cwd = repo root:
  PYTHONPATH=<repo> python wide_read.py <base|take> <out.json> <seeds e.g. 0,1,2> <scripts dir> <runs root>
Reads <root>/{base,take}_s{s}/{heldout_f5,heldout_rec[,pert_f5_both]}. base: tables + failure classes only.
take: also W-i, W-ii, W-iii, disturbed census, never-trained recovery, MEDIAN_SEED."""
import glob, json, os, sys
from fractions import Fraction
import numpy as np

STAGE, OUT, SEEDS, SCRIPTS, ROOT = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4], sys.argv[5]
assert STAGE in ("base", "take"), STAGE
sys.path.insert(0, SCRIPTS)
import r6_read as r6
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes4 import NEVER_TRAINED
from toy_wm.eval.truth import make_tracker, target_slice
from toy_wm.data.collect import any_scene_from_dict

NT_LABELS = ("green-magenta", "red-cyan", "blue-ped", "pink-yellow")   # NEVER_TRAINED = (1,1),(0,2),(2,PED),(3,0)
assert len(NEVER_TRAINED) == 4
TILE_NT = tuple(l for l in NT_LABELS if not l.endswith("ped"))
CENS = {"f5": "heldout_f5", "rec": "heldout_rec"}      # unperturbed censuses
PERT = "pert_f5_both"


def cdir(stage, s, name): return f"{ROOT}/{stage}_s{s}/{name}"


def load(stage, s, name):
    """-> {sid: (success_excl, band, heldout)}; asserts the dir exists."""
    d = cdir(stage, s, name)
    assert os.path.isdir(d) and os.path.isfile(d + "/index.json"), f"missing census dir {d}"
    cell = r6.load_cell(d, True)
    return {sid: (bool(r6.view_excl(rec)), rec["row"]["band"], bool(rec["row"]["heldout"])) for sid, rec in cell.items()}


def load_stage(stage, names):
    D = {}
    for k, name in names.items():
        D[k] = {}
        for s in SEEDS:
            cell = load(stage, s, name)
            for sid, v in cell.items():
                assert (v[2]) == (v[1] in NT_LABELS), (stage, s, name, sid, v)   # heldout flag <=> never-trained pairing
            D[k][s] = cell
    return D


def ratio(a, b): return [a, b]
def rate(sn): return sn[0] / sn[1] if sn[1] else None
def split(cell, ho): return {sid: v[0] for sid, v in cell.items() if v[2] == ho}


def census_table(per_seed):
    """per_seed {s: cell} -> per seed and pooled trained / never-trained [succ, n] + per-pairing never-trained."""
    t = {"per_seed": {}, "pooled": {}, "pairing": {"per_seed": {}, "pooled": {}}}
    pool = {"trained": [0, 0], "never_trained": [0, 0]}
    ppool = {l: [0, 0] for l in NT_LABELS}
    for s, cell in per_seed.items():
        tr, nt = split(cell, False), split(cell, True)
        t["per_seed"][s] = {"trained": [sum(tr.values()), len(tr)], "never_trained": [sum(nt.values()), len(nt)]}
        for k, m in (("trained", tr), ("never_trained", nt)):
            pool[k][0] += sum(m.values()); pool[k][1] += len(m)
        pp = {l: [0, 0] for l in NT_LABELS}
        for sid, v in cell.items():
            if v[2]:
                pp[v[1]][0] += int(v[0]); pp[v[1]][1] += 1
        t["pairing"]["per_seed"][s] = pp
        for l in NT_LABELS: ppool[l][0] += pp[l][0]; ppool[l][1] += pp[l][1]
    t["pooled"] = pool; t["pairing"]["pooled"] = ppool
    tile = [sum(ppool[l][0] for l in TILE_NT), sum(ppool[l][1] for l in TILE_NT)]
    t["pairing"]["tile_three_pooled"] = tile
    t["pairing"]["blue-ped_pooled"] = ppool["blue-ped"]
    return t


def classes(stage):
    """Failure classes (amendment #2 definitions, tol_success from constants) on failed TRAINED rows of the
    unperturbed censuses, single-instruction scenes."""
    out = {"failed": 0, "stall": 0, "overshoot": 0, "both": 0, "neither": 0, "per_census": {}}
    for k, name in CENS.items():
        pc = {"failed": 0, "stall": 0, "overshoot": 0, "both": 0, "neither": 0}
        for s in SEEDS:
            for path in sorted(glob.glob(cdir(stage, s, name) + "/*.npz")):
                z = np.load(path, allow_pickle=True); m = json.loads(str(z["meta"]))
                if m["success"] or m["heldout"]: continue
                scene = any_scene_from_dict(m["scene"]); assert not hasattr(scene, "pairs")
                tr = make_tracker(C, scene); pv = z["priv_state"]
                ix = target_slice(scene.target_idx)[0]; x = pv[:, ix]; zz = pv[:, ix + 1]
                d = x - tr.goal_x; side0 = np.sign(d[0]) if d[0] != 0 else 1.0
                stall = bool(float(x[-50:].max() - x[-50:].min() + zz[-50:].max() - zz[-50:].min()) < 1.0)
                over = bool(abs(d[-1]) > C.tol_success and np.sign(d[-1]) == -side0)
                pc["failed"] += 1; pc["stall"] += stall; pc["overshoot"] += over
                pc["both"] += stall and over; pc["neither"] += (not stall) and (not over)
        pc = {a: int(b) for a, b in pc.items()}
        out["per_census"][k] = pc
        for a in pc: out[a] += pc[a]
    return out


def pooled_trained(D, cens):
    return {(s, k, sid): v[0] for k in cens for s in SEEDS for sid, v in D[k][s].items() if not v[2]}


def fm(c): return f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3g})"
def pct(sn): return f"{sn[0]}/{sn[1]} ({100 * sn[0] / sn[1]:.1f}%)" if sn[1] else f"{sn[0]}/{sn[1]}"


def build(stage):
    names = dict(CENS)
    if stage == "take": names["pert"] = PERT
    D = load_stage(stage, names)
    res = {"census": {k: census_table(D[k]) for k in D}, "classes": classes(stage)}
    return D, res


def show(label, res):
    print(f"== {label} (seeds {SEEDS})")
    for k, t in res["census"].items():
        print(f" {k:5s} pooled trained {pct(t['pooled']['trained'])}  never-trained {pct(t['pooled']['never_trained'])}")
        for s in SEEDS:
            ps = t["per_seed"][s]; print(f"    s{s}: trained {pct(ps['trained'])}  never-trained {pct(ps['never_trained'])}")
        pp = t["pairing"]["pooled"]
        print("    never-trained pairings (pooled): " + ", ".join(f"{l} {pct(pp[l])}" for l in NT_LABELS)
              + f" | three tile pairings {pct(t['pairing']['tile_three_pooled'])}")
    print(" failure classes (failed trained rows, unperturbed):", {a: b for a, b in res["classes"].items() if a != "per_census"})


out = {"stage": STAGE, "seeds": SEEDS, "root": ROOT, "tol_success": C.tol_success}
Dm, rm = build(STAGE)
out[STAGE] = rm
show("WIDE-" + STAGE, rm)

if STAGE == "take":
    Db, rb = build("base")
    out["base"] = rb
    for k in CENS:
        for s in SEEDS: assert set(Dm[k][s]) == set(Db[k][s]), f"scene sets differ base vs take: {k} s{s}"
        for s in SEEDS: assert {sid: v[2] for sid, v in Dm[k][s].items()} == {sid: v[2] for sid, v in Db[k][s].items()}
    show("WIDE-base (for W-iii)", rb)
    nS = len(SEEDS)
    # ---- W-i
    f5, rec = rm["census"]["f5"]["pooled"]["trained"], rm["census"]["rec"]["pooled"]["trained"]
    if SEEDS == [0, 1, 2]:
        assert f5[1] == 2550 and rec[1] == 522, (f5, rec)
        thr = (2474, 481)
    else:
        thr = (-(-97 * f5[1] // 100), -(-92 * rec[1] // 100))
    assert thr == (-(-97 * f5[1] // 100), -(-92 * rec[1] // 100))
    wi = f5[0] >= thr[0] and rec[0] >= thr[1]
    out["W_i"] = {"f5": f5, "f5_threshold": thr[0], "rec": rec, "rec_threshold": thr[1], "verdict": "MET" if wi else "MISSED"}
    print(f"W-i {out['W_i']['verdict']}: heldout_f5 trained {f5[0]}/{f5[1]} (need {thr[0]}), heldout_rec trained {rec[0]}/{rec[1]} (need {thr[1]})")
    # ---- W-ii
    t5 = rm["census"]["f5"]
    nt, tr = t5["pooled"]["never_trained"], t5["pooled"]["trained"]
    if SEEDS == [0, 1, 2]: assert nt[1] == 690, nt
    rn, rt = Fraction(*nt), Fraction(*tr)
    sup = rn >= Fraction(9, 10); closed = sup and (rt - rn) <= Fraction(3, 100); nots = rn <= Fraction(815, 1000)
    verdict = "SUPPORTED" if sup else ("NOT SUPPORTED" if nots else "PARTIAL")
    out["W_ii"] = {"never_trained": nt, "r_n": float(rn), "trained": tr, "r_t": float(rt), "gap_trained_minus_never": float(rt - rn),
                   "verdict": verdict, "CLOSED": bool(closed), "per_pairing": t5["pairing"],
                   "tile_three_pooled": t5["pairing"]["tile_three_pooled"], "blue_ped_pooled": t5["pairing"]["blue-ped_pooled"]}
    print(f"W-ii {verdict} CLOSED={closed}: never-trained {pct(nt)} r_n={float(rn):.4f}, trained {pct(tr)} r_t={float(rt):.4f}, gap {float(rt - rn):+.4f}")
    print("   per pairing pooled: " + ", ".join(f"{l} {pct(t5['pairing']['pooled'][l])}" for l in NT_LABELS)
          + f"; three tile pairings {pct(t5['pairing']['tile_three_pooled'])}; blue-ped {pct(t5['pairing']['blue-ped_pooled'])}")
    for s in SEEDS: print(f"   s{s}: " + ", ".join(f"{l} {pct(t5['pairing']['per_seed'][s][l])}" for l in NT_LABELS))
    # ---- W-iii
    tk, bs = pooled_trained(Dm, CENS), pooled_trained(Db, CENS)
    c = r6.compare(tk, bs); c["regress"] = bool(r6.regress_flag(c))
    crec = rm["census"]["rec"]["pooled"]["trained"][0]; brec = rb["census"]["rec"]["pooled"]["trained"][0]
    keep = bool((c["delta"] > 0 and c["p"] < 0.05) or ((not c["regress"]) and crec > brec))
    per = {}
    for k in CENS:
        ck = r6.compare(pooled_trained(Dm, [k]), pooled_trained(Db, [k])); ck["regress"] = bool(r6.regress_flag(ck)); per[k] = ck
    out["W_iii"] = {"pooled": c, "take_rec_trained": crec, "base_rec_trained": brec, "per_census": per, "verdict": "KEEP" if keep else "DROP"}
    print(f"W-iii {'KEEP' if keep else 'DROP'}: pooled trained TAKE vs base {fm(c)} {'REGRESS' if c['regress'] else 'no-regress'}; recovery trained TAKE {crec} vs base {brec}")
    for k, ck in per.items(): print(f"   {k}: {fm(ck)} {'REGRESS' if ck['regress'] else ''}")
    # ---- reported without bar
    p = rm["census"]["pert"]
    print(f"disturbed {PERT}: pooled trained {pct(p['pooled']['trained'])} never-trained {pct(p['pooled']['never_trained'])}; "
          + "; ".join(f"s{s} {pct(p['per_seed'][s]['trained'])} / {pct(p['per_seed'][s]['never_trained'])}" for s in SEEDS))
    r = rm["census"]["rec"]
    print(f"never-trained recovery rows: pooled {pct(r['pooled']['never_trained'])}; " + "; ".join(f"s{s} {pct(r['per_seed'][s]['never_trained'])}" for s in SEEDS))
    sc = {s: rm["census"]["f5"]["per_seed"][s]["trained"][0] + rm["census"]["rec"]["per_seed"][s]["trained"][0] for s in SEEDS}
    order = sorted(SEEDS, key=lambda s: (sc[s], s)); med = order[(len(order) - 1) // 2]
    out["median_seed"] = {"trained_successes_by_seed": sc, "median": med}
    print("trained successes (f5+rec) by seed:", sc)
    print(f"MEDIAN_SEED {med}")

json.dump(out, open(OUT, "w"), indent=1, default=str)
print("wrote", OUT)
