"""R6 read/verdict layer (design 2026-11-07_r6_design.md sections 2.2, 2.3,
6 (I2/I6/I7), 7). Every verdict is a PURE function of counts (LEARNINGS B10);
the subcommands only load eval dirs named by a JSON manifest and feed them.

  gddim  : G-DDIM sampler gate, DDIM-10 vs DDPM-100 (manifest
           {seed: {family: {"ddpm": dir, "ddim": dir}}}); raw successes.
  census : I2 support census (manifest {seed: {salt: dir, "a0": dir}});
           raw successes (support = capacity, not a verdict).
  qa     : Q-a arm vs A0 verdicts (manifest {arm: {seed: {family: dir}}}),
           verdicts on EXPLOIT-EXCLUDED successes, raw reported alongside.
  qb     : Q-b teacher-free family verdicts + FORGET suffix.
  curve  : I6 learning curves + COLLAPSE flag.

Conventions: "arm_only" (b) = scenes the arm solved and the reference did
not (favourable); "ref_only" (c) = the reverse. Pooled scenes are keyed
(seed, scene_id). Reads eval dirs only; writes only --out.
"""

import argparse
import json
import math
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


ALPHA = 0.05
CLOSURE_MIN = Fraction(1, 2)
REGRESS_FRAC = Fraction(1, 20)      # pooled delta < -5% of N
GDDIM_FRAC = Fraction(1, 20)
COLLAPSE_FRAC = Fraction(1, 10)     # peak - final >= 10 points
K4_EXPLOIT_SHARE = Fraction(1, 2)
A0_KEY = "a0"

# audit function (swappable in tests): dir -> exploit_audit.audit_dir result
_AUDIT = {"fn": None}


def mcnemar_exact(b, c):
    """Exact two-sided McNemar (binomial) p on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    t = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) * 0.5 ** n
    return min(1.0, 2.0 * t)


# ------------------------------------------------------------------ loading

def audit_fn():
    if _AUDIT["fn"] is None:
        import exploit_audit
        _AUDIT["fn"] = exploit_audit.audit_dir
    return _AUDIT["fn"]


def load_index(d):
    with open(os.path.join(d, "index.json")) as f:
        return json.load(f)


def load_cell(d, with_exploit):
    """-> {scene_id: {"raw": bool, "exploit": bool, "row": dict}}.
    The exploit audit is only run when with_exploit (it opens npz files)."""
    rows = load_index(d)["truth"]["rows"]
    ex = set()
    if with_exploit and any(r["success"] for r in rows):
        ex = {e["scene_id"] for e in audit_fn()(d)["exploit_ids"]}
    cell = {}
    for r in rows:
        sid = r["scene_id"]
        if sid in cell:
            raise ValueError(f"duplicate scene_id {sid} in {d}")
        cell[sid] = {"raw": bool(r["success"]), "exploit": sid in ex,
                     "row": r}
    return cell


def pool(cells_by_seed):
    out = {}
    for seed, cell in cells_by_seed.items():
        for sid, rec in cell.items():
            out[(str(seed), sid)] = rec
    return out


def view_raw(rec):
    return rec["raw"]


def view_excl(rec):
    return rec["raw"] and not rec["exploit"]


def to_bool(pooled, view):
    return {k: view(v) for k, v in pooled.items()}


# ------------------------------------------------------------ pure: stats

def compare(arm, ref):
    """arm, ref: {key: bool} over identical keys. Pure."""
    if set(arm) != set(ref):
        raise ValueError("arm and reference cover different scenes")
    if not arm:
        raise ValueError("empty comparison")
    b = sum(1 for k in arm if arm[k] and not ref[k])
    c = sum(1 for k in arm if ref[k] and not arm[k])
    s_arm = sum(1 for v in arm.values() if v)
    s_ref = sum(1 for v in ref.values() if v)
    return {"n": len(arm), "s_arm": s_arm, "s_ref": s_ref,
            "arm_only": b, "ref_only": c, "p": mcnemar_exact(b, c),
            "delta": s_arm - s_ref}


def per_seed_counts(arm, ref):
    """-> {seed: (s_arm, s_ref, n)} from pooled (seed, sid)-keyed bools."""
    out = {}
    for (seed, sid), v in arm.items():
        a, r, n = out.get(seed, (0, 0, 0))
        out[seed] = (a + int(v), r + int(ref[(seed, sid)]), n + 1)
    return out


def favourable(cmp):
    return bool(cmp["p"] < ALPHA and cmp["arm_only"] > cmp["ref_only"])


def unfavourable(cmp):
    return bool(cmp["p"] < ALPHA and cmp["ref_only"] > cmp["arm_only"])


def closure(s_arm, s_ref, n):
    """(S_arm - S_ref)/(N - S_ref) as a Fraction; None at A0 ceiling."""
    if n - s_ref <= 0:
        return None
    return Fraction(s_arm - s_ref, n - s_ref)


# ---------------------------------------------------------- pure: verdicts

def gddim_verdict(families):
    """families: {family: compare(arm=ddim, ref=ddpm)}. ADOPT_DDIM iff on
    EVERY family NOT unfavourable-to-ddim (p<0.05) AND pooled delta >=
    -5% of N; else KEEP_DDPM."""
    if not families:
        raise ValueError("gddim_verdict needs families")
    per = {}
    for fam, c in families.items():
        unf = unfavourable(c)
        drift_ok = Fraction(c["delta"]) >= -GDDIM_FRAC * c["n"]
        per[fam] = {"unfavourable": unf, "delta_ok": drift_ok,
                    "pass": bool(not unf and drift_ok)}
    ok = all(v["pass"] for v in per.values())
    return {"verdict": "ADOPT_DDIM" if ok else "KEEP_DDPM", "families": per}


def qa_target_verdict(cmp, per_seed):
    """Q-a on the target family. per_seed: {seed: (s_arm, s_ref)}.
    CLOSE: favourable p<0.05, closure >= 50%, every seed >= its A0.
    PARTIAL: favourable p<0.05 but closure < 50% or a seed below A0.
    NULL: p >= 0.05 (or not significant in either direction).
    HARM: unfavourable p<0.05."""
    if not per_seed:
        raise ValueError("qa_target_verdict needs per-seed counts")
    if unfavourable(cmp):
        return "HARM"
    if not favourable(cmp):
        return "NULL"
    cl = closure(cmp["s_arm"], cmp["s_ref"], cmp["n"])
    closure_ok = cl is not None and cl >= CLOSURE_MIN
    dominant = all(a >= r for a, r in per_seed.values())
    return "CLOSE" if (closure_ok and dominant) else "PARTIAL"


def regress_flag(cmp):
    """Unfavourable p<0.05 or pooled delta < -5% of N (also FORGET rule)."""
    return bool(unfavourable(cmp)
                or Fraction(cmp["delta"]) < -REGRESS_FRAC * cmp["n"])


def qa_arm_verdict(target_cmp, target_per_seed, other_cmps):
    """other_cmps: {family: compare} for the REGRESS families (F1, F3)."""
    base = qa_target_verdict(target_cmp, target_per_seed)
    reg = sorted(f for f, c in other_cmps.items() if regress_flag(c))
    label = base + ("+REGRESS(" + ",".join(reg) + ")" if reg else "")
    return {"base": base, "regress": reg, "label": label,
            "adoptable": bool(not reg and base in ("CLOSE",))}


def qb_verdict(cmp, per_seed):
    """ACQUIRED: pooled successes >= 50% of N, favourable p<0.05 vs A0,
    every seed strictly > its A0. PARTIAL: favourable p<0.05 but below one
    of those. NOT_ACQUIRED otherwise."""
    if not per_seed:
        raise ValueError("qb_verdict needs per-seed counts")
    if not favourable(cmp):
        return "NOT_ACQUIRED"
    pooled_ok = 2 * cmp["s_arm"] >= cmp["n"]
    seeds_ok = all(a > r for a, r in per_seed.values())
    return "ACQUIRED" if (pooled_ok and seeds_ok) else "PARTIAL"


def forget_flags(cmps):
    """cmps: {family: compare(carry, reference)} -> sorted regressing fams."""
    return sorted(f for f, c in cmps.items() if regress_flag(c))


def qb_label(verdict, forget):
    return verdict + ("+FORGET(" + ",".join(forget) + ")" if forget else "")


def k2_flag(base_verdicts):
    """Rung-level K2: A1, A2, A3 all NULL or HARM (base verdicts)."""
    for arm in ("A1", "A2", "A3"):
        if arm not in base_verdicts:
            raise ValueError(f"k2_flag needs arm {arm}")
    return all(base_verdicts[a] in ("NULL", "HARM")
               for a in ("A1", "A2", "A3"))


def k4_flag(n_success_raw, n_exploit):
    """K4: exploit share > 50% of an arm's successes."""
    return bool(n_success_raw > 0
                and Fraction(n_exploit, n_success_raw) > K4_EXPLOIT_SHARE)


def classify_failure(row, tol):
    """I7 taxonomy of a failed F2 row: C1 stage1 never completed
    (t_stage1 == -1); C2 stage1 done and final_dist > 2*tol; C3 stage1 done
    and final_dist <= 2*tol. Successful rows -> None."""
    if row["success"]:
        return None
    if row["t_stage1"] == -1:
        return "C1"
    return "C2" if row["final_dist"] > 2.0 * tol else "C3"


def taxonomy(items, tol):
    """items: [(row, is_exploit)]. Exploit-flagged raw successes are
    reported under 'EXPLOIT' (failures of the exploit-excluded view)."""
    out = {"C1": 0, "C2": 0, "C3": 0, "EXPLOIT": 0}
    for r, ex in items:
        cl = classify_failure(r, tol)
        if cl is None:
            if ex:
                out["EXPLOIT"] += 1
        else:
            out[cl] += 1
    return out


def curve_summary(points):
    """points: [(env_step, successes, n)] -> per-point fraction, final,
    peak, COLLAPSE iff peak - final >= 10 points (exact)."""
    if not points:
        raise ValueError("curve needs points")
    pts = sorted(points, key=lambda p: p[0])
    fr = [Fraction(s, n) for _, s, n in pts]
    final, peak = fr[-1], max(fr)
    return {"points": [{"env_step": st, "successes": s, "n": n,
                        "success": float(Fraction(s, n))}
                       for st, s, n in pts],
            "final": float(final), "peak": float(peak),
            "peak_step": pts[fr.index(peak)][0],
            "collapse": bool(peak - final >= COLLAPSE_FRAC)}


def census_summary(scene_succ, a0_success):
    """scene_succ: {key: (successes, K)}; a0_success: {key: bool} or None.
    In-support residual fraction = share of A0-failed scenes with
    pass@K > 0 (None when no A0 or A0 failed nothing)."""
    if not scene_succ:
        raise ValueError("empty census")
    pos = {k for k, (s, _) in scene_succ.items() if s > 0}
    tot_s = sum(s for s, _ in scene_succ.values())
    tot_n = sum(k for _, k in scene_succ.values())
    out = {"n_scenes": len(scene_succ), "pass_at_k_pos": len(pos),
           "pass_at_k_frac": len(pos) / len(scene_succ),
           "any_success": tot_s > 0, "p0": tot_s / tot_n,
           "successes": tot_s, "episodes": tot_n,
           "residual": None, "a0_failed": None, "a0_failed_in_support": None}
    if a0_success is not None:
        if set(a0_success) != set(scene_succ):
            raise ValueError("a0 and census cover different scenes")
        failed = [k for k, v in a0_success.items() if not v]
        ins = [k for k in failed if k in pos]
        out["a0_failed"] = len(failed)
        out["a0_failed_in_support"] = len(ins)
        out["residual"] = len(ins) / len(failed) if failed else None
    return out


# ----------------------------------------------------------- subcommands

def read_manifest(path):
    with open(path) as f:
        return json.load(f)


def write_out(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)


def cmd_gddim(a):
    m = read_manifest(a.manifest)
    fams = sorted({f for s in m.values() for f in s})
    pooled, per_seed_out = {}, {}
    for fam in fams:
        ddim, ddpm, ps = {}, {}, {}
        for seed, fm in sorted(m.items()):
            if fam not in fm:
                raise ValueError(f"seed {seed} lacks family {fam}")
            cd = load_cell(fm[fam]["ddim"], False)
            cp = load_cell(fm[fam]["ddpm"], False)
            if set(cd) != set(cp):
                raise ValueError(f"{seed}/{fam}: scene sets differ")
            c = compare(to_bool(pool({seed: cd}), view_raw),
                        to_bool(pool({seed: cp}), view_raw))
            agree = sum(1 for s in cd if cd[s]["raw"] == cp[s]["raw"])
            c["agree"] = agree
            c["agree_frac"] = agree / len(cd)
            ps[seed] = c
            ddim.update(to_bool(pool({seed: cd}), view_raw))
            ddpm.update(to_bool(pool({seed: cp}), view_raw))
        pc = compare(ddim, ddpm)
        pc["agree"] = sum(1 for k in ddim if ddim[k] == ddpm[k])
        pc["agree_frac"] = pc["agree"] / pc["n"]
        pooled[fam] = pc
        per_seed_out[fam] = ps
    v = gddim_verdict(pooled)
    write_out(a.out, {"verdict": v["verdict"], "gate": v["families"],
                      "pooled": pooled, "per_seed": per_seed_out,
                      "convention": "arm=ddim ref=ddpm"})
    print("G-DDIM:", v["verdict"])


def cmd_census(a):
    m = read_manifest(a.manifest)
    scene, a0, per_seed = {}, {}, {}
    for seed, sm in sorted(m.items()):
        sc, a0s = {}, None
        salts = sorted(k for k in sm if k != A0_KEY)
        if not salts:
            raise ValueError(f"seed {seed}: no salts")
        for salt in salts:
            cell = load_cell(sm[salt], False)
            for sid, rec in cell.items():
                s, k = sc.get(sid, (0, 0))
                sc[sid] = (s + int(rec["raw"]), k + 1)
        if A0_KEY in sm:
            a0s = {sid: rec["raw"]
                   for sid, rec in load_cell(sm[A0_KEY], False).items()}
        per_seed[seed] = census_summary(sc, a0s)
        per_seed[seed]["K"] = len(salts)
        scene.update({(seed, sid): v for sid, v in sc.items()})
        if a0s is not None:
            a0.update({(seed, sid): v for sid, v in a0s.items()})
    have_a0 = len(a0) == len(scene)
    pooled = census_summary(scene, a0 if have_a0 else None)
    write_out(a.out, {
        "pooled": pooled, "per_seed": per_seed,
        "per_scene": {f"{s}/{sid}": {"successes": v[0], "K": v[1]}
                      for (s, sid), v in sorted(scene.items())}})
    print("census residual:", pooled["residual"], "p0:", pooled["p0"])


def arm_views(arm_seeds, fam, with_exploit):
    """-> (pooled raw bools, pooled excl bools, exploit stats, rows)."""
    cells = {}
    for seed, fm in arm_seeds.items():
        if fam not in fm:
            raise ValueError(f"seed {seed} lacks family {fam}")
        cells[seed] = load_cell(fm[fam], with_exploit)
    p = pool(cells)
    return p


def cmp_pair(arm_p, ref_p, view):
    ab, rb = to_bool(arm_p, view), to_bool(ref_p, view)
    return compare(ab, rb), per_seed_counts(ab, rb)


def cmd_qa(a):
    m = read_manifest(a.manifest)
    target = a.target
    others = [f for f in a.regress_families.split(",") if f]
    if "A0" not in m:
        raise ValueError("manifest needs arm A0")
    fams = [target] + others
    pools = {arm: {f: arm_views(sd, f, True) for f in fams}
             for arm, sd in m.items()}
    for arm in m:
        if set(m[arm]) != set(m["A0"]):
            raise ValueError(f"arm {arm} seeds differ from A0")
    from toy_wm.world.constants import CONSTANTS
    tol = CONSTANTS.tol_success
    out = {"target": target, "regress_families": others, "arms": {}}
    base_verdicts = {}
    for arm in sorted(m):
        if arm == "A0":
            continue
        res = {"exploit": {}}
        for view_name, view in (("excl", view_excl), ("raw", view_raw)):
            tc, tps = cmp_pair(pools[arm][target], pools["A0"][target], view)
            oc = {f: cmp_pair(pools[arm][f], pools["A0"][f], view)[0]
                  for f in others}
            v = qa_arm_verdict(
                tc, {s: (x[0], x[1]) for s, x in tps.items()}, oc)
            cl = closure(tc["s_arm"], tc["s_ref"], tc["n"])
            res[view_name] = {
                "verdict": v, "target": tc,
                "closure": None if cl is None else float(cl),
                "per_seed": {s: {"arm": x[0], "a0": x[1], "n": x[2]}
                             for s, x in tps.items()},
                "others": oc}
        for f in fams:
            raw = sum(1 for r in pools[arm][f].values() if r["raw"])
            ex = sum(1 for r in pools[arm][f].values()
                     if r["raw"] and r["exploit"])
            res["exploit"][f] = {"raw_successes": raw, "exploit": ex,
                                 "K4_halt": k4_flag(raw, ex)}
        tp = pools[arm][target]
        res["taxonomy"] = taxonomy(
            [(r["row"], r["exploit"]) for r in tp.values()], tol)
        base_verdicts[arm] = res["excl"]["verdict"]["base"]
        out["arms"][arm] = res
    tp0 = pools["A0"][target]
    out["a0_taxonomy"] = taxonomy(
        [(r["row"], r["exploit"]) for r in tp0.values()], tol)
    out["taxonomy_tol"] = tol
    contrasts = {}
    for name, (x, y) in {"A1vsA0": ("A1", "A0"), "A2vsA1": ("A2", "A1"),
                         "A2vsA3": ("A2", "A3")}.items():
        if x in pools and y in pools:
            c, ps = cmp_pair(pools[x][target], pools[y][target], view_excl)
            contrasts[name] = {"cmp": c, "favourable": favourable(c),
                               "unfavourable": unfavourable(c)}
    out["mechanism_contrasts"] = contrasts
    out["K2"] = (k2_flag(base_verdicts)
                 if all(x in base_verdicts for x in ("A1", "A2", "A3"))
                 else None)
    out["verdicts"] = {arm: out["arms"][arm]["excl"]["verdict"]["label"]
                       for arm in out["arms"]}
    write_out(a.out, out)
    print("Q-a:", out["verdicts"], "K2:", out["K2"])


def cmd_qb(a):
    m = read_manifest(a.manifest)
    out = {"families": {}, "forget": {}}
    fam_verdicts = {}
    forget_cmps = {}
    for fam, d in m["forget"].items() if "forget" in m else []:
        cp = pool({s: load_cell(x, True) for s, x in d["carry"].items()})
        rp = pool({s: load_cell(x, True) for s, x in d["ref"].items()})
        c, _ = cmp_pair(cp, rp, view_excl)
        forget_cmps[fam] = c
        out["forget"][fam] = {"cmp": c, "regress": regress_flag(c),
                              "ref": d.get("ref_name")}
    fl = forget_flags(forget_cmps)
    for fam, d in m["families"].items():
        ap = pool({s: load_cell(x, True) for s, x in d["arm"].items()})
        zp = pool({s: load_cell(x, True) for s, x in d["a0"].items()})
        res = {}
        for vn, view in (("excl", view_excl), ("raw", view_raw)):
            c, ps = cmp_pair(ap, zp, view)
            ps2 = {s: (x[0], x[1]) for s, x in ps.items()}
            v = qb_verdict(c, ps2)
            res[vn] = {"verdict": v, "cmp": c,
                       "per_seed": {s: {"arm": x[0], "a0": x[1], "n": x[2]}
                                    for s, x in ps.items()}}
        res["label"] = qb_label(res["excl"]["verdict"], fl)
        fam_verdicts[fam] = res["label"]
        out["families"][fam] = res
    out["forget_families"] = fl
    out["verdicts"] = fam_verdicts
    write_out(a.out, out)
    print("Q-b:", fam_verdicts)


def cmd_curve(a):
    m = read_manifest(a.manifest)
    out = {}
    for run, pts in sorted(m.items()):
        series = []
        for step, d in pts:
            cell = load_cell(d, a.exclude_exploit)
            view = view_excl if a.exclude_exploit else view_raw
            series.append((step, sum(1 for r in cell.values() if view(r)),
                           len(cell)))
        out[run] = curve_summary(series)
    write_out(a.out, {"exclude_exploit": a.exclude_exploit, "runs": out})
    print("curve collapse:", [r for r, v in out.items() if v["collapse"]])


def main():
    p = argparse.ArgumentParser(description="R6 read/verdict layer")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("gddim", cmd_gddim), ("census", cmd_census),
                     ("qa", cmd_qa), ("qb", cmd_qb), ("curve", cmd_curve)):
        s = sub.add_parser(name)
        s.add_argument("--manifest", required=True)
        s.add_argument("--out", required=True)
        if name == "qa":
            s.add_argument("--target", default="F2")
            s.add_argument("--regress-families", default="F1,F3")
        if name == "curve":
            s.add_argument("--exclude-exploit", action="store_true")
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
