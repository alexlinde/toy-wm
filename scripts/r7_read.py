"""R7 read/verdict layer (design 2026-11-10_r7_design.md sections 3.2-3.4).
Every verdict is a PURE function of counts; the subcommands only load eval
dirs named by a JSON manifest and feed them. Reuses r6_read (load_cell,
view_excl, compare, closure, favourable, regress_flag, qa_arm_verdict,
classify_failure, taxonomy, k4_flag). Verdicts are on EXPLOIT-EXCLUDED
successes. Pooled scenes are keyed (seed, scene_id).

Manifests are the r6 qa shape {arm: {seed: {family: eval_dir}}} with the
reference arm under a reserved key:

  qg : {"ref": {seed: {fam: dir}}, "<arm>": {seed: {fam: dir}}, ...}
       ref = base+ (paired, same scenes); families F1,F2,F3,TF1,TF2
       (+ F4 when every arm/seed carries it: amendment #2(ii), REGRESS
       families become F1,F3,F4).
       Per arm: Q-g(a) (r6 qa logic, target F2, REGRESS families), Q-e
       endgame closure over ref's F2 C3 failures, Q-g(b) per TF family,
       taxonomies, exploit counts, K2.
  qd : {"ref": base+ dirs, "rl": Phase-2 policy dirs, "<dist>": distilled
       arm dirs (D1, D2, ...)}; families F1,F2,F3 plus any TF families.
       --required-families names the Q-d families (F2 + ACQUIRED TFs).
       F4 (amendment #2(iii), when every arm/seed carries it) is decided
       by rule, never named: RL gain (rl vs ref favourable p<0.05) ->
       F4 is a required retention family; else F4 is a REGRESS family
       (distilled vs base+).
  p1 : {"a0": united_nt dirs, "bstar": B* dirs, "bstarpos": B*pos dirs
       (optional)}; families F1,F2,F3. bstar is compared with a0 (P1
       REGRESS flags); bstarpos is compared with bstar (selection).
       If B* fails P1 the base is united_nt (K1) and B*pos is not
       considered.
       Amendment #2(i): with "bstar4" (F1,F2,F3,F4) and "t3ref" (the R4.5
       t3_ssm_aux F4 reference under DDIM-10; F4 only, same seed keys),
       the selection is select_base4 (B*4 vs B*); bstarpos and bstar4
       together are refused (no rule covers both).

Reads eval dirs only; writes only --out.
"""

import argparse
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import r6_read as r6  # noqa: E402

QE_CLOSURE_MIN = Fraction(1, 2)       # Q-e: share of base C3 failures solved
TF_SEED_MIN = Fraction(4, 36)         # Q-g(b): per-seed success floor
TF_SEEDS_REQUIRED = 2                 # ... on >= 2 of 3 seeds
RETENTION_MIN = Fraction(3, 4)        # Q-d: (D - base)/(RL - base)
K2_CLOSURE_MAX = Fraction(1, 4)       # K2: closure below this on all fams
GATE_FAMILIES = ("F1", "F2", "F3")
REGRESS_FAMILIES = ("F1", "F3")
F4 = "F4"                             # amendment #2: commanded marker
TF_FAMILIES = ("TF1", "TF2")
REF_KEY = "ref"


# ---------------------------------------------------------- pure: verdicts

def endgame_closure(base_c3_scenes, arm_success):
    """Q-e. base_c3_scenes: set of (seed, scene_id) the reference failed
    with class C3. arm_success: {(seed, scene_id): bool} (exploit-excluded).
    PASS iff closure >= 1/2 exactly; NA if the base has no C3 scenes."""
    missing = sorted(str(k) for k in base_c3_scenes if k not in arm_success)
    if missing:
        raise ValueError(f"arm lacks C3 scenes: {missing[:3]}")
    n = len(base_c3_scenes)
    solved = sum(1 for k in base_c3_scenes if arm_success[k])
    if n == 0:
        return {"verdict": "NA", "closure": None, "solved": 0, "n_c3": 0}
    cl = Fraction(solved, n)
    return {"verdict": "PASS" if cl >= QE_CLOSURE_MIN else "FAIL",
            "closure": float(cl), "solved": solved, "n_c3": n}


def tf_acquisition_verdict(per_seed, pooled_cmp):
    """Q-g(b). per_seed: {seed: (arm_succ, n)}; pooled_cmp: r6 compare
    (arm vs reference). ACQUIRED: favourable p<0.05 and per-seed
    succ/n >= 4/36 on >= 2 seeds. PARTIAL: favourable but fewer seeds.
    NOT_ACQUIRED otherwise."""
    if not per_seed:
        raise ValueError("tf_acquisition_verdict needs per-seed counts")
    seeds_ok = sum(1 for s, n in per_seed.values()
                   if n > 0 and Fraction(s, n) >= TF_SEED_MIN)
    if not r6.favourable(pooled_cmp):
        return "NOT_ACQUIRED"
    return "ACQUIRED" if seeds_ok >= TF_SEEDS_REQUIRED else "PARTIAL"


def retention_verdict(base, rl, dist):
    """Q-d per family; base/rl/dist pooled successes. PASS iff rl > base
    and (dist-base)/(rl-base) >= 3/4; NA iff rl <= base; else FAIL."""
    if rl <= base:
        return {"verdict": "NA", "ratio": None}
    ratio = Fraction(dist - base, rl - base)
    return {"verdict": "PASS" if ratio >= RETENTION_MIN else "FAIL",
            "ratio": float(ratio)}


def qd_verdict(per_family_results, required_families, regress_flags):
    """Rung-level Q-d. per_family_results: {fam: retention_verdict dict or
    verdict string}; regress_flags: {fam: bool} (distilled vs base+).
    PASS iff every required family PASSes (NA counts as not passing) and
    no REGRESS on F1/F3."""
    if not required_families:
        raise ValueError("qd_verdict needs required families")
    for f in required_families:
        if f not in per_family_results:
            raise ValueError(f"missing retention result for {f}")
    for f in REGRESS_FAMILIES:
        if f not in regress_flags:
            raise ValueError(f"missing regress flag for {f}")

    def v(x):
        return x["verdict"] if isinstance(x, dict) else x
    failing = sorted(f for f in required_families
                     if v(per_family_results[f]) != "PASS")
    reg = sorted(f for f in regress_flags if regress_flags[f])
    return {"verdict": "PASS" if not failing and not reg else "FAIL",
            "failing_families": failing, "regress": reg}


def qd_f4_role(gain_cmp):
    """Amendment #2(iii). gain_cmp: compare(rl, base+) on F4 (exploit-
    excluded). An RL gain = favourable p<0.05 (the bar a TF family needs
    to become a Q-d family) -> "retention" (F4 joins the required
    families, >= 3/4 of the gain); otherwise "regress" (F4 is only
    checked for no REGRESS, distilled vs base+)."""
    return "retention" if r6.favourable(gain_cmp) else "regress"


def k2_stop(f_cmps):
    """Phase-2 K2. f_cmps: {F1,F2,F3: compare(arm, ref)}. Stop iff on ALL
    three there is NO FAVOURABLE MOVE: not (favourable with p < 0.05) and
    closure < 1/4. A significant LOSS is "no favourable move" and does not
    block the stop (design §3.3). A ceiling reference (closure None)
    counts as no closure."""
    for f in GATE_FAMILIES:
        if f not in f_cmps:
            raise ValueError(f"k2_stop needs {f}")
    for c in (f_cmps[f] for f in GATE_FAMILIES):
        if c["p"] < r6.ALPHA and c["s_arm"] > c["s_ref"]:
            return False
        cl = r6.closure(c["s_arm"], c["s_ref"], c["n"])
        if cl is not None and cl >= K2_CLOSURE_MAX:
            return False
    return True


def p1_pass(regress_flags):
    """P1: no REGRESS on F1/F2/F3. regress_flags: {fam: bool}."""
    for f in GATE_FAMILIES:
        if f not in regress_flags:
            raise ValueError(f"p1_pass needs {f}")
    return not any(regress_flags[f] for f in GATE_FAMILIES)


def select_base(bstar, bstarpos):
    """Phase-2 base. bstar: {"regress_flags": {F1,F2,F3: bool}} (vs A0).
    bstarpos: None, or {"f2_cmp": compare(B*pos, B*) on F2,
    "regress_flags": {F1,F3: bool} (vs B*)}. K1: B* fails P1 -> united_nt.
    B*pos iff F2 favourable p<0.05 and no REGRESS, else B*."""
    if not p1_pass(bstar["regress_flags"]):
        return {"base": "united_nt", "reason": "K1: B* fails P1"}
    if bstarpos is None:
        return {"base": "B*", "reason": "no B*pos arm"}
    reg = sorted(f for f in REGRESS_FAMILIES
                 if bstarpos["regress_flags"][f])
    if reg:
        return {"base": "B*", "reason": "B*pos REGRESS " + ",".join(reg)}
    if not r6.favourable(bstarpos["f2_cmp"]):
        return {"base": "B*", "reason": "B*pos F2 not favourable"}
    return {"base": "B*pos", "reason": "B*pos F2 favourable, no REGRESS"}


def select_base4(bstar, bstar4, f4_ref_cmp):
    """Amendment #2(i) Phase-2 base, B*4 vs B*.
    bstar: {"regress_flags": {F1,F2,F3: bool}} (B* vs A0).
    bstar4: {"regress_flags_vs_a0": {F1,F2,F3: bool},
             "regress_flags_vs_bstar": {F1,F2,F3: bool}}.
    f4_ref_cmp: compare(B*4, t3ref) on F4 (DDIM-10, heldout marker).
    B*4 iff P1-pass on F1-F3 vs A0 AND no REGRESS on F1-F3 vs B* AND F4
    non-inferior to t3ref (NOT the REGRESS rule: unfavourable p<0.05 or
    pooled delta < -5% of N). Otherwise the F1-F3 base: B*, or united_nt
    under K1 (B* fails P1); F4 then drops to R8."""
    for key in ("regress_flags_vs_a0", "regress_flags_vs_bstar"):
        for f in GATE_FAMILIES:
            if f not in bstar4[key]:
                raise ValueError(f"select_base4 needs {key}[{f}]")
    fallback = ("B*" if p1_pass(bstar["regress_flags"]) else "united_nt")
    why = []
    if not p1_pass(bstar4["regress_flags_vs_a0"]):
        why.append("B*4 fails P1 vs A0 (REGRESS " + ",".join(
            f for f in GATE_FAMILIES
            if bstar4["regress_flags_vs_a0"][f]) + ")")
    reg = [f for f in GATE_FAMILIES if bstar4["regress_flags_vs_bstar"][f]]
    if reg:
        why.append("B*4 REGRESS vs B* " + ",".join(reg))
    if r6.regress_flag(f4_ref_cmp):
        why.append("B*4 F4 inferior to t3ref")
    if why:
        return {"base": fallback, "f4": "R8", "reason": "; ".join(why)}
    return {"base": "B*4", "f4": "R7",
            "reason": "B*4 P1-pass, no REGRESS vs B*, F4 non-inferior"}


# ----------------------------------------------------------- subcommands

def pools_for(arm_seeds, fams):
    return {f: r6.arm_views(arm_seeds, f, True) for f in fams}


def excl_cmp(arm_pool, ref_pool):
    return r6.cmp_pair(arm_pool, ref_pool, r6.view_excl)


def f4_present(m, arms):
    """True iff every seed of every named arm carries F4; False iff none
    does; a partial F4 manifest fails loudly."""
    has = [F4 in fm for arm in arms for fm in m[arm].values()]
    if any(has) and not all(has):
        raise ValueError("F4 present for some arms/seeds but not all: "
                         + ",".join(arms))
    return all(has)


def check_seeds(m, ref_key):
    for arm in m:
        if set(m[arm]) != set(m[ref_key]):
            raise ValueError(f"arm {arm} seeds differ from {ref_key}")


def exploit_stats(pool):
    raw = sum(1 for r in pool.values() if r["raw"])
    ex = sum(1 for r in pool.values() if r["raw"] and r["exploit"])
    return {"raw_successes": raw, "exploit": ex,
            "K4_halt": r6.k4_flag(raw, ex)}


def tax(pool, tol):
    return r6.taxonomy([(r["row"], r["exploit"]) for r in pool.values()],
                       tol)


def tol_success():
    from toy_wm.world.constants import CONSTANTS
    return CONSTANTS.tol_success


def cmd_qg(a):
    m = r6.read_manifest(a.manifest)
    if REF_KEY not in m:
        raise ValueError(f"manifest needs arm {REF_KEY}")
    check_seeds(m, REF_KEY)
    regress_fams = list(REGRESS_FAMILIES)
    fams = list(GATE_FAMILIES) + list(TF_FAMILIES)
    if f4_present(m, list(m)):
        regress_fams.append(F4)
        fams.append(F4)
    pools = {arm: pools_for(sd, fams) for arm, sd in m.items()}
    tol = tol_success()
    ref = pools[REF_KEY]
    c3 = {k for k, r in ref["F2"].items()
          if r["row"]["success"] is False
          and r6.classify_failure(r["row"], tol) == "C3"}
    out = {"ref_taxonomy": tax(ref["F2"], tol), "taxonomy_tol": tol,
           "regress_families": regress_fams,
           "ref_exploit": {f: exploit_stats(ref[f]) for f in fams},
           "arms": {}}
    for arm in sorted(m):
        if arm == REF_KEY:
            continue
        p = pools[arm]
        tc, tps = excl_cmp(p["F2"], ref["F2"])
        oc = {f: excl_cmp(p[f], ref[f])[0] for f in regress_fams}
        qa = r6.qa_arm_verdict(
            tc, {s: (x[0], x[1]) for s, x in tps.items()}, oc)
        cl = r6.closure(tc["s_arm"], tc["s_ref"], tc["n"])
        qe = endgame_closure(c3, r6.to_bool(p["F2"], r6.view_excl))
        tf = {}
        for f in TF_FAMILIES:
            c, ps = excl_cmp(p[f], ref[f])
            tf[f] = {"verdict": tf_acquisition_verdict(
                         {s: (x[0], x[2]) for s, x in ps.items()}, c),
                     "cmp": c,
                     "per_seed": {s: {"arm": x[0], "ref": x[1], "n": x[2]}
                                  for s, x in ps.items()}}
        fc = {f: oc[f] for f in REGRESS_FAMILIES}       # K2: F1-F3 only
        fc["F2"] = tc
        out["arms"][arm] = {
            "qg_a": {"verdict": qa, "target": tc,
                     "closure": None if cl is None else float(cl),
                     "others": oc,
                     "per_seed": {s: {"arm": x[0], "ref": x[1], "n": x[2]}
                                  for s, x in tps.items()}},
            "qe": qe, "qg_b": tf,
            "taxonomy": tax(p["F2"], tol),
            "exploit": {f: exploit_stats(p[f]) for f in fams},
            "K2": k2_stop(fc)}
    out["verdicts"] = {
        arm: {"qg_a": v["qg_a"]["verdict"]["label"], "qe": v["qe"]["verdict"],
              "qg_b": {f: x["verdict"] for f, x in v["qg_b"].items()},
              "K2": v["K2"]}
        for arm, v in out["arms"].items()}
    r6.write_out(a.out, out)
    print("Q-g:", out["verdicts"])


def pooled_successes(pool):
    return sum(1 for r in pool.values() if r6.view_excl(r))


def cmd_qd(a):
    m = r6.read_manifest(a.manifest)
    for k in (REF_KEY, "rl"):
        if k not in m:
            raise ValueError(f"manifest needs {k}")
    required = [f for f in a.required_families.split(",") if f]
    if F4 in required:
        raise ValueError("F4's Q-d role is decided by rule (amendment "
                         "#2(iii)); do not name it in --required-families")
    check_seeds(m, REF_KEY)
    regress_fams = list(REGRESS_FAMILIES)
    has_f4 = f4_present(m, list(m))
    fams = sorted(set(GATE_FAMILIES) | set(required)
                  | ({F4} if has_f4 else set()))
    pools = {arm: pools_for(sd, fams) for arm, sd in m.items()}
    f4_info = None
    if has_f4:
        gain = excl_cmp(pools["rl"][F4], pools[REF_KEY][F4])[0]
        role = qd_f4_role(gain)
        f4_info = {"role": role, "rl_vs_base": gain}
        if role == "retention":
            required.append(F4)
        else:
            regress_fams.append(F4)
    out = {"required_families": required, "regress_families": regress_fams,
           "f4": f4_info, "arms": {}}
    for arm in sorted(m):
        if arm in (REF_KEY, "rl"):
            continue
        ret = {f: retention_verdict(pooled_successes(pools[REF_KEY][f]),
                                    pooled_successes(pools["rl"][f]),
                                    pooled_successes(pools[arm][f]))
               for f in fams}
        for f in fams:
            ret[f].update({"base": pooled_successes(pools[REF_KEY][f]),
                           "rl": pooled_successes(pools["rl"][f]),
                           "dist": pooled_successes(pools[arm][f])})
        cmps = {f: excl_cmp(pools[arm][f], pools[REF_KEY][f])[0]
                for f in regress_fams}
        flags = {f: r6.regress_flag(c) for f, c in cmps.items()}
        v = qd_verdict(ret, required, flags)
        out["arms"][arm] = {"qd": v, "retention": ret, "vs_base": cmps,
                            "exploit": {f: exploit_stats(pools[arm][f])
                                        for f in fams}}
    out["verdicts"] = {arm: v["qd"]["verdict"]
                       for arm, v in out["arms"].items()}
    r6.write_out(a.out, out)
    print("Q-d:", out["verdicts"])


def cmd_p1(a):
    m = r6.read_manifest(a.manifest)
    for k in ("a0", "bstar"):
        if k not in m:
            raise ValueError(f"manifest needs {k}")
    check_seeds(m, "a0")
    fams = list(GATE_FAMILIES)
    if "bstar4" in m and "bstarpos" in m:
        raise ValueError("p1: bstar4 and bstarpos together (no rule)")
    if ("bstar4" in m) != ("t3ref" in m):
        raise ValueError("p1: bstar4 and t3ref come together")
    pools = {arm: pools_for(sd, fams) for arm, sd in m.items()
             if arm != "t3ref"}
    tol = tol_success()
    cmps = {f: excl_cmp(pools["bstar"][f], pools["a0"][f])[0] for f in fams}
    flags = {f: r6.regress_flag(c) for f, c in cmps.items()}
    out = {"taxonomy_tol": tol,
           "bstar": {"vs_a0": cmps, "regress_flags": flags,
                     "p1_pass": p1_pass(flags),
                     "f2_paired": cmps["F2"],
                     "taxonomy": tax(pools["bstar"]["F2"], tol),
                     "exploit": {f: exploit_stats(pools["bstar"][f])
                                 for f in fams}},
           "a0_taxonomy": tax(pools["a0"]["F2"], tol)}
    pos = None
    if "bstarpos" in m:
        check_seeds(m, "bstar")
        pc = {f: excl_cmp(pools["bstarpos"][f], pools["bstar"][f])[0]
              for f in fams}
        pos = {"f2_cmp": pc["F2"],
               "regress_flags": {f: r6.regress_flag(pc[f])
                                 for f in REGRESS_FAMILIES}}
        out["bstarpos"] = {"vs_bstar": pc, **{
            k: v for k, v in pos.items() if k != "f2_cmp"},
            "taxonomy": tax(pools["bstarpos"]["F2"], tol)}
    out["selection"] = select_base({"regress_flags": flags}, pos)
    if "bstar4" in m:
        f4p = {arm: pools_for(m[arm], [F4])[F4] for arm in ("bstar4",
                                                             "t3ref")}
        va0 = {f: excl_cmp(pools["bstar4"][f], pools["a0"][f])[0]
               for f in fams}
        vbs = {f: excl_cmp(pools["bstar4"][f], pools["bstar"][f])[0]
               for f in fams}
        f4c = excl_cmp(f4p["bstar4"], f4p["t3ref"])[0]
        b4 = {"regress_flags_vs_a0": {f: r6.regress_flag(c)
                                      for f, c in va0.items()},
              "regress_flags_vs_bstar": {f: r6.regress_flag(c)
                                         for f, c in vbs.items()}}
        out["bstar4"] = {"vs_a0": va0, "vs_bstar": vbs, **b4,
                         "f4_vs_t3ref": f4c,
                         "f4_regress": r6.regress_flag(f4c),
                         "taxonomy": tax(pools["bstar4"]["F2"], tol),
                         "exploit": {f: exploit_stats(pools["bstar4"][f])
                                     for f in fams},
                         "f4_exploit": {k: exploit_stats(v)
                                        for k, v in f4p.items()}}
        out["selection"] = select_base4({"regress_flags": flags}, b4, f4c)
    r6.write_out(a.out, out)
    print("P1:", out["bstar"]["p1_pass"], "base:", out["selection"])


def main():
    p = argparse.ArgumentParser(description="R7 read/verdict layer")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("qg", cmd_qg), ("qd", cmd_qd), ("p1", cmd_p1)):
        s = sub.add_parser(name)
        s.add_argument("--manifest", required=True)
        s.add_argument("--out", required=True)
        if name == "qd":
            s.add_argument("--required-families", default="F2")
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
