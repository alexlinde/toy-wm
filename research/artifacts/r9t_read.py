"""R9 amendment #44 read: the registered bars of the stacking fine-tune, from the box session's
censuses. Written from the design text before any data of the session existed.

usage (RUN_ROOT = the pulled runs/r9t; CTL_ROOT = the controls' censuses, runs/r9t/census_ctl):
  python research/artifacts/r9t_read.py --root RUN_ROOT --ctl-root CTL_ROOT --arms stk40,stk100 \
      --out FILE.json --bars 48 --expect registered
  --arms stk40 (or stk100) reads one arm while the other still runs.
  --expect FILE.json: {census: scene count} for all fifteen censuses, for a dry run on trimmed
  suites only.

Layout read (r9t_chain.sh's): RUN_ROOT/census/<arm>_s<k>/<census>/index.json for the arms
asked for (stk40_s0..2, stk100_s0..2), CTL_ROOT/ft_ped_s<k>/<census>/index.json for the
controls (the ten existing censuses; the controls cannot be asked to stack). Rows: truth.rows
(scene_id, scene_hash, success, heldout, band, termination). The onped episode files
<episode_id>.npz are opened for the reported onped split only (priv_state: evaluation truth).

Censuses. Existing ten (r9p's): heldout, nearmiss, disturbed, arr_onped, arr_ontile,
arr_parked, arr_top, arr_under, arr_occupied, arr_wall. Stack five (the stack suite, 600
scenes): stack, stack_dist (r9m's disturbance flags), stack_arr_parked, stack_arr_wall,
stack_arr_onped.

Loud failures: a missing census of an asked arm or of a control; a scene count that is not the
expected one; an index whose episodes and truth rows differ in number; a census whose recorded
suite / arrangement / disturbance is not the one its name says; censuses of different worlds
(constants_hash); two policies with different scene lists on a census (no arm is paired with its
control, nor pooled with another seed, on other scenes); a missing onped episode file.

Bars (#44, quoted in RULES), each arm:
  STACKING: the stack census delivered on at least 90% of its 600 scenes, every seed.
  NO REGRESSION, against ft_ped_s<k> scene for scene, on four row sets: trained rows (the
    held-out census's rows of trained pairings), never-demonstrated rows (its rows of the four
    never-trained pairings), near-miss starts (the near-miss census, every row, as r9p_read
    pairs it) and pedestal starts (arr_onped, every row): pooled over the three seeds (the
    gained and lost counts summed over the seed pairs, r9m_read.pool) not lower by more than
    1.0 point (exactly -1.0 passes), and no paired test significant against the new arm: none
    of the three per-seed tests and not the pooled one lower at p < 0.05 (exact McNemar,
    TWO-SIDED as in r9p_read / r9m_read; "against the arm" = more scenes lost than gained).
  (--bars 48, amendment #48, added before stk100 or the runs/r9u arms were read: the per-seed
    clause of NO REGRESSION at p < 0.05 / 12, the pooled clauses unchanged; UNSTACKING on
    arr_top, all rows, against ft_ped: pooled not lower by more than 2.0 points and no seed
    lower by more than 5.0 points; MEETS ALL = stacking + corrected no-regression +
    unstacking. #44's no-regression verdict is printed next to the corrected one. The
    adoption line across roots is drawn outside the reader. The shipped seed, printed per
    arm: the median of the three by trained rows of the held-out census, ties to the lower
    seed among those holding the median count.)
  ADOPTION (--bars 44): stk40 if it meets both; otherwise stk100 if it does; otherwise neither (#44's
    fallback: one more round if the budget allows, else nothing adopted)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_read as R  # noqa: E402  (exact McNemar, pairing, pooling, row loading: reused)
import r9p_read as P  # noqa: E402  (the onped split classifier: reused)

ALPHA = R.ALPHA
SEEDS = (0, 1, 2)
ARMS = ("stk40", "stk100")
CONTROL = "ft_ped"
EXISTING = P.CENSUSES                         # r9p's ten
STACK = ("stack", "stack_dist", "stack_arr_parked", "stack_arr_wall", "stack_arr_onped")
CENSUSES = EXISTING + STACK
ONPED = P.ONPED
DISTURB_FLAG = "--shake-count"                # r9m's DISTURB flags (shake + perturb groups)
SUITE_OF = {**{c: "suite_f5_heldout_v1" for c in EXISTING}, "nearmiss": "suite_f5_recovery_v1",
            **{c: "suite_f5_stack_v1" for c in STACK}}
ARRANGE_OF = {**{c: c[4:] for c in EXISTING if c.startswith("arr_")},
              **{c: c[10:] for c in STACK if c.startswith("stack_arr_")}}
DISTURBED = ("disturbed", "stack_dist")
# feasible scenes per census on the full suites: r9p's ten (unchanged under world v6: counted
# by applying every arrangement to the held-out suite without a policy, 2026-11-23, at
# ad39854); the stack suite's 600 for the plain and disturbed stack censuses; the arranged
# stack starts counted the same way on the stack suite (parked 542, wall 348, onped 600)
REGISTERED_SCENES = {**P.REGISTERED_SCENES, "stack": 600, "stack_dist": 600,
                     "stack_arr_parked": 542, "stack_arr_wall": 348, "stack_arr_onped": 600}
STACK_BAR_PCT = 90.0
NOREG_POINTS = 1.0
UNSTACK_POOLED, UNSTACK_SEED = 2.0, 5.0      # #48
TOP = "arr_top"
BAR_ROWS = (("trained rows", "heldout", "trained"),
            ("never-demonstrated rows", "heldout", "heldout"),
            ("near-miss starts", "nearmiss", "all"),
            ("pedestal starts", ONPED, "all"))

RULES = {
    "STACKING": "#44: stacking: at least 90% on 600 fresh stack scenes per seed.",
    "NO REGRESSION": "#44: no regression: trained rows, never-demonstrated rows, near-miss starts "
                     "and pedestal starts each not lower than `ft_ped` by more than 1.0 point "
                     "pooled, and no paired test significant against the new arm at p < 0.05 "
                     "(read: the three per-seed and the pooled exact McNemar tests, two-sided; "
                     "against = more lost than gained).",
    "UNSTACKING": "#48: unstacking bar (census `arr_top`, all rows, against `ft_ped`): pooled not "
                  "lower by more than 2.0 points, and no seed lower by more than 5.0 points.",
    "NO REGRESSION #48": "#48: for every arm from here on the per-seed clause is p < 0.05 / 12 "
                         "(Bonferroni over the twelve per-seed tests); the pooled clauses are "
                         "unchanged.",
    "SHIPPED SEED": "#48: the shipped seed is the median of the three by trained rows.",
    "ADOPTION": "#44: adoption: `stk40` if it meets both, otherwise `stk100` if it does; otherwise "
                "one more round with takeover episodes on stack scenes if the budget line allows; "
                "otherwise nothing is adopted and the page stays at `wm-v1`.",
}


# ---------------------------------------------------------------- loading
def load_expected(spec: str) -> dict:
    if spec == "registered":
        return dict(REGISTERED_SCENES)
    exp = R.load_json(spec)
    if set(exp) != set(CENSUSES):
        raise SystemExit(f"--expect {spec}: keys {sorted(exp)} are not the fifteen censuses")
    return {c: int(exp[c]) for c in CENSUSES}


def parse_arms(s: str) -> tuple:
    arms = tuple(x for x in s.split(",") if x)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise SystemExit(f"--arms {s!r}: distinct arms from {ARMS}")
    return tuple(a for a in ARMS if a in arms)


def check_recorded(idx: dict, c: str, p: str) -> None:
    """the census is the one its name says: suite, arrangement, disturbance"""
    suite = os.path.basename(str(idx.get("suite")))
    if not suite.startswith(SUITE_OF[c]):
        raise SystemExit(f"WRONG SUITE {p}: {suite}, the {c} census runs {SUITE_OF[c]}")
    kind = (idx.get("arrange") or {}).get("kind")
    if kind != ARRANGE_OF.get(c):
        raise SystemExit(f"WRONG ARRANGEMENT {p}: {kind}, the {c} census has {ARRANGE_OF.get(c)}")
    if (DISTURB_FLAG in idx.get("argv", [])) != (c in DISTURBED):
        raise SystemExit(f"WRONG DISTURBANCE {p}: {DISTURB_FLAG} "
                         f"{'present' if c not in DISTURBED else 'absent'}")


def load_one(d: str, label: str, c: str, expected: dict) -> dict:
    p = os.path.join(d, "index.json")
    if not os.path.isfile(p):
        raise SystemExit(f"MISSING census {label}/{c}: {p}")
    idx = R.load_json(p)
    rows = R.read_rows(p)
    if len(rows) != expected[c]:
        raise SystemExit(f"WRONG SCENE COUNT {label}/{c}: {len(rows)} scenes, expected {expected[c]}")
    if len(idx["episodes"]) != len(rows):
        raise SystemExit(f"{p}: {len(idx['episodes'])} episodes but {len(rows)} truth rows")
    check_recorded(idx, c, p)
    return {"rows": rows, "episodes": idx["episodes"], "dir": d,
            "constants_hash": idx.get("constants_hash")}


def load_all(root: str, ctl_root: str, arms: tuple, expected: dict) -> dict:
    """(policy, census) -> {"rows", "episodes", "dir", "constants_hash"}"""
    out = {}
    for k in SEEDS:
        pol = f"{CONTROL}_s{k}"
        for c in EXISTING:
            out[(pol, c)] = load_one(os.path.join(ctl_root, pol, c), pol, c, expected)
    for arm in arms:
        for k in SEEDS:
            pol = f"{arm}_s{k}"
            for c in CENSUSES:
                out[(pol, c)] = load_one(os.path.join(root, "census", pol, c), pol, c, expected)
    hashes = {}
    for key, v in out.items():
        hashes.setdefault(v["constants_hash"], []).append("/".join(key))
    if len(hashes) != 1:
        raise SystemExit("CENSUSES OF DIFFERENT WORLDS: " + "; ".join(
            f"{str(h)[:12]}: {len(v)} censuses (e.g. {v[0]})" for h, v in hashes.items()))
    for c in CENSUSES:
        pols = [pol for (pol, cc) in out if cc == c]
        ref = R.scene_key(out[(pols[0], c)]["rows"])
        for pol in pols[1:]:
            kk = R.scene_key(out[(pol, c)]["rows"])
            if kk != ref:
                ka, kb = set(kk), set(ref)
                raise SystemExit(f"SCENE LIST MISMATCH on {c}: {pol} vs {pols[0]}, "
                                 f"{len(ka - kb)} only in {pol}, {len(kb - ka)} only in {pols[0]}")
    return out


# ---------------------------------------------------------------- bars
def rows_of(rows: list, which: str) -> list:
    if which == "all":
        return rows
    if which == "heldout":
        return [r for r in rows if r["heldout"]]
    if which == "trained":
        return [r for r in rows if not r["heldout"]]
    raise ValueError(which)


def stack_ok(successes: int, n: int) -> bool:
    """at least 90% (integer test: exactly 90% passes)"""
    return n > 0 and 100 * successes >= STACK_BAR_PCT * n


def lower_at(x: dict, alpha: float) -> bool:
    return x["p"] < alpha and x["lost"] > x["gained"]


def noreg_ok(per_seed: list, pooled: dict, seed_alpha: float) -> dict:
    """seed_alpha: the per-seed clause's level (#44: 0.05; #48: 0.05 / 12); the pooled clauses
    (not lower by more than 1.0 point, pooled test not lower at 0.05) are the same in both."""
    lower = [i for i, x in enumerate(per_seed) if lower_at(x, seed_alpha)]
    within = 100 * (pooled["gained"] - pooled["lost"]) >= -NOREG_POINTS * pooled["n"]
    pooled_lower = lower_at(pooled, ALPHA)
    return {"within_1_point": within, "seed_alpha": seed_alpha,
            "seeds_lower": [SEEDS[i] for i in lower], "pooled_lower_p05": pooled_lower,
            "ok": within and not lower and not pooled_lower}


def unstack_ok(per_seed: list, pooled: dict) -> dict:
    """#48: arr_top, all rows, against ft_ped: pooled not lower by more than 2.0 points and no
    seed lower by more than 5.0 points (exactly -2.0 / -5.0 pass)."""
    within = 100 * (pooled["gained"] - pooled["lost"]) >= -UNSTACK_POOLED * pooled["n"]
    bad = [SEEDS[i] for i, x in enumerate(per_seed)
           if 100 * (x["gained"] - x["lost"]) < -UNSTACK_SEED * x["n"]]
    return {"pooled_within_2": within, "seeds_lower_than_5": bad, "ok": within and not bad}


def shipped_seed(trained: dict) -> dict:
    """#48: the median of the three by trained rows (held-out census, trained pairings); ties go
    to the lower seed among the seeds holding the median count."""
    m = sorted(trained.values())[1]
    return {"seed": min(k for k, v in trained.items() if v == m), "trained_successes": trained,
            "median": m}


def arm_bars(rows: dict, arm: str, bars: str) -> dict:
    st = {}
    for k in SEEDS:
        s = R.summarise(rows[(f"{arm}_s{k}", "stack")])
        st[str(k)] = {"successes": s["successes"], "scenes": s["scenes"], "rate": s["rate"],
                      "ok": stack_ok(s["successes"], s["scenes"])}
    stacking = {"per_seed": st, "pooled_successes": sum(v["successes"] for v in st.values()),
                "pooled_scenes": sum(v["scenes"] for v in st.values()),
                "ok": all(v["ok"] for v in st.values())}
    noreg = {"44": {}, "48": {}}
    for label, c, which in BAR_ROWS:
        per = [R.pair(rows_of(rows[(f"{arm}_s{k}", c)], which),
                      rows_of(rows[(f"{CONTROL}_s{k}", c)], which),
                      f"{arm}_s{k} vs {CONTROL}_s{k} on {c}, {which} rows") for k in SEEDS]
        pooled = R.pool(per)
        for b, alpha in (("44", ALPHA), ("48", ALPHA / 12)):
            noreg[b][label] = {"census": c, "rows": which,
                               "per_seed": {str(k): x for k, x in zip(SEEDS, per)},
                               "pooled": pooled, **noreg_ok(per, pooled, alpha)}
    nr_ok = {b: all(v["ok"] for v in noreg[b].values()) for b in noreg}
    per = [R.pair(rows[(f"{arm}_s{k}", TOP)], rows[(f"{CONTROL}_s{k}", TOP)],
                  f"{arm}_s{k} vs {CONTROL}_s{k} on {TOP}") for k in SEEDS]
    pooled = R.pool(per)
    unstack = {"census": TOP, "per_seed": {str(k): x for k, x in zip(SEEDS, per)}, "pooled": pooled,
               **unstack_ok(per, pooled)}
    trained = {k: sum(1 for r in rows_of(rows[(f"{arm}_s{k}", "heldout")], "trained") if r["success"])
               for k in SEEDS}
    out = {"bars": bars, "stacking": stacking, "no_regression_44": noreg["44"],
           "no_regression_44_ok": nr_ok["44"], "no_regression_48": noreg["48"],
           "no_regression_48_ok": nr_ok["48"], "unstacking": unstack,
           "shipped_seed": shipped_seed(trained)}
    if bars == "44":
        out["meets_both"] = stacking["ok"] and nr_ok["44"]
    else:
        out["meets_all"] = stacking["ok"] and nr_ok["48"] and unstack["ok"]
    return out


def adoption(bars: dict) -> dict:
    """bars: arm -> arm_bars, for the arms read. Mechanical from #44's adoption line."""
    def says(a):
        return "meets both bars" if bars[a]["meets_both"] else "does not meet both bars"
    if "stk40" in bars and bars["stk40"]["meets_both"]:
        return {"adopted": "stk40", "final": True, "why": "stk40 meets both bars"}
    if "stk40" in bars:
        if "stk100" not in bars:
            return {"adopted": None, "final": False,
                    "why": "stk40 does not meet both bars; stk100 not read yet"}
        if bars["stk100"]["meets_both"]:
            return {"adopted": "stk100", "final": True,
                    "why": "stk40 does not meet both bars; stk100 meets both"}
        return {"adopted": "neither", "final": True,
                "why": "neither arm meets both bars: #44's fallback (one more round with takeover "
                       "episodes on stack scenes if the budget line allows; otherwise nothing is "
                       "adopted and the page stays at wm-v1)"}
    return {"adopted": None, "final": False,
            "why": f"stk40 not read (it takes precedence); stk100 {says('stk100')}"}


# ---------------------------------------------------------------- onped split (reported)
def onped_split(cen: dict, ped_half_w: float) -> dict:
    """r9p_read's split of one policy's onped census (its classifier, P.classify_episode)."""
    by_how = {k: [0, 0] for k in P.SPLIT_CATS}
    by_in = {"in the way": [0, 0], "not in the way": [0, 0]}
    cross = {f"{w} | {k}": [0, 0] for w in by_in for k in P.SPLIT_CATS}
    for e in cen["episodes"]:
        how, inway = P.classify_episode(os.path.join(cen["dir"], e["episode_id"] + ".npz"), ped_half_w)
        w = "in the way" if inway else "not in the way"
        s = int(bool(e["success"]))
        for tab, key in ((by_how, how), (by_in, w), (cross, f"{w} | {how}")):
            tab[key][0] += 1
            tab[key][1] += s
    return {"by_how": by_how, "by_inway": by_in, "cross": cross}


# ---------------------------------------------------------------- read
def read(root: str, ctl_root: str, arms: tuple, expected: dict, bars: str) -> dict:
    from toy_wm.world.constants import CONSTANTS
    census = load_all(root, ctl_root, arms, expected)
    rows = {k: v["rows"] for k, v in census.items()}
    pols_ctl = [f"{CONTROL}_s{k}" for k in SEEDS]
    pols_arm = [f"{a}_s{k}" for a in arms for k in SEEDS]
    res = {"root": root, "ctl_root": ctl_root, "arms": list(arms), "expected_scenes": expected,
           "constants_hash": next(iter(census.values()))["constants_hash"], "rules": RULES,
           "test": "exact McNemar, two-sided (r9m_read.mcnemar_exact); significant against the "
                   "arm = p < 0.05 with more lost than gained",
           "policies": {}, "pooled_summary": {}, "vs_control": {}, "bars": {}}
    for pol in pols_ctl:
        res["policies"][pol] = {c: R.summarise(rows[(pol, c)]) for c in EXISTING}
    for pol in pols_arm:
        res["policies"][pol] = {c: R.summarise(rows[(pol, c)]) for c in CENSUSES}
    for a in [CONTROL, *arms]:
        cs = EXISTING if a == CONTROL else CENSUSES
        res["pooled_summary"][a] = {c: R.summarise([r for k in SEEDS for r in rows[(f"{a}_s{k}", c)]])
                                    for c in cs}
    for arm in arms:
        vc = {}
        for which in ("all", "trained", "heldout"):
            per = {k: {c: R.pair(rows_of(rows[(f"{arm}_s{k}", c)], which),
                                 rows_of(rows[(f"{CONTROL}_s{k}", c)], which),
                                 f"{arm}_s{k} vs {CONTROL}_s{k} on {c}, {which} rows")
                       for c in EXISTING} for k in SEEDS}
            vc[which] = {"per_seed": {str(k): v for k, v in per.items()},
                         "pooled": {c: R.pool([per[k][c] for k in SEEDS]) for c in EXISTING}}
        res["vs_control"][arm] = vc
        res["bars"][arm] = arm_bars(rows, arm, bars)
    res["bars_of"] = bars
    if bars == "44":
        res["adoption"] = adoption(res["bars"])
    else:
        res["adoption"] = {"adopted": None, "final": False,
                           "why": "#48: reported per arm; the adoption line across roots (runs/r9t "
                                  "stk100, then runs/r9u stk40, then runs/r9u stk100) is drawn outside "
                                  "this reader"}
    half = float(CONSTANTS.ped_half_w)
    split = {}
    for pol in pols_ctl + pols_arm:
        split[pol] = onped_split(census[(pol, ONPED)], half)
    for a in [CONTROL, *arms]:
        tot = {}
        for k in SEEDS:
            for tab, d in split[f"{a}_s{k}"].items():
                t = tot.setdefault(tab, {key: [0, 0] for key in d})
                for key, (n, s) in d.items():
                    t[key][0] += n
                    t[key][1] += s
        split[f"{a}_pooled"] = tot
    res["onped_split"] = split
    return res


# ---------------------------------------------------------------- print
def fmt(x: dict) -> str:
    return f"+{x['gained']}/-{x['lost']} {x['points']:+6.2f} p={x['p']:.3g}"


def print_table(res: dict) -> None:
    arms = res["arms"]
    pols = list(res["policies"])
    print(f"world constants {str(res['constants_hash'])[:12]}; paired test: {res['test']}")
    print("\n== solved / scenes per policy and census (never-demonstrated pairings in brackets) ==")
    print(f"{'census':17s} " + " ".join(f"{p:>16s}" for p in pols))
    for c in CENSUSES:
        cells = []
        for p in pols:
            s = res["policies"][p].get(c)
            cells.append("-" if s is None else
                         f"{s['successes']}/{s['scenes']} [{s['heldout_successes']}/{s['heldout_scenes']}]")
        print(f"{c:17s} " + " ".join(f"{x:>16s}" for x in cells))
    print("\n== pooled over seeds 0-2: solved / scenes ==")
    for a, d in res["pooled_summary"].items():
        print(f"{a:8s} " + "  ".join(f"{c} {s['successes']}/{s['scenes']}" for c, s in d.items()))
    for arm in arms:
        vc = res["vs_control"][arm]
        for which, title in (("all", "every row"), ("trained", "trained rows"),
                             ("heldout", "never-demonstrated rows")):
            print(f"\n== {arm} vs {CONTROL}, {title}: +gained/-lost points p (seeds 0, 1, 2 | pooled) ==")
            for c in EXISTING:
                cells = [vc[which]["per_seed"][str(k)][c] for k in SEEDS] + [vc[which]["pooled"][c]]
                print(f"{c:13s} " + " | ".join(fmt(x) for x in cells))
    print("\n== onped: what happened to the instructed object (n solved) ==")
    for p, sp in res["onped_split"].items():
        print(f"{p:14s} " + "  ".join(f"{k}: {n} {s}" for k, (n, s) in
                                      {**sp["by_how"], **sp["by_inway"]}.items()))
    for arm in arms:
        b = res["bars"][arm]
        st = b["stacking"]
        print(f"\n== BARS {arm} ==")
        print(f"STACKING ({'MET' if st['ok'] else 'NOT MET'}): " + "  ".join(
            f"s{k} {v['successes']}/{v['scenes']} {100 * v['rate']:.1f}% {'ok' if v['ok'] else 'FAIL'}"
            for k, v in st["per_seed"].items()) + f"  pooled {st['pooled_successes']}/{st['pooled_scenes']}")
        for nb, title in (("44", "#44 as registered, per-seed p < 0.05"),
                          ("48", "#48 corrected, per-seed p < 0.05/12")):
            ok = b[f"no_regression_{nb}_ok"]
            print(f"NO REGRESSION, {title} ({'MET' if ok else 'NOT MET'}):")
            for label, x in b[f"no_regression_{nb}"].items():
                why = []
                if not x["within_1_point"]:
                    why.append("pooled lower by more than 1.0 point")
                if x["seeds_lower"]:
                    why.append(f"seed(s) {x['seeds_lower']} lower at p < {x['seed_alpha']:.4g}")
                if x["pooled_lower_p05"]:
                    why.append("pooled lower at p < 0.05")
                print(f"  {label:24s} ({x['census']}, {x['rows']} rows) pooled {fmt(x['pooled'])}; seeds "
                      + " | ".join(fmt(x["per_seed"][str(k)]) for k in SEEDS)
                      + f"  -> {'ok' if x['ok'] else 'FAIL: ' + '; '.join(why)}")
        u = b["unstacking"]
        uw = []
        if not u["pooled_within_2"]:
            uw.append("pooled lower by more than 2.0 points")
        if u["seeds_lower_than_5"]:
            uw.append(f"seed(s) {u['seeds_lower_than_5']} lower by more than 5.0 points")
        print(f"UNSTACKING #48 ({'MET' if u['ok'] else 'NOT MET'}{'' if b['bars'] == '48' else ', reported'}): "
              f"{TOP} pooled {fmt(u['pooled'])}; seeds "
              + " | ".join(fmt(u["per_seed"][str(k)]) for k in SEEDS)
              + (f"  -> FAIL: {'; '.join(uw)}" if uw else ""))
        sh = b["shipped_seed"]
        print(f"SHIPPED SEED (#48, median by trained rows): s{sh['seed']}  (trained successes "
              f"{sh['trained_successes']})")
        if b["bars"] == "44":
            print(f"MEETS BOTH (#44): {b['meets_both']}")
        else:
            print(f"MEETS ALL (#48: stacking, corrected no-regression, unstacking): {b['meets_all']}")
    ad = res["adoption"]
    print(f"\nADOPTION: {ad['adopted']}{'' if ad['final'] else ' (not final)'}   ({ad['why']})")
    for name, txt in RULES.items():
        print(f"   rule {name}: {txt}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="the session's output root (runs/r9t)")
    p.add_argument("--ctl-root", required=True, help="the controls' censuses (runs/r9t/census_ctl)")
    p.add_argument("--arms", required=True, help="stk40, stk100 or stk40,stk100")
    p.add_argument("--out", required=True)
    p.add_argument("--bars", required=True, choices=("44", "48"),
                   help="44: #44 as registered; 48: #48 (per-seed clause at 0.05/12, unstacking bar)")
    p.add_argument("--expect", required=True,
                   help="'registered' (the full censuses) or a JSON {census: scene count} (dry run)")
    a = p.parse_args()
    res = read(a.root, a.ctl_root, parse_arms(a.arms), load_expected(a.expect), a.bars)
    print_table(res)
    R.write_json(a.out, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
