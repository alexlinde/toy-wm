"""R9 amendment #44 read, second half: the language layer's bars, the switch's registered line,
the whole-system table with stack rows, and the predictor's display numbers. Written from the
design text (#44, #46, #47) before any of chain C's data existed.

usage (FIN = chain C's output root, runs/r9t/fin):
  python research/artifacts/r9t_read2.py lang   --root FIN --out FILE.json
  python research/artifacts/r9t_read2.py switch --root FIN --out FILE.json
  python research/artifacts/r9t_read2.py system --root FIN --tok-root runs/r9t/census/<ARM>_s0 --out FILE.json
  python research/artifacts/r9t_read2.py disp   --root FIN --out FILE.json

Layout read (r9t_fin_chain.sh's):
  lang   FIN/lang/lang_s<k>_exist.json (toy_wm.lang.evaluate on the adopted arm's held-out and
         near-miss censuses of seeds 0-2 and lang/test_f5x2: the existing strata, every #44 knob
         at 0, comparable with #43) and FIN/lang/lang_s<k>_new.json (on the adopted arm's stack
         censuses and lang/test_stack_x2: the new strata, `new_strata`), k = 0, 1, 2.
  switch FIN/switch/s<k>/<dist|top|stackdist>_<k1|wm|sim>/p*/ (r9h_chooser.py run parts:
         index.json, chooser.json), k = the adopted arm's policy seeds 0-2.
  system FIN/sys/<sys2|sys2h>_l<L>_<suite>/system.json, suites f5_heldout, f5_recovery,
         f5x2_heldout (sys2 only) and f5_stack (both); the instruction-id references are the
         adopted arm's seed-0 censuses in --tok-root (heldout, nearmiss, stack).
  disp   FIN/wm_disp/slots_s<k>/eval_disp/cases.npz (toy_wm.wm.evaluate, #41's arguments).
Loud failures: any missing file of the read asked for; scene lists that differ where pairs are
formed (r9m_read.pair, r6_read.compare).

Registered (#44), quoted in RULES:
  LANGUAGE: every existing task within 0.5 points of #43's figure on the existing strata; each
    new stratum at least 97%; seed 0 ships unless it is the worst of the three on a bar.
    Read: "within 0.5 points" = not lower than #43's rate by more than 0.5 points (exactly 0.5
    lower passes; higher always passes); the bars are per seed; "worst of the three on a bar" =
    strictly the lowest rate of the three seeds on that bar's figure (a tie for lowest is not
    worst). #44 names no replacement when seed 0 does not ship: the reader lists the seeds that
    meet every bar and are worst on none, and leaves the choice to the user.
  SWITCH: the switch stays on the page only if it does not lower stacking success (paired,
    p < 0.05). Read: the learned chooser (`wm`) against no chooser (`k1`) on the stack suite with
    disturbance, gained and lost summed over the three policy seeds, exact McNemar (two-sided):
    the switch is removed iff it loses more scenes than it gains there with p < 0.05. #30's HOLDS
    test (p < 0.01, higher on every seed) is reported on the disturbed and stacked-start sets.
  SYSTEM: #40's table (r8_p4_sys_read: S-i .. S-iv and the reported lines) with stack rows."""
import argparse
import json
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_read as R  # noqa: E402  (pair, pool, read_run, display_numbers, exact McNemar)

SEEDS = (0, 1, 2)
RULES = {
    "LANGUAGE": "#44: every existing task within 0.5 points of #43's figure on the existing "
                "strata; each new stratum at least 97%; seed 0 ships unless it is the worst of "
                "the three on a bar.",
    "SWITCH": "#44: the switch stays on the page only if it does not lower stacking success "
              "(paired, p < 0.05).",
    "SYSTEM": "#44: #40's read with stack rows.",
}
# #43's figures (design #43 table): correct of n
FIG43 = {"grounding_trained": (2000, 2000), "grounding_unfamiliar": (1988, 2000),
         "done": (7925, 8000), "questions": (2991, 3000), "whatnow": (2986, 3000)}
WITHIN = Fraction(1, 2)            # points
NEW_BAR = Fraction(97, 100)
NEW = ("stack_grounding_trained", "stack_grounding_unfamiliar", "refusals", "stack_done",
       "stack_whatnow", "where_on_object", "what_on", "is_on")


# ---------------------------------------------------------------- language
def _em(b: dict) -> tuple:
    if b is None or "n" not in b or "correct" not in b:
        raise SystemExit(f"block without n / correct: {b}")
    return int(b["correct"]), int(b["n"])


def _done(b: dict) -> tuple:
    n = int(b["n"])
    return n - int(b["false_yes"]) - int(b["false_no"]), n


def existing_counts(ev: dict) -> dict:
    g = ev["grounding"]
    return {"grounding_trained": _em(g["trained_refs"]),
            "grounding_unfamiliar": _em(g["heldout_refs"]),
            "done": _done(ev["done"]["overall"]),
            "questions": _em(ev["questions"]["overall"]),
            "whatnow": _em(ev["whatnow"]["overall"])}


def new_counts(ev: dict) -> dict:
    sg, nq = ev["stack_grounding"], ev["new_questions"]
    if None in (sg, nq, ev["stack_done"], ev["stack_whatnow"], ev["where_stacked"]):
        raise SystemExit("a new stratum was not drawn")
    return {"stack_grounding_trained": _em(sg["trained_refs"]),
            "stack_grounding_unfamiliar": _em(sg["heldout_refs"]),
            "refusals": _em(sg["refusals"]),
            "stack_done": _done(ev["stack_done"]["overall"]),
            "stack_whatnow": _em(ev["stack_whatnow"]["overall"]),
            "where_on_object": _em(ev["where_stacked"]),
            "what_on": _em(nq["per_type"]["what_on"]),
            "is_on": _em(nq["per_type"]["is_on"])}


def within_ok(c: int, n: int, fig: tuple) -> bool:
    """rate >= #43's rate - 0.5 points (exact arithmetic)"""
    return n > 0 and Fraction(100 * c, n) >= Fraction(100 * fig[0], fig[1]) - WITHIN


def new_ok(c: int, n: int) -> bool:
    return n > 0 and Fraction(c, n) >= NEW_BAR


def ship(per_seed: dict) -> dict:
    """per_seed: k -> {"rates": {bar: Fraction}, "met": {bar: bool}}"""
    bars = list(per_seed[SEEDS[0]]["rates"])
    worst = {k: [] for k in SEEDS}
    for b in bars:
        r = {k: per_seed[k]["rates"][b] for k in SEEDS}
        if None in r.values():
            continue                      # not measured on some seed: no worst
        lo = min(r.values())
        at = [k for k in SEEDS if r[k] == lo]
        if len(at) == 1:
            worst[at[0]].append(b)
    all_met = {k: all(per_seed[k]["met"].values()) for k in SEEDS}
    if not worst[0]:
        return {"ships": 0, "worst_on": worst, "every_bar_met": all_met,
                "why": "seed 0 is the worst of the three on no bar"}
    cand = [k for k in SEEDS if all_met[k] and not worst[k]]
    return {"ships": None, "worst_on": worst, "every_bar_met": all_met, "candidates": cand,
            "why": f"seed 0 is the worst of the three on {worst[0]}; #44 names no replacement: "
                   f"seeds meeting every bar and worst on none: {cand} (the user decides)"}


def read_lang(root: str) -> dict:
    per = {}
    for k in SEEDS:
        ex = R.load_json(os.path.join(root, "lang", f"lang_s{k}_exist.json"))
        nw = R.load_json(os.path.join(root, "lang", f"lang_s{k}_new.json"))
        ec, ncs = existing_counts(ex), new_counts(nw)
        # a stratum with no sample is not measured: no rate, its bar not met
        rates = {b: (Fraction(c, n) if n else None) for b, (c, n) in {**ec, **ncs}.items()}
        met = {**{b: within_ok(c, n, FIG43[b]) for b, (c, n) in ec.items()},
               **{b: new_ok(c, n) for b, (c, n) in ncs.items()}}
        per[k] = {"existing": ec, "new": ncs, "rates": rates, "met": met}
    sh = ship(per)
    out = {"rules": {"LANGUAGE": RULES["LANGUAGE"]}, "fig43": FIG43, "per_seed": {}, "ship": sh}
    for k in SEEDS:
        p = per[k]
        out["per_seed"][str(k)] = {"existing": p["existing"], "new": p["new"], "met": p["met"],
                                   "rates": {b: (float(v) if v is not None else None)
                                             for b, v in p["rates"].items()}}
    return out


def print_lang(res: dict) -> None:
    print("== language layer: correct / n per seed (bar met?) ==")
    for b in [*FIG43, *NEW]:
        cells = []
        for k in SEEDS:
            p = res["per_seed"][str(k)]
            c, n = (p["existing"] if b in FIG43 else p["new"])[b]
            pct = f"{100 * c / n:6.2f}%" if n else "  n=0  "
            cells.append(f"{c}/{n} {pct} {'ok' if p['met'][b] else 'FAIL'}")
        ref = f"  (#43 {FIG43[b][0]}/{FIG43[b][1]}, -0.5 pt)" if b in FIG43 else "  (>= 97%)"
        print(f"{b:27s} " + " | ".join(cells) + ref)
    sh = res["ship"]
    print(f"SHIPS: {'seed ' + str(sh['ships']) if sh['ships'] is not None else 'undecided'}   ({sh['why']})")
    print(f"   worst of three per seed: {sh['worst_on']}; every bar met: {sh['every_bar_met']}")
    print(f"   rule LANGUAGE: {RULES['LANGUAGE']}")


# ---------------------------------------------------------------- switch
SW_SETS = ("dist", "top", "stackdist")
SW_ARMS = ("k1", "wm", "sim")
HOLDS_ALPHA = 0.01            # #30


def read_switch(root: str) -> dict:
    out = {"rules": {"SWITCH": RULES["SWITCH"]}, "test": "exact McNemar, two-sided", "sets": {}}
    for s in SW_SETS:
        per = {("wm", "k1"): [], ("sim", "k1"): [], ("wm", "sim"): []}
        seeds = {}
        for k in SEEDS:
            rows = {a: R.read_run(os.path.join(root, "switch", f"s{k}", f"{s}_{a}"))[0] for a in SW_ARMS}
            o = {"arms": {a: R.summarise(rows[a]) for a in SW_ARMS}, "paired": {}}
            for (x, y) in per:
                r = R.pair(rows[x], rows[y], f"{s} s{k}: {x} vs {y}")
                o["paired"][f"{x}_vs_{y}"] = r
                per[(x, y)].append(r)
            seeds[str(k)] = o
        pooled = {f"{x}_vs_{y}": R.pool(v) for (x, y), v in per.items()}
        wk = per[("wm", "k1")]
        holds = (pooled["wm_vs_k1"]["p"] < HOLDS_ALPHA and pooled["wm_vs_k1"]["gained"] >
                 pooled["wm_vs_k1"]["lost"] and all(x["gained"] > x["lost"] for x in wk))
        out["sets"][s] = {"seeds": seeds, "pooled": pooled, "holds_30": bool(holds)}
    st = out["sets"]["stackdist"]["pooled"]["wm_vs_k1"]
    lowers = R.lower_sig(st)
    out["switch_stays"] = not lowers
    out["why"] = (f"stack suite, disturbed: wm vs k1 pooled +{st['gained']}/-{st['lost']}, "
                  f"p={st['p']:.3g} -> " + ("lowers stacking success at p < 0.05: REMOVED"
                                           if lowers else "does not lower it at p < 0.05: STAYS"))
    return out


def print_switch(res: dict) -> None:
    for s, v in res["sets"].items():
        print(f"== switch, set {s} ==")
        for k, o in v["seeds"].items():
            print(f" policy seed {k}: " + "  ".join(f"{a} {o['arms'][a]['successes']}/{o['arms'][a]['scenes']}"
                                                   for a in SW_ARMS)
                  + "  | " + "  ".join(f"{n} +{x['gained']}/-{x['lost']} p={x['p']:.3g}"
                                       for n, x in o["paired"].items()))
        print(" pooled: " + "  ".join(f"{n} +{x['gained']}/-{x['lost']} {x['points']:+.2f} pts p={x['p']:.3g}"
                                      for n, x in v["pooled"].items())
              + (f"  | #30 HOLDS: {v['holds_30']}" if s != "stackdist" else ""))
    print(f"SWITCH: {'STAYS' if res['switch_stays'] else 'REMOVED'}   ({res['why']})")
    print(f"   rule SWITCH: {RULES['SWITCH']}")


# ---------------------------------------------------------------- system
STACK_SUITE = "f5_stack"


def read_system(root: str, tok_root: str, out: str) -> dict:
    """#40's read (r8_p4_sys_read.main, unchanged, with its instruction-id census directories
    pointed at session 1's census names) plus the stack rows."""
    import r8_p4_sys_read as S8
    scripts = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "scripts")
    sys.path.insert(0, scripts)
    import r6_read as r6
    S8.TOKDIR = {"f5_heldout": "heldout", "f5_recovery": "nearmiss"}
    sysroot = os.path.join(root, "sys")
    base_out = out + ".r40.json"
    S8.main(base_out, scripts, sysroot, tok_root, list(SEEDS), False)
    res = {"rules": {"SYSTEM": RULES["SYSTEM"]}, "r40": R.load_json(base_out), "stack": {}}
    tok = r6.load_cell(os.path.join(tok_root, "stack"), True)
    tokb = {sid: bool(r6.view_excl(rec)) for sid, rec in tok.items()}
    for arm in S8.ARMS:
        rows = {}
        for L in SEEDS:
            p = os.path.join(sysroot, f"{arm}_l{L}_{STACK_SUITE}", "system.json")
            rr = [r for r in R.load_json(p)["rows"] if not r.get("skipped")]
            rows[L] = {r["scene_id"]: r for r in rr}
        e = {f"l{L}": S8.table(rows[L]) for L in SEEDS}
        e["pooled"] = S8.table({(L, s): r for L in SEEDS for s, r in rows[L].items()})
        sb = {(L, s): bool(r["success"]) for L in SEEDS for s, r in rows[L].items()}
        tb = {(L, s): tokb[s] for L in SEEDS for s in rows[L] if s in tokb}
        if len(tb) != len(sb):
            raise SystemExit(f"{arm} stack rows not all in the instruction-id stack census")
        cmp = S8.verdict_cmp(r6, sb, tb)
        res["stack"][arm] = {"table": e, "vs_ids": cmp}
        p_ = e["pooled"]
        print(f"{arm:5s} {STACK_SUITE:12s} " + " ".join(f"l{L}:{e[f'l{L}']['succ']}/{e[f'l{L}']['n']}" for L in SEEDS)
              + f" | pool {p_['succ']}/{p_['n']} fd{p_['false_done']} md{p_['missed_done']} wp{p_['wrong_pair']}"
              f" ref{p_['refused']} | vs ids {cmp['s_arm']} vs {cmp['s_ref']} of {cmp['n']} p={cmp['p']:.3f} {cmp['verdict']}")
    print(f"   rule SYSTEM: {RULES['SYSTEM']}")
    return res


# ---------------------------------------------------------------- display
def read_disp(root: str) -> dict:
    out = {}
    for k in (0, 1):
        d = os.path.join(root, "wm_disp", f"slots_s{k}")
        out[f"slots_s{k}"] = R.display_numbers(d)
        for nm, b in [("pooled", out[f"slots_s{k}"]["pooled"]), *out[f"slots_s{k}"]["per_set"].items()]:
            print(f"slots_s{k} {nm:8s} read-out within 1 u {b['kread']['num']}/{b['kread']['den']} "
                  f"({100 * b['kread']['rate']:.2f}%)  moved within 2 u {b['moved']['num']}/{b['moved']['den']} "
                  f"({100 * b['moved']['rate']:.1f}%)  still within 1 u {b['still']['num']}/{b['still']['den']} "
                  f"({100 * b['still']['rate']:.1f}%)")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("lang", "switch", "system", "disp"):
        q = sub.add_parser(name)
        q.add_argument("--root", required=True, help="chain C's output root (runs/r9t/fin)")
        q.add_argument("--out", required=True)
        if name == "system":
            q.add_argument("--tok-root", required=True, help="the adopted arm's seed-0 census dir")
    a = p.parse_args()
    if a.cmd == "lang":
        res = read_lang(a.root)
        print_lang(res)
    elif a.cmd == "switch":
        res = read_switch(a.root)
        print_switch(res)
    elif a.cmd == "system":
        res = read_system(a.root, a.tok_root, a.out)
    else:
        res = read_disp(a.root)
    R.write_json(a.out, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
