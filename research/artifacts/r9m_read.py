"""R9 amendment #28 (phase 1) read: the words of the pre-registration, from the box session's output.

usage (RUN_ROOT = the pulled runs/r9m):
  python research/artifacts/r9m_read.py policy  --root RUN_ROOT --out FILE.json [--allow-missing a,b]
  python research/artifacts/r9m_read.py wm      --root RUN_ROOT --out FILE.json [--allow-missing a,b]
  python research/artifacts/r9m_read.py chooser --root RUN_ROOT --out FILE.json [--allow-missing a,b]

Layout read (the chain's):
  policy : RUN_ROOT/census/<arm>/<census>/index.json  (truth.rows: scene_id, scene_hash, success,
           heldout, band, termination); arms p4_take_s0..2, ft_calm_s0..2, ft_all_s0; censuses
           heldout, nearmiss, disturbed, arr_wall, arr_top, arr_under, arr_occupied.
  wm     : RUN_ROOT/wm/<slots_s0|slots_s1|step_wide_s0>/{eval,eval_play,eval_disp}/
           (eval.json and cases.npz, written by toy_wm/wm/evaluate.py)
  chooser: RUN_ROOT/chooser/<dist|top>_<k1|sim|wm_slots_s0>/p*/ (index.json, chooser.json), parts
           concatenated.
Every count is an integer from per-scene rows (or per-case arrays). A missing arm or part is a loud
error unless named in --allow-missing. Words are literal #28 (quoted next to each word)."""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9c_read  # noqa: E402  (P-events definition reused, not re-derived)

ALPHA = 0.05
CENSUSES = ("heldout", "nearmiss", "disturbed", "arr_wall", "arr_top", "arr_under", "arr_occupied")
ARR_NAME = {"arr_wall": "wall", "arr_top": "top", "arr_under": "under", "arr_occupied": "occupied"}
SEEDS = (0, 1, 2)
GAIN_POINTS = 5.0            # #28: "higher by at least 5 points"

RULES = {
    "GAIN": "#28 GAIN: `top` and `under` each higher by at least 5 points at p < 0.05, and `wall` and "
            "`occupied` not lower at p < 0.05 (seed 0 vs p4_take_s0, exact McNemar per census).",
    "NO HARM": "#28 NO HARM: none of held-out, near-miss, disturbed lower at p < 0.05.",
    "ADOPT": "#28 ADOPT = GAIN and NO HARM, with the pooled three seeds agreeing in direction on `top` "
             "and `under`.",
    "PARTIAL": "#28 PARTIAL = NO HARM and one of the two stacks (top, under) gained.",
    "NOT ADOPTED": "#28: otherwise NOT ADOPTED.",
    "LEVER": "#28: FT-ALL against FT-CALM (seed 0) on the disturbed census higher at p < 0.05 is a "
             "LEVER, else NULL.",
    "CARRIES": "#28 CARRIES: both `slots` seeds reach 70% on held-out play P-events.",
    "WM PARTIAL": "#28 PARTIAL: below that but above the same-corpus `step_wide` at p < 0.05 "
                  "(paired, pooled).",
    "NO": "#28 NO otherwise.",
    "DISPLAYABLE": "#28 DISPLAYABLE: current-frame read-out within 1 u on 99% of frames, moved objects "
                   "forecast within 2 u on 90% and still ones within 1 u on 97% at 8 steps, for both "
                   "seeds (E-pol and E-arr pooled).",
}


# ---------------------------------------------------------------- statistics
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from the discordant counts (integer arithmetic)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)


def split_missing(s: str) -> set:
    return {x for x in s.split(",") if x}


def need(path: str, what: str) -> str:
    if not os.path.exists(path):
        raise SystemExit(f"MISSING {what}: {path}")
    return path


def load_json(path: str) -> dict:
    with open(need(path, "file")) as f:
        return json.load(f)


# ---------------------------------------------------------------- policy
def read_rows(index_path: str) -> list:
    rows = load_json(index_path)["truth"]["rows"]
    ids = [r["scene_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate scene_id in {index_path}")
    return rows


def scene_key(rows: list) -> list:
    return sorted((r["scene_id"], r["scene_hash"]) for r in rows)


def summarise(rows: list) -> dict:
    n, s = len(rows), sum(1 for r in rows if r["success"])
    to = sum(1 for r in rows if r["termination"] == "timeout")
    hd = [r for r in rows if r["heldout"]]
    hs = sum(1 for r in hd if r["success"])
    return {"scenes": n, "successes": s, "rate": s / n if n else float("nan"), "timeouts": to,
            "heldout_scenes": len(hd), "heldout_successes": hs,
            "heldout_rate": hs / len(hd) if hd else float("nan")}


def pair(rows_a: list, rows_b: list, label: str) -> dict:
    """A against B on the same scenes; refuses if the scene lists differ. gained = A success, B fail."""
    if scene_key(rows_a) != scene_key(rows_b):
        ka, kb = set(scene_key(rows_a)), set(scene_key(rows_b))
        raise SystemExit(f"SCENE LIST MISMATCH ({label}): {len(rows_a)} vs {len(rows_b)} scenes, "
                         f"{len(ka - kb)} only in A, {len(kb - ka)} only in B")
    sb = {r["scene_id"]: r["success"] for r in rows_b}
    g = sum(1 for r in rows_a if r["success"] and not sb[r["scene_id"]])
    l = sum(1 for r in rows_a if not r["success"] and sb[r["scene_id"]])
    n = len(rows_a)
    sa = sum(1 for r in rows_a if r["success"])
    return {"n": n, "a": sa, "b": sum(1 for v in sb.values() if v), "gained": g, "lost": l,
            "p": mcnemar_exact(g, l), "points": 100.0 * (g - l) / n if n else float("nan")}


def pool(per_seed: list) -> dict:
    g, l = sum(x["gained"] for x in per_seed), sum(x["lost"] for x in per_seed)
    n = sum(x["n"] for x in per_seed)
    return {"n": n, "gained": g, "lost": l, "p": mcnemar_exact(g, l),
            "points": 100.0 * (g - l) / n if n else float("nan"),
            "direction": "higher" if g > l else ("lower" if g < l else "tie")}


def lower_sig(x: dict) -> bool:
    return x["p"] < ALPHA and x["lost"] > x["gained"]


def gain_rule(x: dict) -> bool:
    """at least +5 points (integer test, exactly +5 passes) and p < 0.05."""
    return 100 * (x["gained"] - x["lost"]) >= GAIN_POINTS * x["n"] and x["p"] < ALPHA and x["gained"] > x["lost"]


def policy_words(s0: dict, pooled: dict, seeds_pooled: int) -> dict:
    """s0: census -> seed-0 pair (ft_calm_s0 vs p4_take_s0); pooled: census -> pool over seeds."""
    top, under = gain_rule(s0["arr_top"]), gain_rule(s0["arr_under"])
    wall_ok, occ_ok = not lower_sig(s0["arr_wall"]), not lower_sig(s0["arr_occupied"])
    gain = top and under and wall_ok and occ_ok
    harmed = [c for c in ("heldout", "nearmiss", "disturbed") if lower_sig(s0[c])]
    noharm = not harmed
    agree = all(pooled[c]["direction"] == "higher" for c in ("arr_top", "arr_under"))
    clauses = {"top_gain": top, "under_gain": under, "wall_not_lower": wall_ok,
               "occupied_not_lower": occ_ok, "harmed": harmed, "pooled_agree_top_under": agree,
               "seeds_pooled": seeds_pooled}
    if gain and noharm and agree:
        if seeds_pooled < len(SEEDS):
            word, why = "UNDECIDED", (f"GAIN and NO HARM hold but only {seeds_pooled} of 3 seeds are present "
                                      "for the pooled direction clause")
        else:
            word, why = "ADOPT", "GAIN and NO HARM hold and the pooled three seeds agree on top and under"
    elif noharm and (top != under):
        word, why = "PARTIAL", (f"NO HARM holds and exactly one stack gained ({'top' if top else 'under'}); "
                                f"GAIN {'holds' if gain else 'fails'}"
                                + ("" if gain else f" (wall ok {wall_ok}, occupied ok {occ_ok})"))
    else:
        bits = []
        if not noharm:
            bits.append(f"NO HARM fails ({', '.join(harmed)} lower at p < 0.05)")
        if top == under and not (top and under):
            bits.append("neither top nor under meets its gain rule")
        if top and under and not (wall_ok and occ_ok):
            bits.append("GAIN fails: " + ("wall lower at p < 0.05 " if not wall_ok else "")
                        + ("occupied lower at p < 0.05" if not occ_ok else ""))
        if gain and noharm and not agree:
            bits.append("GAIN and NO HARM hold but the pooled three seeds do not agree in direction on "
                        "top and under (and PARTIAL needs exactly one stack gained)")
        word, why = "NOT ADOPTED", "; ".join(bits)
    return {"word": word, "why": why, "gain": gain, "noharm": noharm, "clauses": clauses}


def lever_word(x: dict) -> str:
    return "LEVER" if x["p"] < ALPHA and x["gained"] > x["lost"] else "NULL"


def fmt_pair(x: dict) -> str:
    return (f"{x['a']}/{x['n']} vs {x['b']}  +{x['gained']}/-{x['lost']}  {x['points']:+.2f} pts  "
            f"p={x['p']:.3g}")


def cmd_policy(a) -> int:
    allow = split_missing(a.allow_missing)
    arms = [f"p4_take_s{k}" for k in SEEDS] + [f"ft_calm_s{k}" for k in SEEDS] + ["ft_all_s0"]
    rows, miss = {}, []
    for arm in arms:
        for c in CENSUSES:
            p = os.path.join(a.root, "census", arm, c, "index.json")
            if arm in allow:
                continue
            if not os.path.isfile(p):
                raise SystemExit(f"MISSING census {arm}/{c}: {p}  (use --allow-missing {arm} to leave it out)")
            rows[(arm, c)] = read_rows(p)
    res = {"root": a.root, "allow_missing": sorted(allow), "arms": {}, "per_seed": {}, "pooled": {},
           "words": {}, "rules": RULES}
    print("== censuses per arm: scenes / successes / rate / timeouts | never-demonstrated rows ==")
    for arm in arms:
        if arm in allow:
            continue
        res["arms"][arm] = {}
        for c in CENSUSES:
            s = summarise(rows[(arm, c)])
            res["arms"][arm][c] = s
            print(f"{arm:11s} {c:13s} {s['successes']:5d}/{s['scenes']:<5d} {100 * s['rate']:6.2f}%  "
                  f"timeouts {s['timeouts']:4d} | heldout pairings {s['heldout_successes']}/{s['heldout_scenes']}")
    print("\n== FT-CALM vs control, paired per census (gained = arm succeeds, control fails) ==")
    per = {}
    for k in SEEDS:
        arm, ctl = f"ft_calm_s{k}", f"p4_take_s{k}"
        if arm in allow or ctl in allow:
            print(f"seed {k}: left out (--allow-missing)")
            continue
        per[k] = {c: pair(rows[(arm, c)], rows[(ctl, c)], f"{arm} vs {ctl} on {c}") for c in CENSUSES}
        for c in CENSUSES:
            print(f"seed {k} {c:13s} {fmt_pair(per[k][c])}")
    res["per_seed"] = {str(k): v for k, v in per.items()}
    pooled = {}
    if per:
        print("\n== pooled over seeds present (sum of gained/lost; exact McNemar on the sums) ==")
        for c in CENSUSES:
            pooled[c] = pool([per[k][c] for k in per])
            x = pooled[c]
            print(f"pooled {c:13s} +{x['gained']}/-{x['lost']} of {x['n']}  {x['points']:+.2f} pts  "
                  f"p={x['p']:.3g}  {x['direction']}")
        res["pooled"] = pooled
        res["pooled_seeds"] = sorted(per)
    if 0 in per:
        w = policy_words(per[0], pooled, len(per))
        res["words"]["ft_calm_s0"] = w
        print(f"\n== WORD (seed 0 vs p4_take_s0): {w['word']} ==")
        print(f"   decided by: {w['why']}")
        print(f"   clauses: {json.dumps(w['clauses'])}")
        for name in ("GAIN", "NO HARM", "ADOPT", "PARTIAL", "NOT ADOPTED"):
            print(f"   rule {name}: {RULES[name]}")
    else:
        print("\nNo word: ft_calm_s0 or p4_take_s0 left out")
    print("\n== FT-ALL (seed 0) ==")
    if "ft_all_s0" in allow:
        print("left out (--allow-missing)")
    else:
        if "ft_calm_s0" in allow:
            print("no LEVER word: ft_calm_s0 left out")
        else:
            x = pair(rows[("ft_all_s0", "disturbed")], rows[("ft_calm_s0", "disturbed")],
                     "ft_all_s0 vs ft_calm_s0 on disturbed")
            w = lever_word(x)
            res["words"]["ft_all_vs_ft_calm_disturbed"] = {"word": w, **x}
            print(f"disturbed, ft_all_s0 vs ft_calm_s0: {fmt_pair(x)} -> {w}")
            print(f"   rule: {RULES['LEVER']}")
        if "p4_take_s0" not in allow:
            res["ft_all_vs_control_s0"] = {}
            print("ft_all_s0 vs p4_take_s0, every census (no word):")
            for c in CENSUSES:
                x = pair(rows[("ft_all_s0", c)], rows[("p4_take_s0", c)], f"ft_all_s0 vs p4_take_s0 on {c}")
                res["ft_all_vs_control_s0"][c] = x
                print(f"  {c:13s} {fmt_pair(x)}")
    write_json(a.out, res)
    return 0


# ---------------------------------------------------------------- wm
WM_ARMS = ("slots_s0", "slots_s1", "step_wide_s0")
DISPLAY = {"kread_r": 1.0, "kread_thr": 0.99, "moved_r": 2.0, "moved_thr": 0.90,
           "still_r": 1.0, "still_thr": 0.97, "h": 8}


def rate(num: int, den: int) -> float:
    return num / den if den else float("nan")


def display_numbers(d: str) -> dict:
    """A-i's own case definitions from cases.npz (evaluate.compute_bars): keep = ~shake_excluded, h = 8,
    moved = true displacement >= 2 u over the window; the read-out is kread_err over all frames."""
    z = np.load(need(f"{d}/eval_disp/cases.npz", "eval_disp cases"), allow_pickle=True)
    names = [str(s) for s in z["set_names"]]
    keep = ~z["shake_excluded"] & (z["h"] == DISPLAY["h"])

    def block(sel_k, sel_c):
        e = z["kread_err"][sel_k]
        k = (int((e <= DISPLAY["kread_r"]).sum()), int(e.size))
        m = sel_c & z["moved"]
        s = sel_c & ~z["moved"]
        mv = (int((z["err"][m] <= DISPLAY["moved_r"]).sum()), int(m.sum()))
        st = (int((z["err"][s] <= DISPLAY["still_r"]).sum()), int(s.sum()))
        return {"kread": {"num": k[0], "den": k[1], "rate": rate(*k)},
                "moved": {"num": mv[0], "den": mv[1], "rate": rate(*mv)},
                "still": {"num": st[0], "den": st[1], "rate": rate(*st)}}
    out = {"pooled": block(np.ones(z["kread_err"].size, bool), keep), "per_set": {}}
    for i, nm in enumerate(names):
        out["per_set"][nm] = block(z["kread_set_id"] == i, keep & (z["set_id"] == i))
    return out


def meets_display(b: dict) -> dict:
    ok = {"kread": b["kread"]["num"] >= DISPLAY["kread_thr"] * b["kread"]["den"] and b["kread"]["den"] > 0,
          "moved": b["moved"]["num"] >= DISPLAY["moved_thr"] * b["moved"]["den"] and b["moved"]["den"] > 0,
          "still": b["still"]["num"] >= DISPLAY["still_thr"] * b["still"]["den"] and b["still"]["den"] > 0}
    ok["all"] = all(ok.values())
    return ok


def bars_table(d: str) -> dict:
    b = load_json(f"{d}/eval/eval.json")["bars"]
    rows = {}
    for s, v in b["k_read"]["per_set"].items():
        rows[f"k_read[{s}]"] = v
    for key in ("a_i", "a_ii"):
        for cls in ("moved", "still"):
            rows[f"{key}.{cls}"] = b[key][cls]
    for cls in ("as_defined", "close_pair"):
        rows[f"a_iii.{cls}"] = b["a_iii"][cls]
    rows["f_i"], rows["f_ii"] = b["f_i"], b["f_ii"]
    a4 = {h: {k: v for k, v in b["a_iv"][h].items()} for h in ("8", "16", "32")}
    return {"rows": rows, "a_iv": a4, "a_iv_met": b["a_iv"]["met"], "verdict": b["verdict"]}


def wm_p_words(ev: dict, allow: set) -> dict:
    """ev: arm -> r9c_read.events. CARRIES / PARTIAL / NO."""
    out = {"per_seed": {}}
    for s in ("slots_s0", "slots_s1"):
        if s in allow:
            continue
        h = ev[s]["hit"]
        out["per_seed"][s] = {"hits": int(h.sum()), "n": int(h.size), "rate": rate(int(h.sum()), int(h.size))}
    slots = list(out["per_seed"])
    reach = [out["per_seed"][s]["hits"] >= 0.70 * out["per_seed"][s]["n"] for s in slots]
    out["reach_70"] = dict(zip(slots, reach))
    out["vs_step_wide"] = None
    if "step_wide_s0" not in allow:
        per = {}
        for s in slots:
            per[s] = r9c_read.paired(ev[s], ev["step_wide_s0"])
        sw = {"slots_only": sum(x["variant_only"] for x in per.values()),
              "step_wide_only": sum(x["baseline_only"] for x in per.values()),
              "slots_hits": sum(x["variant"] for x in per.values()),
              "step_wide_hits": sum(x["baseline"] for x in per.values()),
              "n": sum(x["n"] for x in per.values()), "per_seed": per}
        sw["p"] = mcnemar_exact(sw["slots_only"], sw["step_wide_only"])
        sw["higher"] = sw["slots_only"] > sw["step_wide_only"]
        out["vs_step_wide"] = sw
    complete = len(slots) == 2
    if complete and all(reach):
        out["word"], out["why"] = "CARRIES", "both slots seeds reach 70%"
    elif out["vs_step_wide"] is None or not complete:
        out["word"], out["why"] = "UNDECIDED", "an arm needed for the word was left out (--allow-missing)"
    else:
        sw = out["vs_step_wide"]
        if sw["p"] < ALPHA and sw["higher"]:
            out["word"], out["why"] = "PARTIAL", (f"not both seeds at 70% but slots pooled beats step_wide "
                                                  f"(+{sw['slots_only']}/-{sw['step_wide_only']}, p={sw['p']:.3g})")
        else:
            out["word"], out["why"] = "NO", (f"not both seeds at 70% and slots pooled does not beat step_wide at "
                                             f"p < 0.05 (+{sw['slots_only']}/-{sw['step_wide_only']}, p={sw['p']:.3g})")
    return out


def cmd_wm(a) -> int:
    allow = split_missing(a.allow_missing)
    arms = [x for x in WM_ARMS if x not in allow]
    res = {"root": a.root, "allow_missing": sorted(allow), "rules": RULES, "bars": {}, "display": {}}
    ev = {}
    for arm in arms:
        d = os.path.join(a.root, "wm", arm)
        need(f"{d}/eval_play/cases.npz", f"{arm} eval_play")
        ev[arm] = r9c_read.events(d)
    print("== Structure from pixels: held-out play P-events (h = 8, shake windows out, moved, free/contact/release; hit = err <= 2 u) ==")
    pw = wm_p_words(ev, allow)
    res["structure"] = pw
    for s, x in pw["per_seed"].items():
        print(f"{s:13s} {x['hits']}/{x['n']} = {100 * x['rate']:.2f}%   reaches 70%: {pw['reach_70'][s]}")
    if "step_wide_s0" in ev:
        h = ev["step_wide_s0"]["hit"]
        print(f"{'step_wide_s0':13s} {int(h.sum())}/{h.size} = {100 * h.mean():.2f}%")
    sw = pw["vs_step_wide"]
    if sw:
        for s, x in sw["per_seed"].items():
            print(f"  {s} vs step_wide_s0: +{x['variant_only']}/-{x['baseline_only']} (n={x['n']})")
        print(f"  pooled slots vs step_wide: +{sw['slots_only']}/-{sw['step_wide_only']}  p={sw['p']:.3g}")
    print(f"WORD (structure): {pw['word']}   decided by: {pw['why']}")
    for r in ("CARRIES", "WM PARTIAL", "NO"):
        print(f"   rule {r}: {RULES[r]}")
    # display
    print("\n== Display: eval_disp (sets pooled), 8 steps, shake windows out ==")
    disp = {}
    for arm in arms:
        disp[arm] = display_numbers(os.path.join(a.root, "wm", arm))
        disp[arm]["meets"] = meets_display(disp[arm]["pooled"])
        for nm, b in [("pooled", disp[arm]["pooled"])] + sorted(disp[arm]["per_set"].items()):
            print(f"{arm:13s} {nm:7s} readout<=1u {b['kread']['num']}/{b['kread']['den']} "
                  f"({100 * b['kread']['rate']:.2f}%)  moved<=2u {b['moved']['num']}/{b['moved']['den']} "
                  f"({100 * b['moved']['rate']:.2f}%)  still<=1u {b['still']['num']}/{b['still']['den']} "
                  f"({100 * b['still']['rate']:.2f}%)")
        print(f"{'':13s} pooled meets: {disp[arm]['meets']}")
    slots = [s for s in ("slots_s0", "slots_s1") if s in arms]
    if len(slots) == 2:
        dw = "DISPLAYABLE" if all(disp[s]["meets"]["all"] for s in slots) else "NOT DISPLAYABLE"
        why = "both slots seeds meet all three" if dw == "DISPLAYABLE" else \
            "; ".join(f"{s}: {k}" for s in slots for k, v in disp[s]["meets"].items() if k != "all" and not v)
    else:
        dw, why = "UNDECIDED", "a slots seed left out (--allow-missing)"
    res["display"] = {"arms": disp, "word": dw, "why": why}
    print(f"WORD (display): {dw}   decided by: {why}")
    print(f"   rule: {RULES['DISPLAYABLE']}")
    # bars
    print("\n== Section 6 bars and F-i / F-ii from each model's main eval (measurements, no word) ==")
    for arm in arms:
        bt = bars_table(os.path.join(a.root, "wm", arm))
        res["bars"][arm] = bt
        print(f"-- {arm}  verdict {bt['verdict']}")
        for k, v in bt["rows"].items():
            print(f"   {k:22s} {v['num']}/{v['den']} = {100 * v['rate']:.2f}%  bar {100 * v['threshold']:.1f}%  "
                  f"{'met' if v['met'] else 'not met'}")
        for h, v in bt["a_iv"].items():
            print(f"   a_iv h{h:<3s} n={v['n']} median {v['median']:.2f}  floor {v['better_floor']:.2f}  "
                  f"ratio {v['ratio']:.2f}  (a_iv met {bt['a_iv_met']})")
    write_json(a.out, res)
    return 0


# ---------------------------------------------------------------- chooser
SCENE_SETS = ("dist", "top")
FORECASTS = ("k1", "sim", "wm")
WM_NAME = "slots_s0"


def chooser_dir(a_root: str, sset: str, fc: str) -> str:
    return os.path.join(a_root, "chooser", f"{sset}_{fc}" if fc != "wm" else f"{sset}_wm_{WM_NAME}")


def read_run(d: str) -> tuple:
    parts = sorted(glob.glob(os.path.join(d, "p*", "index.json")))
    if not parts:
        raise SystemExit(f"MISSING chooser parts under {d}")
    rows, episodes, replans = [], [], {}
    for p in parts:
        rows += load_json(p)["truth"]["rows"]
        episodes += load_json(p)["episodes"]
        cj = os.path.join(os.path.dirname(p), "chooser.json")
        replans.update(load_json(cj)["replans"])
    ids = [r["scene_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate scene_id across the parts of {d}")
    return rows, episodes, replans


def q_of(v: list, f: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(f * len(v))) - 1)] if v else float("nan")


def cmd_chooser(a) -> int:
    allow = split_missing(a.allow_missing)
    res = {"root": a.root, "allow_missing": sorted(allow), "sets": {}, "note": "measurement only, no word (#28)"}
    for sset in SCENE_SETS:
        rows, eps, rep = {}, {}, {}
        for fc in FORECASTS:
            if fc in allow:
                continue
            rows[fc], eps[fc], rep[fc] = read_run(chooser_dir(a.root, sset, fc))
        out = {"arms": {}, "paired": {}}
        print(f"== chooser, scene set {sset} ==")
        for fc in rows:
            s = summarise(rows[fc])
            out["arms"][fc] = s
            print(f"{fc:4s} {s['successes']:5d}/{s['scenes']:<5d} {100 * s['rate']:6.2f}%  timeouts {s['timeouts']}")
        for x, y in (("sim", "k1"), ("wm", "k1"), ("wm", "sim")):
            if x in rows and y in rows:
                r = pair(rows[x], rows[y], f"chooser {sset}: {x} vs {y}")
                out["paired"][f"{x}_vs_{y}"] = r
                print(f"  {x} vs {y}: {fmt_pair(r)}")
        if "wm" in rep:
            sps = sorted({e["seed_path"] for e in eps["wm"]})
            errs = [e for sp in sps for x in rep["wm"][sp] for e in x["err_obj"]]
            out["wm_error_vs_sim"] = {"n": len(errs), "median": q_of(errs, 0.5), "p95": q_of(errs, 0.95)}
            print(f"  wm forecast error against the sim copy: n={len(errs)} median {q_of(errs, 0.5):.3f} u  "
                  f"p95 {q_of(errs, 0.95):.3f} u")
        res["sets"][sset] = out
    write_json(a.out, res)
    return 0


# ---------------------------------------------------------------- main
def write_json(path: str, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("->", path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("policy", cmd_policy), ("wm", cmd_wm), ("chooser", cmd_chooser)):
        sp = sub.add_parser(name)
        sp.add_argument("--root", required=True)
        sp.add_argument("--out", required=True)
        sp.add_argument("--allow-missing", default="", help="comma list of arm names to leave out")
        sp.set_defaults(fn=fn)
    a = p.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
