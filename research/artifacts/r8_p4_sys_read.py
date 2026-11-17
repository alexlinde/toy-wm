"""R8 Phase 3 read (design 2026-11-14_r8_design.md amendments #11, #12): System 2 arms vs token-fed policy (TOK).
Run with cwd = repo root:
  PYTHONPATH=<repo> python p3_read.py <out.json> <scripts dir> <sysroot> <tokroot> <lang seeds e.g. 0,1,2> [notok]
  PYTHONPATH=<repo> python p3_read.py selftest <scripts dir>
Reads <sysroot>/<arm>_l<L>_<suite>/system.json (arm sys2|sys2h; suites f5_heldout, f5_recovery; sys2 also f5x2_heldout)
and <tokroot>/{heldout_f5,heldout_rec}. `notok` skips everything needing TOK. TOK is replicated per language seed."""
import json, os, sys
from collections import Counter

SINGLE = ("f5_heldout", "f5_recovery"); X2 = "f5x2_heldout"
TOKDIR = {"f5_heldout": "heldout_f5", "f5_recovery": "heldout_rec"}
ARMS = ("sys2", "sys2h")          # Phase 4: the one-call done rule (SYS-1) was stripped


def le(cnt, n, num, den): return cnt * den <= num * n          # cnt/n <= num/den, integers only


def pick(rows, ho=None):
    """rows {key: row} -> subset, ho False = trained, True = never-trained, None = all."""
    return {k: r for k, r in rows.items() if ho is None or bool(r["heldout"]) == ho}


def table(rows):
    n = len(rows); v = list(rows.values())
    c = lambda f: sum(1 for r in v if f(r))
    return {"succ": c(lambda r: r["success"]), "n": n, "false_done": c(lambda r: r["false_done"]),
            "missed_done": c(lambda r: r["missed_done"]), "wrong_pair": c(lambda r: r["wrong_pair"]),
            "refused": c(lambda r: r["termination"] == "refused"), "timeout": c(lambda r: r["termination"] == "timeout"),
            "grounding_correct": c(lambda r: r["grounding_correct"]),
            "mean_steps": sum(r["steps"] for r in v) / n if n else None, "mean_calls": sum(r["n_calls"] for r in v) / n if n else None}


def verdict_cmp(r6, arm, ref, seed_totals=None):
    """arm/ref {key: bool}. LEVER needs delta>0, p<.05 and (seed_totals) no seed with arm below ref."""
    cm = r6.compare(arm, ref); reg = r6.regress_flag(cm)
    lever = cm["delta"] > 0 and cm["p"] < 0.05 and (seed_totals is None or all(a >= b for a, b in seed_totals))
    cm["regress"] = reg; cm["verdict"] = "REGRESS" if reg else ("LEVER" if lever else "NO REGRESS")
    return cm


def load_sys(sysroot, seeds):
    S = {}                                    # S[arm][suite][L] = {scene_id: row}
    for arm in ARMS:
        for suite in SINGLE + ((X2,) if arm == "sys2" else ()):
            for L in seeds:
                p = f"{sysroot}/{arm}_l{L}_{suite}/system.json"
                assert os.path.isfile(p), f"missing system run {p}"
                rows = [r for r in json.load(open(p))["rows"] if not r.get("skipped")]
                ids = [r["scene_id"] for r in rows]
                assert len(ids) == len(set(ids)) and ids, f"duplicate/empty scene ids in {p}"
                S.setdefault(arm, {}).setdefault(suite, {})[L] = {r["scene_id"]: r for r in rows}
    return S


def load_tok(r6, tokroot, S, seeds):
    """-> T[suite] = {sid: (bool success_excl, row)}; asserts census ids == system ids and heldout flags agree."""
    T = {}
    for suite in SINGLE:
        d = f"{tokroot}/{TOKDIR[suite]}"
        assert os.path.isfile(d + "/index.json"), f"missing TOK census {d}"
        cell = r6.load_cell(d, True)
        T[suite] = {sid: (bool(r6.view_excl(rec)), rec["row"]) for sid, rec in cell.items()}
        for arm in S:
            for L in seeds:
                sy = S[arm][suite][L]
                assert (set(sy) <= set(T[suite])) if arm == "sys2h" else (set(sy) == set(T[suite])), (f"scene ids differ: TOK {d} ({len(T[suite])}) vs {arm} l{L} {suite} ({len(sy)}); "
                    f"only-TOK {sorted(set(T[suite]) - set(sy))[:3]} only-sys {sorted(set(sy) - set(T[suite]))[:3]}")
                assert all(bool(sy[s]["heldout"]) == bool(T[suite][s][1]["heldout"]) for s in sy), f"heldout flag mismatch {suite} {arm} l{L}"
    return T


def sysbool(S, arm, suites, seeds, ho):
    return {(L, su, s): bool(r["success"]) for su in suites for L in seeds for s, r in pick(S[arm][su][L], ho).items()}


def tokbool(T, suites, seeds, ho):
    return {(L, su, s): v[0] for su in suites for L in seeds for s, v in T[su].items() if bool(v[1]["heldout"]) == ho}


def main(out, scripts, sysroot, tokroot, seeds, notok):
    sys.path.insert(0, scripts)
    import r6_read as r6
    S = load_sys(sysroot, seeds); R = {"seeds": seeds, "notok": notok}
    T = None if notok else load_tok(r6, tokroot, S, seeds)
    # ---- tables
    R["tables"] = {}
    for arm in S:
        for su in S[arm]:
            for ho, nm in ((False, "trained"), (True, "never_trained")):
                e = {f"l{L}": table(pick(S[arm][su][L], ho)) for L in seeds}
                e["pooled"] = table({(L, s): r for L in seeds for s, r in pick(S[arm][su][L], ho).items()})
                R["tables"][f"{arm}/{su}/{nm}"] = e
                p = e["pooled"]
                print(f"{arm:5s} {su:12s} {nm:13s} " + " ".join(f"l{L}:{e[f'l{L}']['succ']}/{e[f'l{L}']['n']}" for L in seeds) +
                      f" | pool {p['succ']}/{p['n']} fd{p['false_done']} md{p['missed_done']} wp{p['wrong_pair']} ref{p['refused']} to{p['timeout']} "
                      f"steps {p['mean_steps'] and round(p['mean_steps'], 1)} calls {p['mean_calls'] and round(p['mean_calls'], 1)}")
    # ---- S-i
    if not notok:
        tr_t = tokbool(T, SINGLE, seeds, False); tr_s = sysbool(S, "sys2", SINGLE, seeds, False)
        tot = lambda d, L: sum(v for k, v in d.items() if k[0] == L)
        st = [(tot(tr_s, L), tot(tr_t, L)) for L in seeds]
        si = {"pooled": verdict_cmp(r6, tr_s, tr_t, st), "seed_totals_sys2_vs_tok": st,
              "per_seed": {f"l{L}": verdict_cmp(r6, {k: v for k, v in tr_s.items() if k[0] == L}, {k: v for k, v in tr_t.items() if k[0] == L}) for L in seeds},
              "per_suite": {su: verdict_cmp(r6, sysbool(S, "sys2", (su,), seeds, False), tokbool(T, (su,), seeds, False)) for su in SINGLE}}
        R["S-i"] = si; f = lambda c: f"{c['s_arm']} vs TOK {c['s_ref']} of {c['n']} d{c['delta']} p={c['p']:.3f} {c['verdict']}"
        print("S-i pooled:", f(si["pooled"]), "| seed totals", st)
        for k, c in {**si["per_seed"], **si["per_suite"]}.items(): print("   ", k, f(c))
    # ---- S-ii .. S-iv (sys2)
    pool1 = table({(L, su, s): r for su in SINGLE for L in seeds for s, r in pick(S["sys2"][su][L], False).items()})
    x2 = R["tables"][f"sys2/{X2}/trained"]
    R["S-ii"] = {"false_done": [pool1["false_done"], pool1["n"]], "missed_done": [pool1["missed_done"], pool1["n"]],
                 "verdict": "MET" if le(pool1["false_done"], pool1["n"], 2, 100) and le(pool1["missed_done"], pool1["n"], 2, 100) else "MISSED",
                 "two_clause_trained": [x2["pooled"]["false_done"], x2["pooled"]["missed_done"], x2["pooled"]["n"]],
                 "never_trained_single": {su: [R["tables"][f"sys2/{su}/never_trained"]["pooled"][k] for k in ("false_done", "missed_done", "n")] for su in SINGLE}}
    R["S-iii"] = {"wrong_pair": [pool1["wrong_pair"], pool1["n"]], "grounding_correct": [pool1["grounding_correct"], pool1["n"]],
                  "verdict": "MET" if le(pool1["wrong_pair"], pool1["n"], 1, 100) else "MISSED",
                  "per_suite": {su: R["tables"][f"sys2/{su}/trained"]["pooled"] for su in SINGLE + (X2,)}}
    xp = x2["pooled"]; R["S-iv"] = {"pooled": [xp["succ"], xp["n"]], "per_seed": {L: [x2[f"l{L}"]["succ"], x2[f"l{L}"]["n"]] for L in seeds},
                                    "verdict": "MET" if xp["succ"] * 100 >= 85 * xp["n"] else "MISSED"}
    print("S-ii", R["S-ii"]["verdict"], "false_done", R["S-ii"]["false_done"], "missed_done", R["S-ii"]["missed_done"], "| x2 trained fd/md/n", R["S-ii"]["two_clause_trained"],
          "| never-trained single fd/md/n", R["S-ii"]["never_trained_single"])
    print("S-iii", R["S-iii"]["verdict"], "wrong_pair", R["S-iii"]["wrong_pair"], "grounding_correct", R["S-iii"]["grounding_correct"],
          "| per suite wp/gc/n", {su: [t["wrong_pair"], t["grounding_correct"], t["n"]] for su, t in R["S-iii"]["per_suite"].items()})
    print("S-iv", R["S-iv"]["verdict"], R["S-iv"]["pooled"], R["S-iv"]["per_seed"])
    # ---- reported
    R["reported"] = {}
    s2 = sysbool(S, "sys2", SINGLE, seeds, False)
    for a in ("sys2h",):
        ab = sysbool(S, a, SINGLE, seeds, False)      # sys2h drops rows with no held-out phrasing: compare on its rows
        c = r6.compare(ab, {k: s2[k] for k in ab}); pa = R["tables"]
        c["arm_false_done"] = sum(pa[f"{a}/{su}/trained"]["pooled"]["false_done"] for su in SINGLE)
        c["arm_missed_done"] = sum(pa[f"{a}/{su}/trained"]["pooled"]["missed_done"] for su in SINGLE)
        R["reported"][f"{a}_vs_sys2"] = c
        print(f"{a} vs sys2 (trained single): {c['s_arm']} vs {c['s_ref']} of {c['n']} p={c['p']:.3f} | {a} fd {c['arm_false_done']} md {c['arm_missed_done']}")
    fail = Counter(r["termination"] + ("+false_done" if r["false_done"] else "") + ("+wrong_pair" if r["wrong_pair"] else "") + (":" + str(r["refusal_reason"]) if r["refusal_reason"] else "")
                   for su in SINGLE + (X2,) for L in seeds for r in pick(S["sys2"][su][L], False).values() if not r["success"])
    R["reported"]["sys2_failed_trained_termination"] = dict(fail); print("sys2 failed trained rows:", dict(fail))
    calls = {}
    for a in S:
        v = [r for su in S[a] for L in seeds for r in S[a][su][L].values()]
        calls[a] = {k: sum(r[k] for r in v) for k in ("done_false_yes", "done_false_no", "n_done_calls", "whatnow_wrong", "n_whatnow_calls")}
    R["reported"]["call_errors"] = calls; print("call errors (all rows):", calls)
    if not notok:
        nt = verdict_cmp(r6, sysbool(S, "sys2", SINGLE, seeds, True), tokbool(T, SINGLE, seeds, True))
        R["reported"]["never_trained_sys2_vs_tok"] = nt
        print(f"never-trained sys2 vs TOK: {nt['s_arm']} vs {nt['s_ref']} of {nt['n']} p={nt['p']:.3f} {nt['verdict']}")
        lost = Counter()
        for su in SINGLE:
            for L in seeds:
                for s, r in pick(S["sys2"][su][L], False).items():
                    if T[su][s][0] and not r["success"]:
                        lost[r["termination"] + "".join(f"+{k}" for k in ("false_done", "missed_done", "wrong_pair") if r[k])] += 1
        R["reported"]["tok_ok_sys2_fail"] = dict(lost); print("TOK ok / sys2 fail:", dict(lost))
    json.dump(R, open(out, "w"), indent=1, default=str)


def selftest(scripts):
    sys.path.insert(0, scripts); import r6_read as r6
    row = lambda ho, ok: {"heldout": ho, "success": ok}
    tok = {("a", 1): True, ("b", 1): False, ("c", 1): True}
    k = lambda L: {(L, "s", x): v for (x, _), v in tok.items()}
    T = {}; [T.update(k(L)) for L in (0, 1)]                        # TOK replicated per L
    sy = {(0, "s", "a"): True, (0, "s", "b"): True, (0, "s", "c"): True, (1, "s", "a"): True, (1, "s", "b"): False, (1, "s", "c"): False}
    c = verdict_cmp(r6, sy, T, [(3, 2), (1, 2)])
    assert (c["n"], c["s_arm"], c["s_ref"], c["arm_only"], c["ref_only"]) == (6, 4, 4, 1, 1), c
    assert c["verdict"] == "NO REGRESS"
    assert pick({1: row(True, 1), 2: row(False, 1)}, False) == {2: row(False, 1)}
    assert le(2, 100, 2, 100) and not le(3, 100, 2, 100) and le(2, 144, 1, 100) is False
    try: r6.compare({1: True}, {2: True}); assert 0
    except ValueError: pass
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "selftest": selftest(sys.argv[2])
    else:
        notok = len(sys.argv) == 7; assert len(sys.argv) in (6, 7) and (not notok or sys.argv[6] == "notok"), "usage: see docstring"
        main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5].split(",")], notok)
