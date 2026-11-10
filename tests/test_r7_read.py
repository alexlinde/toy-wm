"""r7_read: pure-verdict fixture matrices (boundaries, MIXED, NA) + an
end-to-end run of every subcommand on tiny fake eval dirs. No runs/."""
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

_scripts = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_scripts))
import r6_read  # noqa: E402
import r7_read as r7  # noqa: E402

_t = Path(__file__).resolve().parent / "test_r6_read.py"
_spec = importlib.util.spec_from_file_location("_t6", _t)
_t6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_t6)
mk_dir = _t6.mk_dir


def C(n, s_arm, s_ref, b, c, p):
    return {"n": n, "s_arm": s_arm, "s_ref": s_ref, "arm_only": b,
            "ref_only": c, "p": p, "delta": s_arm - s_ref}


FAV = C(108, 20, 5, 15, 0, 0.0001)
NUL = C(108, 6, 5, 3, 2, 0.9)
UNF = C(108, 2, 20, 0, 18, 0.0001)


# ---------------------------------------------------------------- Q-e
def test_endgame_closure_boundaries():
    c3 = {(0, "a"), (0, "b"), (1, "c"), (1, "d")}
    succ = {k: False for k in c3}
    succ[(0, "a")] = succ[(0, "b")] = True
    r = r7.endgame_closure(c3, succ)
    assert r["verdict"] == "PASS" and r["closure"] == 0.5
    assert (r["solved"], r["n_c3"]) == (2, 4)
    succ[(0, "b")] = False                     # 1/4
    assert r7.endgame_closure(c3, succ)["verdict"] == "FAIL"
    odd = {(0, str(i)) for i in range(5)}      # 2/5 fail, 3/5 pass
    s = {k: i < 2 for i, k in enumerate(sorted(odd))}
    assert r7.endgame_closure(odd, s)["verdict"] == "FAIL"
    s = {k: i < 3 for i, k in enumerate(sorted(odd))}
    assert r7.endgame_closure(odd, s)["verdict"] == "PASS"


def test_endgame_closure_na_and_missing():
    r = r7.endgame_closure(set(), {(0, "x"): True})
    assert r["verdict"] == "NA" and r["closure"] is None and r["n_c3"] == 0
    with pytest.raises(ValueError):
        r7.endgame_closure({(0, "a")}, {})


# ---------------------------------------------------------- Q-g(b) TF
def tfv(ps, c):
    return r7.tf_acquisition_verdict(ps, c)


def test_tf_acquisition_matrix():
    ok = {0: (4, 36), 1: (4, 36), 2: (0, 36)}       # exactly 4/36 on 2
    assert tfv(ok, FAV) == "ACQUIRED"
    assert tfv({0: (4, 36), 1: (3, 36), 2: (3, 36)}, FAV) == "PARTIAL"
    assert tfv({0: (9, 36), 1: (0, 36), 2: (0, 36)}, FAV) == "PARTIAL"
    assert tfv({0: (5, 36), 1: (6, 36), 2: (7, 36)}, FAV) == "ACQUIRED"
    assert tfv(ok, NUL) == "NOT_ACQUIRED"
    assert tfv(ok, UNF) == "NOT_ACQUIRED"
    assert tfv(ok, C(108, 20, 5, 15, 0, 0.05)) == "NOT_ACQUIRED"  # strict
    assert tfv(ok, C(108, 20, 5, 15, 0, 0.0499)) == "ACQUIRED"
    assert tfv({0: (0, 36)}, NUL) == "NOT_ACQUIRED"
    with pytest.raises(ValueError):
        tfv({}, FAV)


# --------------------------------------------------------------- Q-d
def test_retention_boundaries_and_na():
    assert r7.retention_verdict(60, 80, 75) == {"verdict": "PASS",
                                                "ratio": 0.75}
    assert r7.retention_verdict(60, 80, 74)["verdict"] == "FAIL"
    assert r7.retention_verdict(60, 80, 90)["verdict"] == "PASS"
    assert r7.retention_verdict(60, 80, 50)["verdict"] == "FAIL"
    assert r7.retention_verdict(60, 60, 70) == {"verdict": "NA",
                                                "ratio": None}
    assert r7.retention_verdict(60, 55, 70)["verdict"] == "NA"
    assert Fraction(3, 4) == r7.RETENTION_MIN


def test_qd_verdict_matrix():
    clean = {"F1": False, "F3": False}
    both = {"F2": "PASS", "TF1": "PASS"}
    assert r7.qd_verdict(both, ["F2", "TF1"], clean)["verdict"] == "PASS"
    mixed = {"F2": {"verdict": "PASS"}, "TF1": {"verdict": "FAIL"}}
    v = r7.qd_verdict(mixed, ["F2", "TF1"], clean)
    assert v["verdict"] == "FAIL" and v["failing_families"] == ["TF1"]
    assert r7.qd_verdict(mixed, ["F2"], clean)["verdict"] == "PASS"
    v = r7.qd_verdict(both, ["F2", "TF1"], {"F1": True, "F3": False})
    assert v["verdict"] == "FAIL" and v["regress"] == ["F1"]
    na = {"F2": "NA"}
    assert r7.qd_verdict(na, ["F2"], clean)["verdict"] == "FAIL"
    with pytest.raises(ValueError):
        r7.qd_verdict(both, ["F2", "TF2"], clean)
    with pytest.raises(ValueError):
        r7.qd_verdict(both, ["F2"], {"F1": False})
    with pytest.raises(ValueError):
        r7.qd_verdict(both, [], clean)


# ---------------------------------------------------------------- K2
def test_k2_stop_matrix():
    flat = C(108, 66, 66, 5, 5, 1.0)
    small = C(108, 70, 66, 8, 4, 0.4)           # closure 4/42 < 1/4
    assert r7.k2_stop({"F1": flat, "F2": small, "F3": flat})
    # closure exactly 1/4 (N-ref=40 -> +10), p>=0.05: not stop
    q = C(108, 78, 68, 10, 0, 0.06)
    assert Fraction(10, 40) == Fraction(1, 4)
    assert not r7.k2_stop({"F1": flat, "F2": q, "F3": flat})
    just = C(108, 77, 68, 9, 0, 0.06)           # 9/40 < 1/4
    assert r7.k2_stop({"F1": flat, "F2": just, "F3": flat})
    assert not r7.k2_stop({"F1": flat, "F2": FAV, "F3": flat})   # MIXED
    assert not r7.k2_stop({"F1": FAV, "F2": flat, "F3": flat})
    # a significant LOSS is no favourable move: it does not block the stop
    assert r7.k2_stop({"F1": flat, "F2": flat, "F3": UNF})
    ceil = C(108, 108, 108, 0, 0, 1.0)
    assert r7.k2_stop({"F1": ceil, "F2": flat, "F3": flat})
    with pytest.raises(ValueError):
        r7.k2_stop({"F1": flat, "F2": flat})


# ------------------------------------------------ P1 / base selection
def test_p1_pass():
    ok = {"F1": False, "F2": False, "F3": False}
    assert r7.p1_pass(ok)
    for f in ok:
        assert not r7.p1_pass({**ok, f: True})
    with pytest.raises(ValueError):
        r7.p1_pass({"F1": False, "F2": False})


def test_select_base_matrix():
    ok = {"regress_flags": {"F1": False, "F2": False, "F3": False}}
    bad = {"regress_flags": {"F1": False, "F2": True, "F3": False}}
    pos = {"f2_cmp": FAV, "regress_flags": {"F1": False, "F3": False}}
    assert r7.select_base(ok, None)["base"] == "B*"
    assert r7.select_base(ok, pos)["base"] == "B*pos"
    assert r7.select_base(bad, pos)["base"] == "united_nt"      # K1
    assert r7.select_base(bad, None)["base"] == "united_nt"
    assert r7.select_base(ok, {**pos, "f2_cmp": NUL})["base"] == "B*"
    assert r7.select_base(
        ok, {**pos, "f2_cmp": C(108, 20, 5, 15, 0, 0.05)})["base"] == "B*"
    reg = {**pos, "regress_flags": {"F1": False, "F3": True}}
    assert r7.select_base(ok, reg)["base"] == "B*"                # MIXED


# ------------------------------------------ amendment #2: F4 handling
def test_select_base4_matrix():
    ok3 = {"F1": False, "F2": False, "F3": False}
    bstar = {"regress_flags": ok3}
    b4 = {"regress_flags_vs_a0": dict(ok3),
          "regress_flags_vs_bstar": dict(ok3)}
    f4_ok = C(648, 560, 547, 30, 17, 0.07)
    f4_unf = C(648, 520, 547, 10, 37, 0.0001)
    sel = r7.select_base4
    r = sel(bstar, b4, f4_ok)
    assert (r["base"], r["f4"]) == ("B*4", "R7")
    # F4 alone: unfavourable p<0.05 -> B*, F4 to R8 (MIXED: F1-F3 fine)
    r = sel(bstar, b4, f4_unf)
    assert (r["base"], r["f4"]) == ("B*", "R8") and "t3ref" in r["reason"]
    # pooled delta boundary: -5% of 648 = -32.4 (p not significant)
    assert sel(bstar, b4, C(648, 515, 547, 20, 52, 0.06))["base"] == "B*4"
    assert sel(bstar, b4, C(648, 514, 547, 20, 53, 0.06))["base"] == "B*"
    # MIXED: F4 fine but F1 REGRESS vs B*
    reg = {**b4, "regress_flags_vs_bstar": {**ok3, "F1": True}}
    r = sel(bstar, reg, f4_ok)
    assert r["base"] == "B*" and "vs B* F1" in r["reason"]
    # MIXED: F4 fine, no REGRESS vs B*, but B*4 fails P1 vs A0 (F2)
    p1x = {**b4, "regress_flags_vs_a0": {**ok3, "F2": True}}
    assert sel(bstar, p1x, f4_ok)["base"] == "B*"
    # every condition fails at once: all reasons listed
    r = sel(bstar, {"regress_flags_vs_a0": {**ok3, "F3": True},
                    "regress_flags_vs_bstar": {**ok3, "F3": True}}, f4_unf)
    assert r["base"] == "B*" and r["reason"].count(";") == 2
    # fallback under K1 (B* fails P1) is united_nt; the B*4 rule itself is
    # literal (its three conditions only)
    k1 = {"regress_flags": {**ok3, "F2": True}}
    assert sel(k1, p1x, f4_ok)["base"] == "united_nt"
    assert sel(k1, b4, f4_ok)["base"] == "B*4"
    with pytest.raises(ValueError):
        sel(bstar, {"regress_flags_vs_a0": ok3,
                    "regress_flags_vs_bstar": {"F1": False}}, f4_ok)


def test_qd_f4_role_and_flag():
    assert r7.qd_f4_role(FAV) == "retention"
    assert r7.qd_f4_role(NUL) == "regress"
    assert r7.qd_f4_role(UNF) == "regress"
    assert r7.qd_f4_role(C(108, 20, 5, 15, 0, 0.05)) == "regress"
    clean = {"F1": False, "F3": False}
    v = r7.qd_verdict({"F2": "PASS"}, ["F2"], {**clean, "F4": True})
    assert v["verdict"] == "FAIL" and v["regress"] == ["F4"]
    v = r7.qd_verdict({"F2": "PASS", "F4": "FAIL"}, ["F2", "F4"], clean)
    assert v["failing_families"] == ["F4"]


# --------------------------------------------------------- end-to-end
def run(argv):
    old = sys.argv
    sys.argv = ["r7_read.py"] + argv
    try:
        r7.main()
    finally:
        sys.argv = old


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setitem(r6_read._AUDIT, "fn",
                        lambda d: {"exploit_ids": []})
    return tmp_path


def bits(k, n=20):
    return [i < k for i in range(n)]


def put(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return str(p)


def test_cli_qg(env):
    root = str(env)
    n = 20
    # ref F2: 6 successes, scenes 12..15 are C3, the rest C1
    t1 = [3 if 12 <= i < 16 else -1 for i in range(n)]
    fd = [4.0 if 12 <= i < 16 else 20.0 for i in range(n)]
    m = {"ref": {}, "A2": {}}
    for arm in m:
        for s in (0, 1):
            d = {}
            for f in ("F1", "F2", "F3", "TF1", "TF2"):
                if arm == "ref":
                    k = {"F1": 19, "F2": 6, "F3": 19}.get(f, 0)
                    d[f] = mk_dir(root, f"{arm}{s}{f}", bits(k), t1, fd)
                else:
                    k = {"F1": 19, "F2": 14, "F3": 19, "TF1": 5,
                         "TF2": 5 if s == 0 else 1}[f]
                    d[f] = mk_dir(root, f"{arm}{s}{f}", bits(k))
            m[arm][str(s)] = d
    run(["qg", "--manifest", put(env, "m.json", m),
         "--out", str(env / "o.json")])
    o = json.load(open(env / "o.json"))
    a = o["arms"]["A2"]
    assert o["ref_taxonomy"] == {"C1": 20, "C2": 0, "C3": 8, "EXPLOIT": 0}
    assert a["qe"]["n_c3"] == 8 and a["qe"]["solved"] == 4
    assert a["qe"]["verdict"] == "PASS"
    assert a["qg_a"]["verdict"]["base"] == "CLOSE"
    assert a["qg_b"]["TF1"]["verdict"] == "ACQUIRED"
    assert a["qg_b"]["TF2"]["verdict"] == "PARTIAL"
    assert a["K2"] is False
    assert a["exploit"]["F2"]["exploit"] == 0
    assert o["verdicts"]["A2"]["qe"] == "PASS"
    assert o["regress_families"] == ["F1", "F3"]      # no F4: as before


def test_cli_qd(env):
    root = str(env)
    ks = {"ref": {"F1": 19, "F2": 8, "F3": 19, "TF1": 0},
          "rl": {"F1": 19, "F2": 18, "F3": 19, "TF1": 10},
          "D1": {"F1": 19, "F2": 16, "F3": 19, "TF1": 7}}
    m = {a: {str(s): {f: mk_dir(root, f"{a}{s}{f}", bits(k))
                      for f, k in kk.items()} for s in (0, 1)}
         for a, kk in ks.items()}
    mp = put(env, "m.json", m)
    run(["qd", "--manifest", mp, "--out", str(env / "o.json")])
    o = json.load(open(env / "o.json"))
    assert o["verdicts"] == {"D1": "PASS"}
    assert o["arms"]["D1"]["retention"]["F2"]["ratio"] == 0.8
    run(["qd", "--manifest", mp, "--out", str(env / "o2.json"),
         "--required-families", "F2,TF1"])
    o = json.load(open(env / "o2.json"))
    assert o["verdicts"] == {"D1": "FAIL"}                     # MIXED
    assert o["arms"]["D1"]["qd"]["failing_families"] == ["TF1"]
    assert o["arms"]["D1"]["retention"]["TF1"]["ratio"] == 0.7


def test_cli_p1(env):
    root = str(env)

    def mk(arm, ks):
        return {str(s): {f: mk_dir(root, f"{arm}{s}{f}", bits(k))
                         for f, k in ks.items()} for s in (0, 1)}
    good = {"F1": 19, "F2": 8, "F3": 19}
    m = {"a0": mk("a0", good),
         "bstar": mk("bs", {"F1": 19, "F2": 14, "F3": 19}),
         "bstarpos": mk("bp", {"F1": 19, "F2": 18, "F3": 19})}
    run(["p1", "--manifest", put(env, "m.json", m),
         "--out", str(env / "o.json")])
    o = json.load(open(env / "o.json"))
    assert o["bstar"]["p1_pass"] is True
    assert o["bstar"]["f2_paired"]["delta"] == 12
    assert o["selection"]["base"] == "B*pos"
    # B* regresses F1 -> K1, united_nt
    m["bstar"] = mk("bt", {"F1": 12, "F2": 14, "F3": 19})
    run(["p1", "--manifest", put(env, "m2.json", m),
         "--out", str(env / "o2.json")])
    o = json.load(open(env / "o2.json"))
    assert o["bstar"]["regress_flags"]["F1"] is True
    assert o["selection"]["base"] == "united_nt"


def _arm(root, arm, ks):
    return {str(s): {f: mk_dir(root, f"{arm}{s}{f}", bits(k))
                     for f, k in ks.items()} for s in (0, 1)}


def test_cli_qg_f4_regress_family(env):
    root = str(env)
    base = {"F1": 19, "F2": 6, "F3": 19, "TF1": 0, "TF2": 0, "F4": 18}
    m = {"ref": _arm(root, "ref", base),
         "A2": _arm(root, "a2", {**base, "F2": 14, "F4": 12})}
    run(["qg", "--manifest", put(env, "m.json", m),
         "--out", str(env / "o.json")])
    o = json.load(open(env / "o.json"))
    assert o["regress_families"] == ["F1", "F3", "F4"]
    v = o["arms"]["A2"]["qg_a"]["verdict"]
    assert v["regress"] == ["F4"] and v["label"].endswith("+REGRESS(F4)")
    assert "F4" in o["arms"]["A2"]["exploit"]
    m["A2"]["1"].pop("F4")                       # partial F4: loud
    with pytest.raises(ValueError, match="F4"):
        run(["qg", "--manifest", put(env, "m2.json", m),
             "--out", str(env / "o2.json")])


def test_cli_qd_f4_roles(env):
    root = str(env)
    ks = {"ref": {"F1": 19, "F2": 8, "F3": 19, "F4": 8},
          "rl": {"F1": 19, "F2": 18, "F3": 19, "F4": 18},
          "D1": {"F1": 19, "F2": 16, "F3": 19, "F4": 16}}
    m = {a: _arm(root, a, kk) for a, kk in ks.items()}
    run(["qd", "--manifest", put(env, "m.json", m),
         "--out", str(env / "o.json")])
    o = json.load(open(env / "o.json"))
    assert o["f4"]["role"] == "retention"            # RL gain on F4
    assert o["required_families"] == ["F2", "F4"]
    assert o["arms"]["D1"]["retention"]["F4"]["ratio"] == 0.8
    assert o["verdicts"] == {"D1": "PASS"}
    # no RL gain on F4 -> only no-REGRESS vs base+; D1 drops F4 by 12/40
    ks2 = {"ref": {**ks["ref"], "F4": 18}, "rl": ks["rl"],
           "D1": {**ks["D1"], "F4": 12}}
    m2 = {a: _arm(root, a + "x", kk) for a, kk in ks2.items()}
    mp2 = put(env, "m2.json", m2)
    run(["qd", "--manifest", mp2, "--out", str(env / "o2.json")])
    o = json.load(open(env / "o2.json"))
    assert o["f4"]["role"] == "regress"
    assert o["regress_families"] == ["F1", "F3", "F4"]
    assert o["verdicts"] == {"D1": "FAIL"}                     # MIXED
    assert o["arms"]["D1"]["qd"]["regress"] == ["F4"]
    assert o["arms"]["D1"]["qd"]["failing_families"] == []
    with pytest.raises(ValueError, match="F4"):
        run(["qd", "--manifest", mp2, "--out", str(env / "o3.json"),
             "--required-families", "F2,F4"])


def test_cli_p1_bstar4(env):
    root = str(env)
    f13 = {"F1": 19, "F2": 14, "F3": 19}
    m = {"a0": _arm(root, "a0", {"F1": 19, "F2": 8, "F3": 19}),
         "bstar": _arm(root, "bs", f13),
         "bstar4": _arm(root, "b4", {**f13, "F4": 17}),
         "t3ref": _arm(root, "t3", {"F4": 18})}
    run(["p1", "--manifest", put(env, "m.json", m),
         "--out", str(env / "o.json")])
    o = json.load(open(env / "o.json"))
    assert o["bstar4"]["f4_vs_t3ref"]["delta"] == -2
    assert o["bstar4"]["f4_regress"] is False
    assert o["selection"]["base"] == "B*4"
    # MIXED: F1-F3 fine, F4 inferior to t3ref (-6/40) -> B*
    m["bstar4"] = _arm(root, "b4b", {**f13, "F4": 15})
    run(["p1", "--manifest", put(env, "m2.json", m),
         "--out", str(env / "o2.json")])
    o = json.load(open(env / "o2.json"))
    assert o["bstar4"]["f4_regress"] is True
    assert (o["selection"]["base"], o["selection"]["f4"]) == ("B*", "R8")
    m.pop("t3ref")
    with pytest.raises(ValueError, match="t3ref"):
        run(["p1", "--manifest", put(env, "m3.json", m),
             "--out", str(env / "o3.json")])
