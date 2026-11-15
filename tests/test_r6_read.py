"""r6_read: pure-verdict fixture matrices (B10, incl. MIXED) + an
end-to-end run of every subcommand on tiny fake eval dirs. No runs/."""
import importlib.util
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

_p = Path(__file__).resolve().parent.parent / "scripts" / "r6_read.py"
_spec = importlib.util.spec_from_file_location("r6_read", _p)
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)


def C(n, s_arm, s_ref, b, c, p):
    return {"n": n, "s_arm": s_arm, "s_ref": s_ref, "arm_only": b,
            "ref_only": c, "p": p, "delta": s_arm - s_ref}


GOOD_PS = {0: (25, 20), 1: (26, 20), 2: (24, 20)}   # N=108, A0=60 total


# ------------------------------------------------------------- stats
def test_compare_basic_and_mismatch():
    arm = {"a": True, "b": True, "c": False, "d": False}
    ref = {"a": True, "b": False, "c": True, "d": False}
    c = rr.compare(arm, ref)
    assert (c["arm_only"], c["ref_only"], c["delta"], c["n"]) == (1, 1, 0, 4)
    assert c["p"] == 1.0
    with pytest.raises(ValueError):
        rr.compare({"a": True}, {"b": True})
    with pytest.raises(ValueError):
        rr.compare({}, {})


def test_closure_exact():
    assert rr.closure(84, 60, 108) == Fraction(1, 2)
    assert rr.closure(60, 60, 60) is None


# ----------------------------------------------------------- G-DDIM
def gd(**kw):
    return rr.gddim_verdict(kw)["verdict"]


def test_gddim_all_pass():
    ok = C(108, 100, 100, 5, 5, 1.0)
    assert gd(F1=ok, F2=ok, F3=ok) == "ADOPT_DDIM"


def test_gddim_each_single_failure():
    ok = C(108, 100, 100, 5, 5, 1.0)
    unf = C(108, 95, 100, 2, 7, 0.18)            # delta ok, p ok
    sig = C(108, 99, 100, 1, 11, 0.006)          # unfavourable sig
    big = C(108, 90, 100, 5, 15, 0.06)           # delta -10 < -5.4
    for bad in (sig, big):
        assert gd(F1=ok, F2=bad, F3=ok) == "KEEP_DDPM"
        assert gd(F1=bad, F2=ok, F3=ok) == "KEEP_DDPM"
    assert gd(F1=unf, F2=ok) == "ADOPT_DDIM"


def test_gddim_boundaries():
    ok = C(108, 100, 100, 5, 5, 1.0)
    d5 = C(108, 95, 100, 2, 7, 0.20)             # -5 >= -5.4 pass
    d6 = C(108, 94, 100, 2, 8, 0.20)             # -6 fail
    assert gd(F1=ok, F2=d5) == "ADOPT_DDIM"
    assert gd(F1=ok, F2=d6) == "KEEP_DDPM"
    p05 = C(108, 100, 100, 3, 12, 0.05)          # p exactly 0.05 passes
    p049 = C(108, 100, 100, 3, 12, 0.0499)
    assert gd(F1=ok, F2=p05) == "ADOPT_DDIM"
    assert gd(F1=ok, F2=p049) == "KEEP_DDPM"
    # delta exactly -5% of N (N=100)
    e = C(100, 95, 100, 1, 6, 0.13)
    assert gd(F1=e) == "ADOPT_DDIM"
    e = C(100, 94, 100, 1, 7, 0.13)
    assert gd(F1=e) == "KEEP_DDPM"


def test_gddim_mixed_favourable_sig_still_adopt():
    fav = C(108, 110, 100, 12, 2, 0.01)
    ok = C(108, 100, 100, 5, 5, 1.0)
    assert gd(F1=fav, F2=ok) == "ADOPT_DDIM"
    with pytest.raises(ValueError):
        rr.gddim_verdict({})


# ------------------------------------------------------------- Q-a
def qa(cmp, ps=GOOD_PS):
    return rr.qa_target_verdict(cmp, ps)


CLOSE = C(108, 84, 60, 26, 2, 0.0001)


def test_qa_all_pass_close():
    assert qa(CLOSE) == "CLOSE"


def test_qa_single_failures():
    assert qa(C(108, 84, 60, 6, 6, 0.05 + 0.5)) == "NULL"       # p>=.05
    assert qa(C(108, 64, 60, 12, 8, 0.5)) == "NULL"
    assert qa(C(108, 80, 60, 20, 0, 1e-5)) == "PARTIAL"         # closure<.5
    assert qa(CLOSE, {0: (30, 20), 1: (30, 20), 2: (20, 21)}) == "PARTIAL"
    assert qa(C(108, 40, 60, 1, 21, 1e-4)) == "HARM"


def test_qa_boundaries():
    # closure exactly 0.5 passes; one below fails
    assert qa(C(108, 84, 60, 26, 2, 0.001)) == "CLOSE"
    assert qa(C(108, 83, 60, 26, 3, 0.001)) == "PARTIAL"
    # p exactly 0.05: NULL (strict <); just under: CLOSE
    assert qa(C(108, 84, 60, 26, 2, 0.05)) == "NULL"
    assert qa(C(108, 84, 60, 26, 2, 0.0499)) == "CLOSE"
    # seed exactly equal to A0 dominates
    assert qa(CLOSE, {0: (20, 20), 1: (30, 20), 2: (34, 20)}) == "CLOSE"
    # p<.05 but arm_only==ref_only cannot be favourable or harmful
    assert qa(C(108, 60, 60, 5, 5, 0.01)) == "NULL"
    # A0 at ceiling -> closure undefined -> cannot be CLOSE
    assert qa(C(108, 108, 108, 0, 0, 1.0), GOOD_PS) == "NULL"


def test_qa_per_seed_required():
    with pytest.raises(ValueError):
        qa(CLOSE, {})


OK = C(108, 100, 100, 5, 5, 1.0)


def test_regress_flag_matrix():
    assert not rr.regress_flag(OK)
    assert rr.regress_flag(C(108, 99, 100, 1, 11, 0.006))        # sig unfav
    assert not rr.regress_flag(C(108, 95, 100, 2, 7, 0.2))       # -5 ok
    assert rr.regress_flag(C(108, 94, 100, 2, 8, 0.2))           # -6 < -5.4
    assert not rr.regress_flag(C(100, 95, 100, 1, 6, 0.13))      # exactly -5%
    assert rr.regress_flag(C(100, 94, 100, 1, 7, 0.13))
    assert not rr.regress_flag(C(108, 100, 100, 3, 12, 0.05))    # p==.05


def arm_v(cmp, others, ps=GOOD_PS):
    return rr.qa_arm_verdict(cmp, ps, others)


def test_qa_arm_mixed():
    v = arm_v(CLOSE, {"F1": OK, "F3": OK})
    assert v["label"] == "CLOSE" and v["adoptable"]
    bad3 = C(108, 90, 100, 1, 11, 0.006)
    v = arm_v(CLOSE, {"F1": OK, "F3": bad3})                      # MIXED
    assert v["base"] == "CLOSE" and v["regress"] == ["F3"]
    assert v["label"] == "CLOSE+REGRESS(F3)" and not v["adoptable"]
    v = arm_v(CLOSE, {"F1": bad3, "F3": bad3})
    assert v["label"] == "CLOSE+REGRESS(F1,F3)"
    v = arm_v(C(108, 84, 60, 26, 2, 0.2), {"F1": OK, "F3": bad3})
    assert v["label"] == "NULL+REGRESS(F3)"
    # significant but one seed below A0 -> PARTIAL
    v = arm_v(CLOSE, {"F1": OK, "F3": OK},
              {0: (30, 20), 1: (30, 20), 2: (24, 25)})
    assert v["label"] == "PARTIAL" and not v["adoptable"]


def test_exploit_heavy_raw_close_excl_partial():
    # 108 scenes, A0 solves 60; arm raw 90 of which 12 are exploits
    arm_raw = {i: i < 90 for i in range(108)}
    ref = {i: i < 60 for i in range(108)}
    arm_excl = {i: (i < 78) for i in range(108)}      # 90-12 exploit -> 78
    cr = rr.compare(arm_raw, ref)
    ce = rr.compare(arm_excl, ref)
    ps = {0: (30, 20), 1: (30, 20), 2: (30, 20)}
    assert rr.qa_target_verdict(cr, ps) == "CLOSE"     # closure 30/48=.625
    assert rr.qa_target_verdict(ce, ps) == "PARTIAL"   # 18/48=.375
    assert rr.k4_flag(90, 12) is False
    assert rr.k4_flag(20, 10) is False                 # exactly 50%
    assert rr.k4_flag(20, 11) is True
    assert rr.k4_flag(0, 0) is False


def test_k2():
    assert rr.k2_flag({"A1": "NULL", "A2": "HARM", "A3": "NULL"})
    assert not rr.k2_flag({"A1": "NULL", "A2": "PARTIAL", "A3": "NULL"})
    assert not rr.k2_flag({"A1": "CLOSE", "A2": "HARM", "A3": "NULL"})
    with pytest.raises(ValueError):
        rr.k2_flag({"A1": "NULL", "A2": "NULL"})


# ------------------------------------------------------------- Q-b
PS_B = {0: (20, 2), 1: (20, 0), 2: (18, 1)}
ACQ = C(108, 58, 3, 55, 0, 1e-10)


def test_qb_matrix():
    assert rr.qb_verdict(ACQ, PS_B) == "ACQUIRED"
    assert rr.qb_verdict(C(108, 58, 3, 55, 0, 0.05), PS_B) == "NOT_ACQUIRED"
    assert rr.qb_verdict(C(108, 53, 3, 50, 0, 1e-9), PS_B) == "PARTIAL"
    assert rr.qb_verdict(C(108, 54, 3, 51, 0, 1e-9), PS_B) == "ACQUIRED"
    # a seed equal to its A0 (not strictly greater) -> PARTIAL (MIXED)
    assert rr.qb_verdict(ACQ, {0: (20, 2), 1: (20, 0), 2: (18, 18)}) \
        == "PARTIAL"
    assert rr.qb_verdict(C(108, 2, 20, 0, 18, 1e-4), PS_B) == "NOT_ACQUIRED"
    with pytest.raises(ValueError):
        rr.qb_verdict(ACQ, {})


def test_forget_and_label():
    bad = C(108, 90, 100, 1, 11, 0.006)
    assert rr.forget_flags({"F1": OK, "F2": bad, "F3": OK}) == ["F2"]
    assert rr.forget_flags({"F1": OK}) == []
    assert rr.qb_label("ACQUIRED", ["F2"]) == "ACQUIRED+FORGET(F2)"
    assert rr.qb_label("PARTIAL", []) == "PARTIAL"
    assert rr.qb_label("NOT_ACQUIRED", ["F1", "F3"]) == \
        "NOT_ACQUIRED+FORGET(F1,F3)"


# ------------------------------------------------------------ curve
def test_curve_collapse_boundary():
    # peak 20/40=.5 final 16/40=.4 -> exactly 10 points -> COLLAPSE
    r = rr.curve_summary([(100, 20, 40), (200, 16, 40)])
    assert r["collapse"] and r["peak"] == 0.5 and r["final"] == 0.4
    r = rr.curve_summary([(100, 20, 40), (200, 17, 40)])
    assert not r["collapse"]
    r = rr.curve_summary([(200, 10, 40), (100, 5, 40)])   # unsorted input
    assert not r["collapse"] and r["points"][0]["env_step"] == 100
    assert r["peak_step"] == 200
    with pytest.raises(ValueError):
        rr.curve_summary([])


# ------------------------------------------------- taxonomy / census
def row(success, t1, fd, sid="s"):
    return {"scene_id": sid, "success": success, "t_stage1": t1,
            "final_dist": fd}


def test_classify_boundaries():
    tol = 3.0
    assert rr.classify_failure(row(True, 5, 0.0), tol) is None
    assert rr.classify_failure(row(False, -1, 100.0), tol) == "C1"
    assert rr.classify_failure(row(False, 10, 6.0), tol) == "C3"   # == 2 tol
    assert rr.classify_failure(row(False, 10, 6.01), tol) == "C2"
    t = rr.taxonomy([(row(False, -1, 9), False), (row(True, 3, 0), True),
                     (row(True, 3, 0), False), (row(False, 4, 1), False)],
                    tol)
    assert t == {"C1": 1, "C2": 0, "C3": 1, "EXPLOIT": 1}


def test_census_summary():
    sc = {"a": (0, 4), "b": (2, 4), "c": (4, 4), "d": (0, 4)}
    a0 = {"a": False, "b": False, "c": True, "d": False}
    r = rr.census_summary(sc, a0)
    assert r["a0_failed"] == 3 and r["a0_failed_in_support"] == 1
    assert r["residual"] == pytest.approx(1 / 3)
    assert r["pass_at_k_pos"] == 2 and r["p0"] == 6 / 16 and r["any_success"]
    assert rr.census_summary(sc, None)["residual"] is None
    z = rr.census_summary({"a": (0, 4)}, None)
    assert not z["any_success"] and z["p0"] == 0
    allp = rr.census_summary(sc, {k: True for k in sc})
    assert allp["residual"] is None
    with pytest.raises(ValueError):
        rr.census_summary(sc, {"a": True})
    with pytest.raises(ValueError):
        rr.census_summary({}, None)


# --------------------------------------------------------- end-to-end
def mk_dir(root, name, succ, t1=None, fd=None):
    """succ: list of bool per scene (scene ids sc0..)."""
    d = os.path.join(root, name)
    os.makedirs(d)
    rows, eps = [], []
    for i, s in enumerate(succ):
        sid = f"sc{i}"
        rows.append({"scene_id": sid, "success": bool(s),
                     "t_success": 5 if s else -1,
                     "final_dist": 0.5 if s else (fd[i] if fd else 20.0),
                     "progress": 0.0,
                     "t_stage1": 3 if (s or (t1 and t1[i] != -1)) else -1,
                     "termination": "x"})
        eps.append({"episode_id": f"ep{i}", "success": bool(s)})
        np.savez(os.path.join(d, f"ep{i}.npz"), meta=np.array("{}"))
    with open(os.path.join(d, "index.json"), "w") as f:
        json.dump({"truth": {"rows": rows}, "episodes": eps,
                   "argv": [], "sampler": "ddim", "noise_salt": ""}, f)
    return d


def test_end_to_end(tmp_path, monkeypatch):
    root = str(tmp_path)
    n = 20
    exploit_by_dir = {}

    def fake_audit(d):
        return {"exploit_ids": [{"scene_id": s}
                                for s in exploit_by_dir.get(d, [])]}
    monkeypatch.setitem(rr._AUDIT, "fn", fake_audit)

    def bits(k):
        return [i < k for i in range(n)]

    # ---- gddim
    man = {}
    for s in (0, 1):
        man[str(s)] = {f: {"ddpm": mk_dir(root, f"g{s}{f}p", bits(15)),
                           "ddim": mk_dir(root, f"g{s}{f}d", bits(15))}
                       for f in ("F1", "F2", "F3")}
    (tmp_path / "gm.json").write_text(json.dumps(man))
    run(["gddim", "--manifest", str(tmp_path / "gm.json"),
         "--out", str(tmp_path / "g.json")])
    g = json.load(open(tmp_path / "g.json"))
    assert g["verdict"] == "ADOPT_DDIM"
    assert g["pooled"]["F2"]["agree_frac"] == 1.0
    assert g["per_seed"]["F1"]["0"]["n"] == n

    # ---- census
    cm = {}
    for s in (0, 1):
        cm[str(s)] = {"a": mk_dir(root, f"c{s}a", bits(2)),
                      "b": mk_dir(root, f"c{s}b", bits(6)),
                      "a0": mk_dir(root, f"c{s}z", bits(2))}
    (tmp_path / "cm.json").write_text(json.dumps(cm))
    run(["census", "--manifest", str(tmp_path / "cm.json"),
         "--out", str(tmp_path / "c.json")])
    c = json.load(open(tmp_path / "c.json"))
    assert c["pooled"]["a0_failed"] == 2 * 18
    assert c["pooled"]["a0_failed_in_support"] == 2 * 4
    assert c["pooled"]["residual"] == pytest.approx(8 / 36)
    assert c["per_seed"]["0"]["K"] == 2

    # ---- qa
    qm = {}
    for arm, k in (("A0", 8), ("A1", 8), ("A2", 18), ("A3", 7)):
        qm[arm] = {}
        for s in (0, 1, 2):
            qm[arm][str(s)] = {
                f: mk_dir(root, f"q{arm}{s}{f}",
                          bits(k if f == "F2" else 19))
                for f in ("F1", "F2", "F3")}
    # A2 has 3 exploits on F2 seed 0 (successes sc0..sc2)
    exploit_by_dir[qm["A2"]["0"]["F2"]] = ["sc0", "sc1", "sc2"]
    (tmp_path / "qm.json").write_text(json.dumps(qm))
    run(["qa", "--manifest", str(tmp_path / "qm.json"),
         "--out", str(tmp_path / "q.json")])
    q = json.load(open(tmp_path / "q.json"))
    a2 = q["arms"]["A2"]
    assert a2["raw"]["target"]["delta"] == 30
    assert a2["excl"]["target"]["delta"] == 27
    assert a2["raw"]["verdict"]["base"] == "CLOSE"
    assert a2["excl"]["target"]["n"] == 60        # N = scenes x seeds
    assert a2["exploit"]["F2"]["exploit"] == 3
    assert a2["taxonomy"]["EXPLOIT"] == 3
    assert q["arms"]["A1"]["excl"]["verdict"]["base"] == "NULL"
    assert q["arms"]["A3"]["excl"]["verdict"]["base"] == "NULL"
    assert "A2vsA1" in q["mechanism_contrasts"]
    assert q["K2"] is False
    assert q["taxonomy_tol"] == 5.0               # world v5 tol_success

    # ---- qb
    bm = {"families": {"TF1": {
              "arm": {str(s): mk_dir(root, f"b{s}", bits(14))
                      for s in (0, 1)},
              "a0": {str(s): mk_dir(root, f"z{s}", bits(0))
                     for s in (0, 1)}}},
          "forget": {"F1": {"carry": {"0": mk_dir(root, "f1c", bits(19))},
                            "ref": {"0": mk_dir(root, "f1r", bits(19))}},
                     "F2": {"carry": {"0": mk_dir(root, "f2c", bits(2))},
                            "ref": {"0": mk_dir(root, "f2r", bits(18))}}}}
    (tmp_path / "bm.json").write_text(json.dumps(bm))
    run(["qb", "--manifest", str(tmp_path / "bm.json"),
         "--out", str(tmp_path / "b.json")])
    b = json.load(open(tmp_path / "b.json"))
    assert b["verdicts"]["TF1"] == "ACQUIRED+FORGET(F2)"
    assert b["forget_families"] == ["F2"]

    # ---- curve
    vm = {"runA": [[0, mk_dir(root, "v0", bits(10))],
                   [50000, mk_dir(root, "v1", bits(16))],
                   [100000, mk_dir(root, "v2", bits(12))]],
          "runB": [[0, mk_dir(root, "w0", bits(5))],
                   [50000, mk_dir(root, "w1", bits(6))]]}
    (tmp_path / "vm.json").write_text(json.dumps(vm))
    run(["curve", "--manifest", str(tmp_path / "vm.json"),
         "--out", str(tmp_path / "v.json"), "--exclude-exploit"])
    v = json.load(open(tmp_path / "v.json"))["runs"]
    assert v["runA"]["collapse"] and v["runA"]["peak"] == 0.8
    assert not v["runB"]["collapse"]


def run(argv):
    import sys
    old = sys.argv
    sys.argv = ["r6_read.py"] + argv
    try:
        rr.main()
    finally:
        sys.argv = old
