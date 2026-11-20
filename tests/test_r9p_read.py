"""Pins the word logic, the choice between arms and the loud refusals of
research/artifacts/r9p_read.py (R9 #36), on small synthetic census directories."""
import importlib.util
import json
import os
import shutil

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "r9p_read", os.path.join(os.path.dirname(HERE), "research", "artifacts", "r9p_read.py"))
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
R = P.R

N = 40                                     # scenes per synthetic census


def mk(g, l, n):
    return {"n": n, "gained": g, "lost": l, "p": R.mcnemar_exact(g, l),
            "points": 100.0 * (g - l) / n}


def flat(n=1000):
    return mk(0, 0, n)


BIG = mk(200, 10, 1000)                    # +19 points, p tiny
HARM = mk(2, 20, 1000)                     # lower at p < 0.05


def s0(**kw):
    d = {c: flat() for c in P.CENSUSES}
    d.update(kw)
    return d


# ---------------------------------------------------------------- word branches
def test_adopt():
    w = P.arm_word(s0(arr_onped=BIG), [BIG, BIG, BIG])
    assert w["word"] == "ADOPT" and w["clauses"]["gain"] and w["clauses"]["noharm"]


def test_gain_boundary_15_points():
    assert P.gain_rule(mk(60, 0, 400))          # exactly +15.0 points, p tiny
    assert not P.gain_rule(mk(59, 0, 400))      # +14.75
    assert not P.gain_rule(mk(8, 2, 20))        # +30 points but p = 0.109


def test_adopt_needs_every_seed_higher():
    w = P.arm_word(s0(arr_onped=BIG), [BIG, BIG, mk(5, 5, 1000)])   # a tie is not higher
    assert w["word"] == "NOT ADOPTED" and "pooled clause" in w["why"]
    assert w["clauses"]["every_seed_onped_higher"] == [True, True, False]


def test_adopt_needs_pooled_significance():
    small = mk(7, 3, 1000)                 # barely higher on seeds 1 and 2 still counts as higher
    assert P.arm_word(s0(arr_onped=BIG), [BIG, small, small])["word"] == "ADOPT"
    w = P.arm_word(s0(arr_onped=mk(150, 0, 1000)), [mk(150, 0, 1000), mk(0, 140, 1000), mk(3, 2, 1000)])
    assert not w["clauses"]["pooled_onped_higher_p05"] and w["word"] == "NOT ADOPTED"


def test_noharm_covers_all_nine():
    for c in P.CENSUSES:
        if c == P.ONPED:
            continue
        w = P.arm_word(s0(arr_onped=BIG, **{c: HARM}), [BIG, BIG, BIG])
        assert w["clauses"]["harmed"] == [c]
        assert w["word"] == ("NOT ADOPTED" if c in P.BASIC else "PARTIAL"), c


def test_partial_and_not_partial():
    w = P.arm_word(s0(arr_onped=BIG, arr_top=HARM, arr_occupied=HARM), [BIG, BIG, BIG])
    assert w["word"] == "PARTIAL" and "arr_top" in w["why"] and "arr_occupied" in w["why"]
    # a basic census lower as well: NOT ADOPTED
    w = P.arm_word(s0(arr_onped=BIG, arr_top=HARM, disturbed=HARM), [BIG, BIG, BIG])
    assert w["word"] == "NOT ADOPTED" and "disturbed" in w["why"]
    # PARTIAL does not need the pooled clause
    w = P.arm_word(s0(arr_onped=BIG, arr_wall=HARM), [BIG, flat(), flat()])
    assert w["word"] == "PARTIAL"
    # lower but not significant is not harm
    w = P.arm_word(s0(arr_onped=BIG, arr_top=mk(3, 8, 1000)), [BIG, BIG, BIG])
    assert w["word"] == "ADOPT"


def test_not_adopted_without_gain():
    w = P.arm_word(s0(arr_onped=mk(100, 0, 1000)), [BIG, BIG, BIG])    # +10 points only
    assert w["word"] == "NOT ADOPTED" and "GAIN fails" in w["why"]
    w = P.arm_word(s0(arr_onped=mk(100, 0, 1000), arr_top=HARM), [BIG, BIG, BIG])
    assert w["word"] == "NOT ADOPTED"      # an arranged harm without GAIN is not PARTIAL


def test_choice():
    ad = {"word": "ADOPT"}
    na = {"word": "NOT ADOPTED"}
    pa = {"word": "PARTIAL"}
    assert P.choose({"ft_ped": ad, "ft_pt": ad}, mk(30, 5, 1000))["adopted"] == "FT-PT"
    assert P.choose({"ft_ped": ad, "ft_pt": ad}, mk(12, 5, 1000))["adopted"] == "FT-PED"   # p > 0.05
    assert P.choose({"ft_ped": ad, "ft_pt": ad}, mk(5, 30, 1000))["adopted"] == "FT-PED"   # lower
    assert P.choose({"ft_ped": na, "ft_pt": ad}, mk(0, 0, 1000))["adopted"] == "FT-PT"
    c = P.choose({"ft_ped": pa, "ft_pt": na}, mk(30, 5, 1000))
    assert c["adopted"] is None and "user decides" in c["why"]


# ---------------------------------------------------------------- synthetic directories
def write_census(d, n, succ, onped):
    os.makedirs(d)
    rows, eps = [], []
    for i in range(n):
        sid = f"scene_{i}"
        rows.append({"scene_id": sid, "scene_hash": "h" + sid, "success": bool(succ[i]),
                     "heldout": i % 4 == 0, "band": "b",
                     "termination": "success_hold" if succ[i] else "timeout"})
        eps.append({"episode_id": f"e{i:04d}", "scene_hash": "h" + sid, "success": bool(succ[i])})
        if onped:
            # instructed object slot 0 on the pedestal (x = 10, z = 20), tile at x = 40, the other
            # object at x = 30 (in the way) for even i; carried for successes, stays otherwise
            ps = np.zeros((5, 12), np.float32)
            ps[:, 2], ps[:, 3] = 10.0, 20.0
            ps[0, 7] = 30.0 if i % 2 == 0 else 50.0
            if succ[i]:
                ps[2:, 3] = 25.0
            meta = {"scene": {"obj_slot": 0, "goal_slot": "tile_a", "tile_xa": 40.0,
                              "tile_xb": 60.0, "ped_x": 10.0}, "success": bool(succ[i])}
            np.savez(os.path.join(d, f"e{i:04d}.npz"), priv_state=ps, meta=json.dumps(meta))
    with open(os.path.join(d, "index.json"), "w") as f:
        json.dump({"episodes": eps, "truth": {"rows": rows}}, f)


def build(root, succ_of):
    """succ_of(policy, census) -> list of N bools."""
    for pol in P.POLICIES:
        for c in P.CENSUSES:
            write_census(os.path.join(root, "census", pol, c), N, succ_of(pol, c), c == P.ONPED)
    return {c: N for c in P.CENSUSES}


def pattern(k_true):
    return [i < k_true for i in range(N)]


def succ_adopt_both(pol, c):
    if c == P.ONPED:
        return pattern(10 if pol.startswith("p4_take") else 30)    # +20 of 40 = +50 points
    if c == P.TOP:
        return pattern({"ft_pt_s0": 30}.get(pol, 10))              # FT-PT's top beats FT-PED's
    return pattern(20)


def test_read_end_to_end_adopt_and_tiebreak(tmp_path):
    exp = build(str(tmp_path), succ_adopt_both)
    res = P.read(str(tmp_path), exp)
    assert res["words"]["ft_ped"]["word"] == "ADOPT"
    assert res["words"]["ft_pt"]["word"] == "ADOPT"
    assert res["choice"]["adopted"] == "FT-PT"
    sp = res["onped_split"]["p4_take_s0"]
    assert sp["by_how"]["carried"] == [10, 10] and sp["by_how"]["stayed on pedestal"] == [30, 0]
    assert sp["by_inway"]["in the way"][0] == 20
    assert res["onped_split"]["ft_ped_pooled"]["by_how"]["carried"] == [90, 90]
    nd = res["never_demonstrated"]["ft_ped"]["per_seed"]["0"][P.ONPED]
    assert nd["n"] == 10                    # every fourth scene is a held-out pairing
    P.print_table(res)


def test_read_partial_and_not_adopted(tmp_path):
    def succ(pol, c):
        if c == P.ONPED:
            return pattern(10 if pol.startswith("p4_take") else 30)
        if c == "arr_occupied" and pol == "ft_ped_s0":
            return pattern(5)                                       # 20 lost: p < 0.05
        if c == "nearmiss" and pol == "ft_pt_s0":
            return pattern(5)
        return pattern(25)
    exp = build(str(tmp_path), succ)
    res = P.read(str(tmp_path), exp)
    assert res["words"]["ft_ped"]["word"] == "PARTIAL"
    assert res["words"]["ft_pt"]["word"] == "NOT ADOPTED"
    assert res["choice"]["adopted"] is None


def test_loud_failures(tmp_path):
    root = str(tmp_path)
    exp = build(root, succ_adopt_both)
    P.read(root, exp)
    # a census with the wrong scene count
    with pytest.raises(SystemExit, match="WRONG SCENE COUNT"):
        P.read(root, {**exp, "arr_wall": N + 1})
    # an arm covering other scenes than its control
    d = os.path.join(root, "census", "ft_pt_s1", "arr_parked")
    with open(os.path.join(d, "index.json")) as f:
        idx = json.load(f)
    idx["truth"]["rows"][3]["scene_id"] = "elsewhere"
    with open(os.path.join(d, "index.json"), "w") as f:
        json.dump(idx, f)
    with pytest.raises(SystemExit, match="SCENE LIST MISMATCH on arr_parked"):
        P.read(root, exp)
    shutil.rmtree(d)
    # a missing census
    with pytest.raises(SystemExit, match="MISSING census ft_pt_s1/arr_parked"):
        P.read(root, exp)
    write_census(d, N, pattern(20), False)
    P.read(root, exp)
    # a missing onped episode file
    os.remove(os.path.join(root, "census", "ft_ped_s2", P.ONPED, "e0003.npz"))
    with pytest.raises(SystemExit, match="MISSING onped episode file"):
        P.read(root, exp)


def test_expect_file(tmp_path):
    assert P.load_expected("registered")["arr_onped"] == 720
    p = tmp_path / "e.json"
    p.write_text(json.dumps({c: 8 for c in P.CENSUSES}))
    assert P.load_expected(str(p)) == {c: 8 for c in P.CENSUSES}
    p.write_text(json.dumps({"heldout": 8}))
    with pytest.raises(SystemExit, match="not the ten censuses"):
        P.load_expected(str(p))
