"""Pins the bars, the adoption line and the loud refusals of research/artifacts/r9t_read.py
(R9 #44), on small synthetic census directories."""
import importlib.util
import json
import os
import shutil

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "r9t_read", os.path.join(os.path.dirname(HERE), "research", "artifacts", "r9t_read.py"))
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)
R = T.R

N = 40                                     # scenes per synthetic census (every 4th held out)
HASH = "c" * 64


def mk(g, l, n):
    return {"n": n, "gained": g, "lost": l, "p": R.mcnemar_exact(g, l),
            "points": 100.0 * (g - l) / n}


# ---------------------------------------------------------------- rules
def test_stack_bar_boundary():
    assert T.stack_ok(540, 600) and not T.stack_ok(539, 600)


def test_noreg_rule():
    flat = mk(0, 0, 1000)
    assert T.noreg_ok([flat] * 3, R.pool([flat] * 3), 0.05)["ok"]
    # pooled exactly -1.0 point passes; one more lost scene fails
    per = [mk(0, 5, 500)] * 3                           # each seed p = 0.0625; pooled -1.0
    x = T.noreg_ok(per, R.pool(per), 0.05)
    assert x["within_1_point"] and not x["seeds_lower"]
    assert x["pooled_lower_p05"] and not x["ok"]        # 15 lost, none gained: p < 0.05
    per = [mk(67, 77, 1000)] * 3                        # -1.0 pooled, p = 0.17 pooled
    x = T.noreg_ok(per, R.pool(per), 0.05)
    assert x["within_1_point"] and not x["pooled_lower_p05"] and x["ok"]
    per = [mk(67, 77, 1000), mk(67, 77, 1000), mk(67, 78, 1000)]
    assert not T.noreg_ok(per, R.pool(per), 0.05)["within_1_point"]
    # one seed significantly lower fails even when the pooled difference is small
    per = [mk(0, 12, 1000), mk(12, 0, 1000), mk(0, 0, 1000)]
    x = T.noreg_ok(per, R.pool(per), 0.05)
    assert x["within_1_point"] and x["seeds_lower"] == [0] and not x["ok"]
    # a significant GAIN is not against the arm
    per = [mk(30, 0, 1000)] * 3
    assert T.noreg_ok(per, R.pool(per), 0.05)["ok"]


def test_adoption_line():
    yes, no = {"meets_both": True}, {"meets_both": False}
    assert T.adoption({"stk40": yes, "stk100": no})["adopted"] == "stk40"
    assert T.adoption({"stk40": yes})["adopted"] == "stk40"           # final without stk100
    assert T.adoption({"stk40": yes})["final"]
    assert T.adoption({"stk40": no, "stk100": yes})["adopted"] == "stk100"
    assert T.adoption({"stk40": no, "stk100": no})["adopted"] == "neither"
    a = T.adoption({"stk40": no})
    assert a["adopted"] is None and not a["final"]
    a = T.adoption({"stk100": yes})
    assert a["adopted"] is None and not a["final"]


# ---------------------------------------------------------------- synthetic directories
def write_census(d, c, succ, n=N, chash=HASH):
    os.makedirs(d)
    rows, eps = [], []
    for i in range(n):
        sid = f"{T.SUITE_OF[c]}_{i}"
        rows.append({"scene_id": sid, "scene_hash": "h" + sid, "success": bool(succ[i]),
                     "heldout": i % 4 == 0, "band": "b",
                     "termination": "success_hold" if succ[i] else "timeout"})
        eps.append({"episode_id": f"e{i:04d}", "scene_hash": "h" + sid, "success": bool(succ[i])})
        if c == T.ONPED:
            ps = np.zeros((5, 12), np.float32)
            ps[:, 2], ps[:, 3] = 10.0, 20.0
            ps[0, 7] = 30.0 if i % 2 == 0 else 50.0
            if succ[i]:
                ps[2:, 3] = 25.0
            meta = {"scene": {"obj_slot": 0, "goal_slot": "tile_a", "tile_xa": 40.0,
                              "tile_xb": 60.0, "ped_x": 10.0}, "success": bool(succ[i])}
            np.savez(os.path.join(d, f"e{i:04d}.npz"), priv_state=ps, meta=json.dumps(meta))
    argv = ["collect.py", "--suite", f"suites/{T.SUITE_OF[c]}.json"]
    if c in T.DISTURBED:
        argv += ["--shake-count", "3"]
    idx = {"argv": argv, "suite": f"suites/{T.SUITE_OF[c]}.json", "constants_hash": chash,
           "episodes": eps, "truth": {"rows": rows}}
    if c in T.ARRANGE_OF:
        idx["arrange"] = {"kind": T.ARRANGE_OF[c]}
    with open(os.path.join(d, "index.json"), "w") as f:
        json.dump(idx, f)


def pattern(k):
    return [i < k for i in range(N)]


def build(root, succ_of, arms=T.ARMS):
    ctl = os.path.join(root, "census_ctl")
    for k in T.SEEDS:
        for c in T.EXISTING:
            write_census(os.path.join(ctl, f"ft_ped_s{k}", c), c, succ_of(f"ft_ped_s{k}", c))
        for arm in arms:
            for c in T.CENSUSES:
                write_census(os.path.join(root, "census", f"{arm}_s{k}", c), c,
                             succ_of(f"{arm}_s{k}", c))
    return ctl, {c: N for c in T.CENSUSES}


def succ_basic(stack40, stack100, nm40=36):
    def f(pol, c):
        if c in T.STACK:
            return pattern(stack40 if pol.startswith("stk40") else stack100)
        if c == "nearmiss" and pol.startswith("stk40"):
            return pattern(nm40)
        return pattern(36)
    return f


def test_end_to_end_stk40_adopted(tmp_path):
    root = str(tmp_path)
    ctl, exp = build(root, succ_basic(36, 40))
    res = T.read(root, ctl, T.ARMS, exp, "44")
    assert res["bars"]["stk40"]["stacking"]["ok"]                    # 36/40 = 90%
    assert res["bars"]["stk40"]["meets_both"] and res["adoption"]["adopted"] == "stk40"
    nr = res["bars"]["stk40"]["no_regression_44"]
    assert nr["trained rows"]["pooled"]["n"] == 3 * 30 and nr["never-demonstrated rows"]["pooled"]["n"] == 30
    assert nr["near-miss starts"]["pooled"]["n"] == 3 * N
    sp = res["onped_split"]["ft_ped_s0"]
    assert sp["by_how"]["carried"] == [36, 36]
    assert res["onped_split"]["stk40_pooled"]["by_how"]["carried"] == [108, 108]
    T.print_table(res)


def test_end_to_end_fallbacks(tmp_path):
    root = str(tmp_path)
    # stk40 stacks 35/40 (87.5%): fails; stk100 meets both
    ctl, exp = build(root, succ_basic(35, 38))
    res = T.read(root, ctl, T.ARMS, exp, "44")
    assert not res["bars"]["stk40"]["stacking"]["ok"] and res["adoption"]["adopted"] == "stk100"
    res = T.read(root, ctl, ("stk40",), exp, "44")
    assert res["adoption"]["adopted"] is None and not res["adoption"]["final"]


def test_end_to_end_regression(tmp_path):
    root = str(tmp_path)
    # stk40 loses 12 near-miss scenes per seed (36 lost pooled of 120, every seed p < 0.05)
    ctl, exp = build(root, succ_basic(40, 30, nm40=24))
    res = T.read(root, ctl, T.ARMS, exp, "44")
    nm = res["bars"]["stk40"]["no_regression_44"]["near-miss starts"]
    assert not nm["ok"] and nm["seeds_lower"] == [0, 1, 2]
    assert res["bars"]["stk40"]["stacking"]["ok"] and not res["bars"]["stk40"]["meets_both"]
    assert res["adoption"]["adopted"] == "neither"                    # stk100 stacks 75%


def test_one_arm_read_and_refusals(tmp_path):
    root = str(tmp_path)
    ctl, exp = build(root, succ_basic(40, 40), arms=("stk40",))
    T.read(root, ctl, ("stk40",), exp, "44")                                 # stk100 absent: fine
    with pytest.raises(SystemExit, match="MISSING census stk100_s0/"):
        T.read(root, ctl, T.ARMS, exp, "44")
    with pytest.raises(SystemExit, match="WRONG SCENE COUNT"):
        T.read(root, ctl, ("stk40",), {**exp, "stack": N + 1}, "44")
    # an arm on other scenes than its control
    d = os.path.join(root, "census", "stk40_s1", "arr_parked")
    p = os.path.join(d, "index.json")
    with open(p) as f:
        idx = json.load(f)
    idx["truth"]["rows"][3]["scene_id"] = "elsewhere"
    with open(p, "w") as f:
        json.dump(idx, f)
    with pytest.raises(SystemExit, match="SCENE LIST MISMATCH on arr_parked"):
        T.read(root, ctl, ("stk40",), exp, "44")
    shutil.rmtree(d)
    write_census(d, "arr_parked", pattern(36))
    T.read(root, ctl, ("stk40",), exp, "44")
    # a control from another world
    d = os.path.join(ctl, "ft_ped_s2", "heldout")
    shutil.rmtree(d)
    write_census(d, "heldout", pattern(36), chash="5" * 64)
    with pytest.raises(SystemExit, match="CENSUSES OF DIFFERENT WORLDS"):
        T.read(root, ctl, ("stk40",), exp, "44")
    shutil.rmtree(d)
    write_census(d, "heldout", pattern(36))
    # a census whose recorded arrangement is not its name's
    d = os.path.join(root, "census", "stk40_s0", "stack_arr_wall")
    p = os.path.join(d, "index.json")
    with open(p) as f:
        idx = json.load(f)
    idx["arrange"] = {"kind": "parked"}
    with open(p, "w") as f:
        json.dump(idx, f)
    with pytest.raises(SystemExit, match="WRONG ARRANGEMENT"):
        T.read(root, ctl, ("stk40",), exp, "44")
    shutil.rmtree(d)
    write_census(d, "stack_arr_wall", pattern(36))
    # the disturbed census without its disturbance
    d = os.path.join(root, "census", "stk40_s0", "stack_dist")
    p = os.path.join(d, "index.json")
    with open(p) as f:
        idx = json.load(f)
    idx["argv"] = idx["argv"][:3]
    with open(p, "w") as f:
        json.dump(idx, f)
    with pytest.raises(SystemExit, match="WRONG DISTURBANCE"):
        T.read(root, ctl, ("stk40",), exp, "44")


def test_expect_and_arms():
    p = T.load_expected
    assert set(T.CENSUSES) == set(T.REGISTERED_SCENES)
    assert p("registered")["stack"] == 600 and p("registered")["arr_onped"] == 720
    assert T.parse_arms("stk100,stk40") == ("stk40", "stk100")
    with pytest.raises(SystemExit):
        T.parse_arms("stk40,stk40")
    with pytest.raises(SystemExit):
        T.parse_arms("ft_ped")
    assert callable(p)


# ---------------------------------------------------------------- #48
def test_noreg_48_per_seed_level():
    per = [mk(0, 12, 1000), mk(12, 0, 1000), mk(0, 0, 1000)]       # seed 0: p = 0.00049
    assert not T.noreg_ok(per, R.pool(per), 0.05)["ok"]
    assert not T.noreg_ok(per, R.pool(per), 0.05 / 12)["ok"]      # 0.00049 < 0.0042: still lower
    per = [mk(0, 8, 1000), mk(8, 0, 1000), mk(0, 0, 1000)]         # p = 0.0078: lower only at 0.05
    assert not T.noreg_ok(per, R.pool(per), 0.05)["ok"]
    assert T.noreg_ok(per, R.pool(per), 0.05 / 12)["ok"]


def test_unstack_rule():
    per = [mk(0, 20, 1000)] * 3                                    # -2.0 each: pooled -2.0 passes
    assert T.unstack_ok(per, R.pool(per))["ok"]
    per = [mk(0, 21, 1000)] * 3
    assert not T.unstack_ok(per, R.pool(per))["pooled_within_2"]
    per = [mk(0, 51, 1000), mk(40, 0, 1000), mk(0, 0, 1000)]       # one seed -5.1, pooled +0.4
    x = T.unstack_ok(per, R.pool(per))
    assert x["pooled_within_2"] and x["seeds_lower_than_5"] == [0] and not x["ok"]
    per = [mk(0, 50, 1000), mk(40, 0, 1000), mk(0, 0, 1000)]       # exactly -5.0 passes
    assert T.unstack_ok(per, R.pool(per))["ok"]


def test_shipped_seed():
    assert T.shipped_seed({0: 846, 1: 849, 2: 840})["seed"] == 0
    assert T.shipped_seed({0: 846, 1: 849, 2: 849})["seed"] == 1   # median 849 held by 1 and 2
    assert T.shipped_seed({0: 850, 1: 850, 2: 850})["seed"] == 0
    assert T.shipped_seed({0: 840, 1: 845, 2: 848})["seed"] == 1


def test_end_to_end_48(tmp_path):
    root = str(tmp_path)

    def succ(pol, c):
        if c in T.STACK:
            return pattern(40)
        if c == T.TOP and pol == "stk40_s1":
            return pattern(30)                         # -6 of 40 = -15 points on one seed
        return pattern(36)
    ctl, exp = build(root, succ)
    res = T.read(root, ctl, ("stk40",), exp, "48")
    b = res["bars"]["stk40"]
    assert b["stacking"]["ok"] and b["no_regression_48_ok"] and b["no_regression_44_ok"]
    assert b["unstacking"]["seeds_lower_than_5"] == [1] and not b["meets_all"]
    assert b["shipped_seed"]["seed"] == 0 and res["adoption"]["adopted"] is None
    T.print_table(res)
