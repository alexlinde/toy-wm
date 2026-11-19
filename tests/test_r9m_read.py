"""Pins the word logic and the scene-list refusal of research/artifacts/r9m_read.py (#28)."""
import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "r9m_read", os.path.join(os.path.dirname(HERE), "research", "artifacts", "r9m_read.py"))
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


def mk(g, l, n):
    return {"n": n, "gained": g, "lost": l, "p": R.mcnemar_exact(g, l),
            "points": 100.0 * (g - l) / n}


def flat(n=1000):
    return mk(0, 0, n)


def s0(**kw):
    d = {c: flat() for c in R.CENSUSES}
    d.update(kw)
    return d


def pooled_of(**kw):
    d = {c: R.pool([flat()]) for c in R.CENSUSES}
    d.update({k: R.pool([v]) for k, v in kw.items()})
    return d


BIG = mk(80, 10, 1000)        # +7 points, p tiny


def test_mcnemar_known():
    assert R.mcnemar_exact(0, 0) == 1.0
    assert R.mcnemar_exact(5, 5) == 1.0
    assert abs(R.mcnemar_exact(0, 10) - 2 / 1024) < 1e-12
    assert abs(R.mcnemar_exact(8, 2) - 0.109375) < 1e-12


def test_adopt():
    s = s0(arr_top=BIG, arr_under=BIG)
    p = pooled_of(arr_top=BIG, arr_under=BIG)
    w = R.policy_words(s, p, 3)
    assert w["word"] == "ADOPT" and w["gain"] and w["noharm"]


def test_adopt_needs_pooled_direction():
    s = s0(arr_top=BIG, arr_under=BIG)
    p = pooled_of(arr_top=BIG, arr_under=mk(10, 12, 1000))        # pooled under lower
    w = R.policy_words(s, p, 3)
    assert w["word"] == "NOT ADOPTED" and "pooled" in w["why"]


def test_pooled_tie_is_not_agreement():
    s = s0(arr_top=BIG, arr_under=BIG)
    p = pooled_of(arr_top=BIG, arr_under=mk(5, 5, 1000))
    assert R.policy_words(s, p, 3)["word"] == "NOT ADOPTED"


def test_partial_one_stack():
    s = s0(arr_top=BIG)
    w = R.policy_words(s, pooled_of(arr_top=BIG), 3)
    assert w["word"] == "PARTIAL"
    s = s0(arr_under=BIG)
    assert R.policy_words(s, pooled_of(arr_under=BIG), 3)["word"] == "PARTIAL"


def test_not_adopted_neither():
    assert R.policy_words(s0(), pooled_of(), 3)["word"] == "NOT ADOPTED"


def test_harm_blocks_everything():
    s = s0(arr_top=BIG, arr_under=BIG, disturbed=mk(2, 20, 1000))
    w = R.policy_words(s, pooled_of(arr_top=BIG, arr_under=BIG), 3)
    assert w["word"] == "NOT ADOPTED" and w["clauses"]["harmed"] == ["disturbed"]
    s = s0(arr_top=BIG, disturbed=mk(2, 20, 1000))
    assert R.policy_words(s, pooled_of(arr_top=BIG), 3)["word"] == "NOT ADOPTED"   # PARTIAL needs NO HARM


def test_wall_lower_blocks_gain_not_partial_logic():
    s = s0(arr_top=BIG, arr_under=BIG, arr_wall=mk(2, 20, 1000))
    w = R.policy_words(s, pooled_of(arr_top=BIG, arr_under=BIG), 3)
    assert not w["gain"] and w["word"] == "NOT ADOPTED"       # both stacks gained: not "one of the two"
    # lower but not significant does not block
    s = s0(arr_top=BIG, arr_under=BIG, arr_wall=mk(2, 5, 1000), arr_occupied=mk(1, 3, 1000))
    assert R.policy_words(s, pooled_of(arr_top=BIG, arr_under=BIG), 3)["word"] == "ADOPT"


def test_exactly_plus_five_points():
    n = 400
    # +5.0 points: gained - lost = 20, p tiny -> passes
    assert R.gain_rule(mk(25, 5, n))
    # +4.75 points (19 net) -> fails
    assert not R.gain_rule(mk(24, 5, n))


def test_p_boundary():
    # 13 vs 4: p = 0.049 (< 0.05); 12 vs 4: p = 0.077 (> 0.05)
    assert R.mcnemar_exact(13, 4) < 0.05 < R.mcnemar_exact(12, 4)
    assert R.gain_rule(mk(13, 4, 100))          # +9 points, p just below
    assert not R.gain_rule(mk(12, 4, 100))      # +8 points, p just above
    assert R.gain_rule(mk(14, 4, 200))          # exactly +5.0 points, p < 0.05


def test_undecided_when_seeds_missing():
    s = s0(arr_top=BIG, arr_under=BIG)
    assert R.policy_words(s, pooled_of(arr_top=BIG, arr_under=BIG), 2)["word"] == "UNDECIDED"


def test_lever():
    assert R.lever_word(mk(30, 5, 1000)) == "LEVER"
    assert R.lever_word(mk(12, 4, 1000)) == "NULL"
    assert R.lever_word(mk(4, 30, 1000)) == "NULL"       # significantly lower is still NULL


def rows(ids, succ):
    return [{"scene_id": i, "scene_hash": "h" + i, "success": s, "heldout": False, "band": "b",
             "termination": "success_hold" if s else "timeout"} for i, s in zip(ids, succ)]


def test_pair_counts():
    a = rows(["a", "b", "c", "d"], [True, True, False, False])
    b = rows(["d", "c", "b", "a"], [True, False, False, False])      # order must not matter
    x = R.pair(a, b, "t")
    assert x["gained"] == 2 and x["lost"] == 1     # a: S vs F gained; b: S vs F gained; d: F vs S lost


def test_scene_list_mismatch_refused():
    a = rows(["a", "b", "c"], [True, True, True])
    b = rows(["a", "b", "x"], [True, True, True])
    with pytest.raises(SystemExit, match="SCENE LIST MISMATCH"):
        R.pair(a, b, "t")
    with pytest.raises(SystemExit, match="SCENE LIST MISMATCH"):
        R.pair(a, a[:2], "t")


def test_policy_cli_refuses_mismatch_and_missing(tmp_path):
    root = tmp_path
    arms = [f"p4_take_s{k}" for k in range(3)] + [f"ft_calm_s{k}" for k in range(3)] + ["ft_all_s0"]
    for arm in arms:
        for c in R.CENSUSES:
            d = root / "census" / arm / c
            d.mkdir(parents=True)
            ids = ["a", "b", "c"] if not (arm == "ft_calm_s1" and c == "arr_top") else ["a", "b"]
            (d / "index.json").write_text(json.dumps({"truth": {"rows": rows(ids, [True] * len(ids))}}))

    class A:
        pass
    a = A()
    a.root, a.out, a.allow_missing = str(root), str(tmp_path / "o.json"), ""
    with pytest.raises(SystemExit, match="SCENE LIST MISMATCH"):
        R.cmd_policy(a)
    a.allow_missing = "ft_calm_s1"
    assert R.cmd_policy(a) == 0
    a.allow_missing = "ft_calm_s1,ft_all_s0"
    assert R.cmd_policy(a) == 0
    import shutil
    shutil.rmtree(root / "census" / "ft_all_s0")
    a.allow_missing = "ft_calm_s1"
    with pytest.raises(SystemExit, match="MISSING census"):
        R.cmd_policy(a)


def test_wm_structure_words():
    import numpy as np

    def ev(hits, n=100):
        h = np.zeros(n, bool)
        h[:hits] = True
        return {"key": np.arange(n)[:, None], "hit": h}
    e = {"slots_s0": ev(75), "slots_s1": ev(70), "step_wide_s0": ev(40)}
    assert R.wm_p_words(e, set())["word"] == "CARRIES"
    e = {"slots_s0": ev(69), "slots_s1": ev(75), "step_wide_s0": ev(40)}
    assert R.wm_p_words(e, set())["word"] == "PARTIAL"
    e = {"slots_s0": ev(60), "slots_s1": ev(60), "step_wide_s0": ev(60)}
    assert R.wm_p_words(e, set())["word"] == "NO"
    e = {"slots_s0": ev(69), "slots_s1": ev(69), "step_wide_s0": ev(75)}
    assert R.wm_p_words(e, set())["word"] == "NO"


def test_display_thresholds():
    def b(k, m, s, n=100):
        return {"kread": {"num": k, "den": n}, "moved": {"num": m, "den": n}, "still": {"num": s, "den": n}}
    assert R.meets_display(b(99, 90, 97))["all"]
    assert not R.meets_display(b(98, 90, 97))["all"]
    assert not R.meets_display(b(99, 89, 97))["moved"]
    assert not R.meets_display(b(99, 90, 96))["still"]
