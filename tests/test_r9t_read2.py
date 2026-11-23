"""Pins the language bars, the shipping rule and the switch's registered line of
research/artifacts/r9t_read2.py (R9 #44), on synthetic inputs."""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "r9t_read2", os.path.join(os.path.dirname(HERE), "research", "artifacts", "r9t_read2.py"))
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)


def test_within_half_point():
    fig = T.FIG43["whatnow"]                       # 2986/3000 = 99.533%
    assert T.within_ok(2971, 3000, fig)            # 99.033%: exactly 0.5 lower... (2971/3000)
    assert not T.within_ok(2970, 3000, fig)        # 99.000%: 0.533 lower
    assert T.within_ok(3000, 3000, fig)            # higher always passes
    assert T.within_ok(1990, 2000, T.FIG43["grounding_trained"])     # 99.5 = 100 - 0.5
    assert not T.within_ok(1989, 2000, T.FIG43["grounding_trained"])


def test_new_bar():
    assert T.new_ok(97, 100) and not T.new_ok(96, 100) and not T.new_ok(0, 0)


def _per(rates0, rates1, rates2, met=True):
    from fractions import Fraction as F
    out = {}
    for k, r in zip(T.SEEDS, (rates0, rates1, rates2)):
        out[k] = {"rates": {b: F(v) for b, v in r.items()}, "met": {b: met for b in r}}
    return out


def test_ship_rule():
    sh = T.ship(_per({"a": 1, "b": 1}, {"a": 1, "b": 1}, {"a": 1, "b": 1}))
    assert sh["ships"] == 0                                    # all tie: nobody worst
    sh = T.ship(_per({"a": "0.9", "b": 1}, {"a": "0.95", "b": 1}, {"a": "0.97", "b": 1}))
    assert sh["ships"] is None and sh["worst_on"][0] == ["a"] and sh["candidates"] == [1, 2]
    sh = T.ship(_per({"a": "0.9"}, {"a": "0.9"}, {"a": "0.97"}))
    assert sh["ships"] == 0                                    # tied lowest is not worst


def _run(d, succ):
    os.makedirs(os.path.join(d, "p0"))
    rows = [{"scene_id": f"s{i}", "scene_hash": f"h{i}", "success": bool(v), "heldout": False,
             "termination": "success_hold" if v else "timeout"} for i, v in enumerate(succ)]
    with open(os.path.join(d, "p0", "index.json"), "w") as f:
        json.dump({"episodes": [], "truth": {"rows": rows}}, f)
    with open(os.path.join(d, "p0", "chooser.json"), "w") as f:
        json.dump({"replans": {}}, f)


def test_switch_line(tmp_path):
    n = 40
    for k in T.SEEDS:
        for s in T.SW_SETS:
            for a in T.SW_ARMS:
                if s == "stackdist" and a == "wm":
                    succ = [i < 20 for i in range(n)]              # loses 10 per seed
                else:
                    succ = [i < 30 for i in range(n)]
                _run(os.path.join(tmp_path, "switch", f"s{k}", f"{s}_{a}"), succ)
    res = T.read_switch(str(tmp_path))
    assert not res["switch_stays"] and "REMOVED" in res["why"]
    assert res["sets"]["stackdist"]["pooled"]["wm_vs_k1"]["lost"] == 30
    assert res["sets"]["dist"]["holds_30"] is False
    T.print_switch(res)
