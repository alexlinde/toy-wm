"""R9 evaluation windows, cases, floors and the §6 arithmetic
(toy_wm/wm/windows.py, toy_wm/wm/floors.py) on hand-made episodes."""

import numpy as np
import pytest

from toy_wm.wm import windows as W
from toy_wm.wm.floors import horizon_report, set_report


def test_window_anchors():
    assert W.window_anchors(20) == [(0, 8), (0, 16), (4, 8), (4, 16),
                                    (8, 8), (12, 8)]
    assert W.window_anchors(7) == []
    a = W.window_anchors(100)
    assert all(t % W.STRIDE == 0 and h in W.HORIZONS and t + h <= 100
               for t, h in a)
    assert (52, 48) in a and (56, 48) not in a


def _episode(T, shake_t):
    """Two objects. Object 0 (colour 2) is carried: latched over steps
    [4, 12), moving +1 u/step in x while latched and still otherwise.
    Object 1 (colour 0) sits still far away. The effector rides with
    object 0 (at its centre + 3 u in z) and starts 10 u left of it."""
    rows = T + 1
    x0 = np.zeros(rows)
    pos = 10.0
    lat = np.zeros(rows)
    for r in range(rows):
        x0[r] = pos
        if 4 <= r < 12:
            lat[r] = 1.0
            pos += 1.0
    ps = np.zeros((rows, 12), np.float32)
    eff_x = np.where(np.arange(rows) < 4, x0 - 10.0, x0)
    ps[:, 0] = eff_x
    ps[:, 1] = 10.0
    ps[:, 2] = x0            # body 0: x z angle vx vz
    ps[:, 3] = 7.0
    ps[:, 5] = np.where(lat > 0, 15.0, 0.0)   # 1 u/step = 15 u/s
    ps[:, 7] = 50.0          # body 1
    ps[:, 8] = 4.0
    prop = np.zeros((rows, 4), np.float32)
    prop[:, 0] = eff_x
    prop[:, 1] = 10.0
    prop[:, 3] = lat
    meta = {"T": T, "heldout": False,
            "scene": {"objects": [{"color_idx": 2}, {"color_idx": 0}],
                      "tile_colors": [0, 1]}}
    if shake_t is not None:
        meta["shake"] = {"schedule": [{"t": shake_t,
                                       "impulses": [[0, 0], [0, 0]]}]}
    arrays = {"priv_state": ps, "proprio": prop,
              "actions": np.zeros((T, 3), np.float32)}
    return arrays, meta


def test_episode_cases_flags():
    arrays, meta = _episode(24, 17)
    c = W.episode_cases(arrays, meta, 3, 100)
    nwin = len(W.window_anchors(24))
    assert c["t"].size == 2 * nwin
    assert set(c["episode"]) == {3}
    assert c["window_id"].min() == 100 and c["window_id"].max() == 100 + nwin - 1
    assert list(c["colour"][:2]) == [2, 0]

    def row(t, h, obj):
        m = (c["t"] == t) & (c["h"] == h) & (c["obj"] == obj)
        assert m.sum() == 1
        return {k: v[m][0] for k, v in c.items()}

    # (0, 8): latched at 8, not at 0; effector 10 u away -> free
    r = row(0, 8, 0)
    assert W.REGIMES[r["regime"]] == "free"
    assert r["disp"] == pytest.approx(4.0) and r["moved"]
    assert not r["shake_excluded"]
    # (4, 8): latched at 4 and at 12? lat[12] = 0 -> release
    assert W.REGIMES[row(4, 8, 0)["regime"]] == "release"
    assert row(4, 8, 0)["disp"] == pytest.approx(8.0)
    # cv floor at (4, 8): v = 15 u/s at t=4 -> predicts +8 u: exact
    assert row(4, 8, 0)["err_cv"] == pytest.approx(0.0, abs=1e-9)
    # (8, 8): latched at 8, not at 16 -> release; (8, 16) too
    assert W.REGIMES[row(8, 8, 0)["regime"]] == "release"
    # (12, 8): not latched, effector at the object (3 u) -> contact
    r = row(12, 8, 0)
    assert W.REGIMES[r["regime"]] == "contact" and not r["moved"]
    # shake at step 17: windows with t <= 17 < t + h are excluded
    assert row(12, 8, 0)["shake_excluded"]          # 12..19
    assert row(16, 8, 0)["shake_excluded"]          # 16..23
    assert not row(8, 8, 0)["shake_excluded"]       # 8..15
    assert row(8, 16, 1)["shake_excluded"]          # 8..23
    # still object: zero displacement and zero floors
    r = row(0, 16, 1)
    assert not r["moved"] and r["err_persist"] == 0.0 and r["err_cv"] == 0.0
    # identity: objects end >= 6 u apart everywhere here
    assert c["identity_ok_window"].all()
    # regime is a window property: both objects agree
    for wid in np.unique(c["window_id"]):
        assert np.unique(c["regime"][c["window_id"] == wid]).size == 1


def test_carry_regime_and_identity_window():
    arrays, meta = _episode(24, None)
    # long carry: latch over the whole of [4, 12] is a carry for (4, 8)
    arrays["proprio"][12, 3] = 1.0
    c = W.episode_cases(arrays, meta, 0, 0)
    m = (c["t"] == 4) & (c["h"] == 8)
    assert {W.REGIMES[g] for g in c["regime"][m]} == {"carry"}
    # bring object 1 to object 0's final place: identity window fails
    arrays["priv_state"][:, 7] = arrays["priv_state"][-1, 2] + 1.0
    arrays["priv_state"][:, 8] = 7.0
    c = W.episode_cases(arrays, meta, 0, 0)
    m = (c["t"] == 16) & (c["h"] == 8)
    assert not c["identity_ok_window"][m].any()
    assert not c["shake_excluded"].any()


def test_shake_steps_refuses_driver_phase():
    assert W.shake_steps({}) == []
    assert W.shake_steps({"shake": {"schedule": [{"t": 9}, {"t": 2}]}}) \
        == [2, 9]
    with pytest.raises(ValueError):
        W.shake_steps({"shake": {"schedule": [], "phase": "driver"}})


def test_forecast_and_identity_stats():
    arrays, meta = _episode(24, None)
    c = W.episode_cases(arrays, meta, 0, 0)
    end = c["end_xz"]
    s = W.forecast_stats(c, end)
    assert s["moved"]["hit"]["1.0"] == 1.0 and s["still"]["hit"]["1.0"] == 1.0
    assert s["moved"]["n"] + s["still"]["n"] == c["t"].size
    # a 1.75 u offset: misses at 1 and 1.5, hits at 2
    off = end + np.array([1.75, 0.0])
    s = W.forecast_stats(c, off)
    assert s["moved"]["hit"]["1.5"] == 0.0 and s["moved"]["hit"]["2.0"] == 1.0
    assert s["still"]["err"]["median"] == pytest.approx(1.75)
    # persistence forecast reproduces the persistence floor
    s = W.forecast_stats(c, c["start_xz"])
    assert s["moved"]["err"]["median"] == pytest.approx(
        s["floor_moved"]["persist"]["median"])
    # identity: truth keeps it; swapping the objects loses it
    i = W.identity_stats(c, end)
    assert i["per_window"] == 1.0 and i["n_windows"] == c["t"].size // 2
    sw = end.copy()
    sw[0::2], sw[1::2] = end[1::2], end[0::2]
    assert W.identity_stats(c, sw)["per_object"] == 0.0
    with pytest.raises(ValueError):
        W.forecast_stats(c, end[:-1])


def test_branch_stats():
    b0 = np.zeros((3, 2, 2))
    alt = b0.copy()
    alt[0, 0] = [4.0, 0.0]      # distinct (object 0)
    alt[1, 1] = [0.5, 0.0]      # same
    alt[2, 0] = [2.0, 0.0]      # neither
    tp = W.branch_pairs(b0, alt)
    assert list(tp["distinct"]) == [True, False, False]
    assert list(tp["same"]) == [False, True, False]
    # forecast: object 0 of anchor 0 moved by 6 (gap 2 <= 3: hit); the
    # same anchor forecast moves 1.6 (>= 1.5: F-ii miss)
    p0 = np.zeros((3, 2, 2))
    pa = p0.copy()
    pa[0, 0] = [6.0, 0.0]
    pa[1, 0] = [1.6, 0.0]
    s = W.branch_stats(b0, alt, p0, pa)
    assert s["n_distinct_cases"] == 1 and s["f_i"] == 1.0
    assert s["n_same_anchors"] == 1 and s["f_ii"] == 0.0
    assert s["f_ii_per_object"] == 0.5


def test_floors_report_counts():
    arrays, meta = _episode(24, 17)
    c = W.concat_cases([W.episode_cases(arrays, meta, 0, 0)])
    rep = set_report(c, 1)
    h8 = rep["horizons"]["8"]
    n8 = sum(1 for t, h in W.window_anchors(24) if h == 8)
    assert h8["windows"] == n8
    assert h8["moved"] + h8["still"] + h8["shake_excluded_cases"] == 2 * n8
    assert h8["shake_excluded_windows"] == 2       # t = 12, 16
    assert sum(h8["regime_cases"].values()) == h8["moved"] + h8["still"]
    f = h8["floors_moved"]
    assert f["better_median"] == min(f["persist"]["median"],
                                     f["cv"]["median"])
    assert horizon_report(W.select(c, c["h"] == 48))["cases"] == 0


def test_parse_sets():
    assert W.parse_sets("a:x,b:y/z") == [("a", "x"), ("b", "y/z")]
    for bad in ("a", "a:x,a:y", ":x"):
        with pytest.raises(ValueError):
            W.parse_sets(bad)
