import numpy as np

from toy_wm.eval.truth import SuccessTracker, aggregate
from toy_wm.world.constants import CONSTANTS


def _priv(x, vx):
    # layout: eff_x, eff_z, then (x, z, angle, vx, vz) for one object
    return np.array([0, 0, x, 10.0, 0.0, vx, 0.0], dtype=np.float32)


def test_tracker_holds_then_fires():
    tr = SuccessTracker(CONSTANTS, 0, 40.0)
    for i in range(CONSTANTS.hold_steps - 1):
        assert not tr.update(_priv(40.5, 0.0))
    assert tr.update(_priv(40.5, 0.0))


def test_tracker_resets_on_motion_and_distance():
    tr = SuccessTracker(CONSTANTS, 0, 40.0)
    for _ in range(5):
        assert not tr.update(_priv(40.5, 0.0))
    assert not tr.update(_priv(40.5, 5.0))  # moving: reset
    for _ in range(CONSTANTS.hold_steps - 1):
        assert not tr.update(_priv(40.5, 0.0))
    assert tr.update(_priv(40.5, 0.0))
    tr2 = SuccessTracker(CONSTANTS, 0, 40.0)
    assert not tr2.update(_priv(40.0 + CONSTANTS.tol_success + 0.1, 0.0))
    assert tr2.hold == 0


def _row(band, success, progress):
    return {"band": band, "success": success, "progress": progress}


def test_aggregate_mixed():
    rows = [_row("A", True, 1.0), _row("A", False, 0.4),
            _row("B", True, 1.0), _row("B", True, 0.9),
            _row("C", False, 0.0)]
    agg = aggregate(rows)
    assert agg["overall"]["n"] == 5 and agg["overall"]["successes"] == 3
    assert agg["per_band"]["A"]["rate"] == 0.5
    assert agg["per_band"]["B"]["successes"] == 2
    assert agg["per_band"]["C"]["rate"] == 0.0
    assert abs(agg["per_band"]["A"]["mean_progress"] - 0.7) < 1e-6


def test_aggregate_all_pass_and_all_fail():
    assert aggregate([_row("A", True, 1.0)])["overall"]["rate"] == 1.0
    assert aggregate([_row("A", False, 0.0)])["overall"]["rate"] == 0.0
