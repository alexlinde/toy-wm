import numpy as np

from toy_wm.eval.truth import SuccessTracker, aggregate
from toy_wm.world.constants import CONSTANTS


def _priv(x, vx):
    # layout: eff_x, eff_z, then (x, z, angle, vx, vz) for one object
    return np.array([0, 0, x, 10.0, 0.0, vx, 0.0], dtype=np.float32)


def test_tracker_holds_then_fires():
    tr = SuccessTracker(CONSTANTS, 0, 40.0, None)
    for i in range(CONSTANTS.hold_steps - 1):
        assert not tr.update(_priv(40.5, 0.0))
    assert tr.update(_priv(40.5, 0.0))


def test_tracker_resets_on_motion_and_distance():
    tr = SuccessTracker(CONSTANTS, 0, 40.0, None)
    for _ in range(5):
        assert not tr.update(_priv(40.5, 0.0))
    assert not tr.update(_priv(40.5, 5.0))  # moving: reset
    for _ in range(CONSTANTS.hold_steps - 1):
        assert not tr.update(_priv(40.5, 0.0))
    assert tr.update(_priv(40.5, 0.0))
    tr2 = SuccessTracker(CONSTANTS, 0, 40.0, None)
    assert not tr2.update(_priv(40.0 + CONSTANTS.tol_success + 0.1, 0.0))
    assert tr2.hold == 0


def _row(band, success, progress):
    return {"band": band, "success": success, "progress": progress,
            "heldout": band == "C"}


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
    # trained / never-trained split by the rows' heldout flag
    assert (agg["trained"]["n"], agg["trained"]["successes"]) == (4, 3)
    assert (agg["heldout"]["n"], agg["heldout"]["successes"]) == (1, 0)


def test_aggregate_all_pass_and_all_fail():
    assert aggregate([_row("A", True, 1.0)])["overall"]["rate"] == 1.0
    assert aggregate([_row("A", False, 0.0)])["overall"]["rate"] == 0.0


def test_v5_finish_rule_tile_and_pedestal():
    """World v5 (R8 amendment #5): tol_success = tile_half_w = 5 u (the
    object's centre over the tile); a pedestal goal also needs the object
    resting on top."""
    from toy_wm.eval.truth import PlaceTracker
    assert CONSTANTS.tol_success == CONSTANTS.tile_half_w == 5.0

    def fires(tr, x, z=10.0):
        p = np.array([0, 0, x, z, 0.0, 0.0, 0.0], dtype=np.float32)
        return any(tr.update(p) for _ in range(CONSTANTS.hold_steps))
    assert fires(SuccessTracker(CONSTANTS, 0, 40.0, None), 44.9)
    assert not fires(SuccessTracker(CONSTANTS, 0, 40.0, None), 45.1)
    top = CONSTANTS.ground_z + CONSTANTS.ped_height + 4.0
    assert fires(PlaceTracker(CONSTANTS, 0, 40.0, top - 0.5, None), 44.9, top)
    assert not fires(PlaceTracker(CONSTANTS, 0, 40.0, top - 0.5, None), 44.9,
                     CONSTANTS.ground_z + 4.0)          # beside, on ground
