"""Chunk labels after an in-chunk disturbance (burst / shake) are not
supervised: valid[t0, k] needs no disturbed step in [t0, t0+k-1]."""

import json

import numpy as np

from toy_wm.data.collect import run_collection
from toy_wm.data.rollout import PerturbSpec, ShakeSpec
from toy_wm.data.schema import read_episode
from toy_wm.train.dataset import (_episode_samples, disturbed_steps,
                                  load_corpus)

T, H = 30, 16
BURST = {"start": 5, "length": 4, "dir": 0, "dx": 0.8, "dz": 0.0,
         "grip": False}
META = {"perturb": {"schedule": [BURST], "spec": {}},
        "shake": {"schedule": [{"t": 12, "impulses": [[4.0, 4.0]]}],
                  "spec": {}}}


def _arrays(T):
    return {"actions": np.zeros((T, 3), np.float32),
            "obs": np.zeros((T + 1, 2, 2, 3), np.uint8),
            "proprio": np.zeros((T, 4), np.float32)}


def _row(n_true):
    r = np.zeros(H, dtype=bool)
    r[:n_true] = True
    return r


def test_disturbed_steps():
    d = disturbed_steps(META, T)
    assert list(np.flatnonzero(d)) == [5, 6, 7, 8, 12]


def test_exact_valid_rows():
    valid = _episode_samples(_arrays(T), H, META)[5]
    # first disturbed step d >= t0 -> positions 0..d-t0 stay valid
    expect = {0: _row(6),    # d=5
              4: _row(2),    # d=5
              5: _row(1),    # d=5
              8: _row(1),    # d=8
              9: _row(4),    # d=12
              12: _row(1),   # d=12
              13: _row(16)}  # nothing disturbed ahead
    for t0, row in expect.items():
        np.testing.assert_array_equal(valid[t0], row, err_msg=f"t0={t0}")
    nm = _episode_samples(_arrays(T), H, META)[6]
    base = _episode_samples(_arrays(T), H, {})[5]
    assert nm == int(base.sum()) - int(valid.sum()) > 0


def test_driver_phase_and_undisturbed_unchanged():
    drv = {k: dict(v, phase="driver") for k, v in META.items()}
    assert not disturbed_steps(drv, T).any()
    ref = np.zeros((T, H), dtype=bool)
    for t in range(T):
        ref[t, :min(H, T - t)] = True
    for meta in ({}, drv, {"perturb": {"schedule": [], "spec": {}}}):
        out = _episode_samples(_arrays(T), H, meta)
        np.testing.assert_array_equal(out[5], ref)
        assert out[6] == 0


def test_bad_schedule_fails_loudly():
    for bad in ({"perturb": {"schedule": [{"start": 1}]}},
                {"shake": {"schedule": [{"x": 1}]}},
                {"perturb": {"spec": {}}},
                {"shake": {"schedule": [], "phase": "other"}}):
        try:
            disturbed_steps(bad, T)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_end_to_end_report_count(tmp_path):
    out = str(tmp_path / "c")
    run_collection("demos", "", 5, "test/mask", ["o0_tile_a", "o0_tile_b"],
                   "teacher:push_v1", 0.0, out, "", "commanded", "ddpm100",
                   "", PerturbSpec(bursts=2, length=4, motion=0.8,
                                   grip_prob=0.5, window=20),
                   None, ShakeSpec(count=2, speed=16.0, window=20))
    with open(out + "/index.json") as f:
        rows = json.load(f)["episodes"]
    kept = [r for r in rows if r["success"]]
    assert len(kept) >= 3
    expect = 0
    for r in kept:
        arr, meta = read_episode(f"{out}/{r['episode_id']}.npz")
        n = arr["actions"].shape[0]
        bursts = meta["perturb"]["schedule"]
        shakes = {e["t"] for e in meta["shake"]["schedule"]}
        dist = [any(b["start"] <= t < b["start"] + b["length"]
                    for b in bursts) or t in shakes for t in range(n)]
        for t0 in range(n):
            for k in range(1, min(H, n - t0)):
                if any(dist[t0:t0 + k]):
                    expect += 1
    assert expect > 0
    train, val, rep = load_corpus([(0, out)], H, 1, "cpu")
    assert rep["chunk_disturbance_masked"] == {out: expect}
    total = int(train.valid.sum()) + int(val.valid.sum())
    plain = sum(min(H, read_episode(f"{out}/{r['episode_id']}.npz")[0]
                    ["actions"].shape[0] - t0)
                for r in kept for t0 in range(
                    read_episode(f"{out}/{r['episode_id']}.npz")[0]
                    ["actions"].shape[0]))
    assert total == plain - expect
