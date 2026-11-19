"""play:v1 (R9 amendment #5): determinism, action range, that it touches
things, the demos / takeover / shake collection paths, and that the world-
model loader reads what it collects."""

import json
import os

import numpy as np
import pytest

from toy_wm.data import collect
from toy_wm.data.collect import TakeoverSpec, run_collection
from toy_wm.data.play import PlayPolicy
from toy_wm.data.rollout import ShakeSpec
from toy_wm.data.schema import read_episode
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.world import World


def _scenes(n, ns):
    scenes, _ = collect.demo_scenes("commanded", ns, n, ["trained"],
                                    frozenset())
    return scenes


def _run(scene, seed_path, steps):
    """Actions and the latched / object-position trace of play on scene."""
    w = World(scene, CONSTANTS)
    p = PlayPolicy(CONSTANTS, seed_path)
    acts, lat, xz = [], [], []
    for _ in range(steps):
        a, phase, stage = p.act(w.observable_state())
        assert (phase, stage) == (255, 255)
        acts.append(np.asarray(a))
        w.step(a)
        lat.append(w.latched_idx is not None)
        xz.append([(b.x, b.z) for b in w.engine.bodies])
    return np.stack(acts), np.array(lat), np.array(xz)


def _index(d):
    with open(os.path.join(d, "index.json")) as f:
        return json.load(f)


def test_deterministic_per_seed_path():
    sc = _scenes(1, "test_play_det")[0]
    a1, _, _ = _run(sc, sc.seed_path, 150)
    a2, _, _ = _run(sc, sc.seed_path, 150)
    a3, _, _ = _run(sc, sc.seed_path + "/other", 150)
    assert a1.dtype == np.float32 and a1.shape == (150, 3)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, a3)
    with pytest.raises(ValueError):
        PlayPolicy(CONSTANTS, "")


def test_actions_in_range_and_it_interacts():
    n_latch_eps, moved = 0, 0
    for sc in _scenes(6, "test_play_range"):
        acts, lat, xz = _run(sc, sc.seed_path, 150)
        assert np.isfinite(acts).all()
        assert (np.abs(acts[:, :2]) <= 1.0).all()
        assert set(np.unique(acts[:, 2]).tolist()) <= {0.0, 1.0}
        assert np.abs(acts[:, :2]).max() > 0.0
        n_latch_eps += int(lat.any())
        disp = np.linalg.norm(np.diff(xz, axis=0), axis=-1).max(axis=1)
        moved += int((disp > 0.2).sum())
    assert n_latch_eps >= 3          # grabs latch (6 scenes)
    assert moved >= 50               # objects move


@pytest.fixture(scope="module")
def play_demos(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("play_demos"))
    run_collection("demos", "", 2, "test_play_demos", ["trained"],
                   "play:v1", 0.0, out, "", "commanded", None, None, None, None)
    return out


@pytest.fixture(scope="module")
def play_takeover(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("play_takeover"))
    run_collection("demos", "", 2, "test_play_takeover", ["trained"],
                   "play:v1", 0.0, out, "", "commanded", None,
                   TakeoverSpec("teacher:auto4_v2", 5, 45), None, None)
    return out


@pytest.fixture(scope="module")
def play_shaken(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("play_shaken"))
    run_collection("demos", "", 3, "test_play_shaken", ["trained"],
                   "play:v1", 0.0, out, "", "commanded", None, None,
                   ShakeSpec(2, 16.0, 150), None)
    return out


def _episodes(d):
    out = []
    for r in _index(d)["episodes"]:
        out.append(read_episode(os.path.join(d, f"{r['episode_id']}.npz")))
    return out


def test_demos_episodes(play_demos):
    idx = _index(play_demos)
    assert idx["policy_id"] == "play:v1" and idx["counts"]["total"] == 2
    lat_any, moved_any = False, False
    for arrays, meta in _episodes(play_demos):
        T = meta["T"]
        # play has no task: it always runs to the step limit, never a
        # success
        assert T == CONSTANTS.t_max and meta["termination"] == "timeout"
        assert meta["success"] is False and meta["t_success"] == -1
        assert meta["policy_id"] == "play:v1"
        assert arrays["actions"].shape == (T, 3)
        assert "exec_actions" not in arrays   # executed == actions
        assert arrays["obs"].shape[0] == T + 1
        assert arrays["proprio"].shape == (T + 1, 4)
        lat_any |= bool((arrays["proprio"][:, 3] > 0.5).any())
        ps = arrays["priv_state"]
        n = len(meta["scene"]["objects"])
        body = ps[:, 2:].reshape(T + 1, n, 5)[:, :, :2]
        moved_any |= bool((np.linalg.norm(np.diff(body, axis=0),
                                          axis=-1) > 0.2).any())
    assert lat_any and moved_any


def test_demos_replay_from_actions(play_demos):
    """The stored actions are what was executed: re-simulating them from
    the scene reproduces the stored proprioception."""
    for arrays, meta in _episodes(play_demos):
        sc = collect.any_scene_from_dict(meta["scene"])
        w = World(sc, CONSTANTS)
        for a in arrays["actions"]:
            w.step(a)
        assert np.array_equal(w.proprio(), arrays["proprio"][-1])


def test_takeover_episodes(play_takeover):
    idx = _index(play_takeover)
    assert idx["counts"]["total"] == 2
    assert idx["takeover"]["driver"] == "teacher:auto4_v2"
    for arrays, meta in _episodes(play_takeover):
        assert meta["policy_id"] == "play:v1"
        assert meta["driver_policy_id"] == "teacher:auto4_v2"
        assert 5 <= meta["takeover_t"] <= 45
        # the saved segment is the play part, run to the step limit
        assert meta["T"] == CONSTANTS.t_max
        assert meta["success"] is False
        assert arrays["actions"].shape == (meta["T"], 3)
        assert "exec_actions" not in arrays
        assert set(np.unique(arrays["phase"]).tolist()) == {255}
        # it starts at the driver's state, not the scene start
        sc = meta["scene"]
        assert (arrays["proprio"][0, 0], arrays["proprio"][0, 1]) != \
            (sc["eff_x0"], sc["eff_z0"])


def test_loader_reads_play_corpora(play_demos, play_takeover, play_shaken):
    pytest.importorskip("torch")
    from toy_wm.wm.dataset import anchor_jvalid, load_wm_corpus
    from toy_wm.wm.state import CHUNK
    ds, rep = load_wm_corpus([play_demos, play_takeover, play_shaken],
                             "cpu")
    assert rep["episodes"] == 7
    by = {c["dir"]: c for c in rep["corpora"]}
    assert by[os.path.normpath(play_demos)]["episodes_with_shakes"] == 0
    assert by[os.path.normpath(play_takeover)]["episodes_with_shakes"] == 0
    sh = by[os.path.normpath(play_shaken)]
    assert sh["episodes_with_shakes"] == 3
    T = CONSTANTS.t_max
    exp_anchors, exp_dropped = 0, 0
    for _arrays, meta in _episodes(play_shaken):
        ts = sorted(ev["t"] for ev in meta["shake"]["schedule"])
        jv = anchor_jvalid(T, ts)
        exp_anchors += int((jv >= 1).sum())
        exp_dropped += int((jv == 0).sum())
    assert sh["anchors"] == exp_anchors
    assert sh["anchors_dropped_by_shakes"] == exp_dropped
    assert sh["time_points_masked_by_shakes"] > 0
    assert rep["anchors"] == exp_anchors + 4 * (T - CHUNK + 1)
    assert int(ds.anchor_jvalid.min()) >= 1
