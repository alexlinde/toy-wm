import glob
import os

import numpy as np

from toy_wm.data.collect import run_collection
from toy_wm.data.rollout import replay_obs
from toy_wm.data.schema import read_episode
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import scene_from_dict


def _collect(tmp_path, name):
    out = str(tmp_path / name)
    run_collection("demos", "", 3, "test_determinism", ["A", "B", "C"],
                   "teacher:push_v1", 0.0, out, "", "push", 0,
                   "ddpm100", "", None, None, None)
    hashes = {}
    for p in sorted(glob.glob(os.path.join(out, "*.npz"))):
        _, meta = read_episode(p)
        hashes[meta["seed_path"]] = meta["content_hash"]
    return out, hashes


def test_collect_twice_identical(tmp_path):
    _, ha = _collect(tmp_path, "a")
    _, hb = _collect(tmp_path, "b")
    assert ha == hb and len(ha) == 3


def test_replay_reproduces_obs(tmp_path):
    out, _ = _collect(tmp_path, "c")
    paths = sorted(glob.glob(os.path.join(out, "*.npz")))[:2]
    for p in paths:
        arrays, meta = read_episode(p)
        scene = scene_from_dict(meta["scene"])
        obs2 = replay_obs(scene, arrays["actions"], CONSTANTS)
        assert np.array_equal(obs2, arrays["obs"])
