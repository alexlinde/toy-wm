import numpy as np
import pytest

from toy_wm.data.schema import (SCHEMA_VERSION, content_hash, read_episode,
                                write_episode)
from toy_wm.world.raster import OBS_PX


def _tiny(tmp_path):
    arrays = {
        "obs": np.zeros((3, OBS_PX, OBS_PX, 3), dtype=np.uint8),
        "proprio": np.zeros((3, 4), dtype=np.float32),
        "actions": np.zeros((2, 3), dtype=np.float32),
        "phase": np.zeros(2, dtype=np.uint8),
        "stage": np.full(2, 255, dtype=np.uint8),
        "priv_state": np.zeros((3, 7), dtype=np.float32),
    }
    meta = {
        "schema_version": SCHEMA_VERSION, "world_version": 1,
        "constants_hash": "x", "code_git_sha": "y", "versions": {},
        "task_family": "push_to_goal", "scene": {"scene_id": "s"},
        "scene_hash": "h", "band": "A", "policy_id": "teacher:auto4_v2",
        "action_noise": 0.0, "seed_path": "t/0", "T": 2,
        "termination": "timeout", "success": False, "t_success": -1,
        "final_dist": 1.0, "initial_dist": 2.0, "progress": 0.5,
        "t_stage1": -1, "created_at": "now",
    }
    return arrays, meta


def test_roundtrip_and_hash_stability(tmp_path):
    arrays, meta = _tiny(tmp_path)
    ep_id, path = write_episode(str(tmp_path), arrays, meta)
    arrays2, meta2 = read_episode(path)
    for k in arrays:
        assert np.array_equal(arrays[k], arrays2[k])
    assert meta2["content_hash"].startswith(ep_id)
    # created_at must not affect the hash
    meta_b = dict(meta)
    meta_b["created_at"] = "later"
    assert content_hash(arrays, meta) == content_hash(arrays, meta_b)


def test_refuses_wrong_version(tmp_path):
    arrays, meta = _tiny(tmp_path)
    meta["schema_version"] = 3
    with pytest.raises(ValueError):
        write_episode(str(tmp_path), arrays, meta)


def test_refuses_missing_meta(tmp_path):
    arrays, meta = _tiny(tmp_path)
    del meta["scene_hash"]
    with pytest.raises(KeyError):
        write_episode(str(tmp_path), arrays, meta)
