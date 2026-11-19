"""The web-demo importer: a synthetic export recorded exactly as the page
would (start state, actions, checkpoints, end), replayed in Python."""

import copy
import importlib.util
import json
import os

import numpy as np
import pytest

from toy_wm.data.schema import read_episode
from toy_wm.train.dataset import instr_ids, load_corpus_ext
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes import rest_z
from toy_wm.world.scenes4 import (OBJ_COLOR_NAMES, TILE_COLOR_NAMES,
                                  bind_instruction, demo_scene4,
                                  scene4_to_dict)
from toy_wm.world.world import World

_s = importlib.util.spec_from_file_location(
    "import_web_demos", os.path.join(os.path.dirname(__file__), "..",
                                     "scripts", "import_web_demos.py"))
M = importlib.util.module_from_spec(_s)
_s.loader.exec_module(M)

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "web", "fixtures",
                       "demo_export.json")


def _state(world):
    e = world.engine
    return {"eff_x": e.eff_x, "eff_z": e.eff_z,
            "grip_cmd_prev": int(world.grip_cmd_prev),
            "latched_idx": e.latched_idx, "latch_dx": e.latch_dx,
            "latch_dz": e.latch_dz,
            "bodies": [{"x": b.x, "z": b.z, "vx": b.vx, "vz": b.vz}
                       for b in e.bodies]}


def _two_block_scene():
    for i in range(200):
        s = demo_scene4("test/import", i, C, frozenset())
        if all(o.shape == "block" for o in s.objects):
            return s
    raise AssertionError("no two-block scene in 200 seeds")


def _record(scene, edit, actions, pair, words, verified_by_page):
    """What the page exports: world from the scene, `edit` applied (a
    state the generator never makes), actions stepped, state recorded."""
    bound = M.bind_pair(scene4_to_dict(scene), tuple(pair))
    w = World(bound, C)
    edit(w)
    start = _state(w)
    cps = []
    for t, a in enumerate(actions):
        w.step(np.asarray(a, dtype=np.float32))
        if (t + 1) % 8 == 0 or t + 1 == len(actions):
            cps.append({"t": t + 1, "eff": [w.engine.eff_x, w.engine.eff_z],
                        "bodies": [[b.x, b.z] for b in w.engine.bodies]})
    return {
        "id": f"d{len(words)}-{pair[1]}", "recorded_at": "2026-11-19T00:00:00Z",
        "seed": "page-seed", "seed_path": scene.seed_path,
        "scene": scene4_to_dict(bound if len(words) == 4 else scene),
        "words": words, "meant": None,
        "grounded": [pair], "pair": list(pair), "policy_steps_before": 3,
        "edited": True, "start": start,
        # float32 values, as the page records them
        "actions": [[float(np.float32(x)) for x in a] for a in actions],
        # at least hold_steps still steps, so the lab rule can fire
        "checkpoints": cps, "end": _state(w), "settle_steps": 14,
        "verified": verified_by_page}


def _stack_edit(w):
    """Object 0 resting on object 1 (placed, then still-stepped to rest)."""
    b0, b1 = w.engine.bodies
    x1 = 12.0 if w.scene.ped_x > 32.0 else 52.0   # clear of the pedestal
    b1.x = x1
    b0.x = x1 + 1.0
    b0.z = b1.z + b1.half + b0.half + 1.0
    for _ in range(40):
        w.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    w.grip_cmd_prev = 0.0
    w.engine.eff_x, w.engine.eff_z = 20.0, 30.0


def _carry_actions(w_scene):
    """approach, descend, close, lift, carry right, release."""
    acts = [[1.0, 0.0, 0] for _ in range(6)]
    acts += [[0.0, -1.0, 0] for _ in range(4)]
    acts += [[0.0, 0.0, 1] for _ in range(2)]
    acts += [[0.0, 1.0, 1] for _ in range(4)]
    acts += [[1.0, 0.0, 1] for _ in range(8)]
    acts += [[0.0, 0.0, 0] for _ in range(3)]
    return acts


def _at_goal_edit(slot, goal_x):
    def edit(w):
        b = w.engine.bodies[slot]
        b.x = goal_x
        b.z = rest_z(w.scene.objects[slot].shape, C)
        b.vx = b.vz = 0.0
    return edit


def _pair_of(scene, slot, goal_slot):
    t = bind_instruction(scene, slot, goal_slot)
    dest = ("pedestal" if goal_slot == "ped" else TILE_COLOR_NAMES[
        t.tile_colors[0 if goal_slot == "tile_a" else 1]])
    return (OBJ_COLOR_NAMES[scene.objects[slot].color_idx], dest)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    scene = _two_block_scene()
    pa = _pair_of(scene, 0, "tile_a")
    pb = _pair_of(scene, 1, "tile_b")
    # A: object 0 already at tile_a (verified), B: same for object 1
    # against tile_b, C: stacked start + a carry that does not finish
    a = _record(scene, _at_goal_edit(0, scene.tile_xa),
                [[0.0, 0.0, 0]] * 4, pa, ["a", "b"], True)
    b = _record(scene, _at_goal_edit(1, scene.tile_xb),
                [[0.0, 0.0, 0]] * 9, pb, ["a", "b", "c"], True)
    pc = _pair_of(scene, 0, "tile_b")
    c = _record(scene, _stack_edit, _carry_actions(scene), pc,
                ["a", "b", "c", "d"], True)    # the page is wrong: unverified
    doc = {"format": "toy-wm-demo/1", "saved_at": "2026-11-19T00:00:00Z",
           "page": {"policy": "p", "policy_sha256": "0" * 64, "lang": "l"},
           "demos": [a, b, c]}
    d = tmp_path_factory.mktemp("web")
    path = str(d / "export.json")
    with open(path, "w") as f:
        json.dump(doc, f)
    return {"scene": scene, "doc": doc, "path": path, "dir": d}


def _run(synth, tmp_path, include, doc=None, name="t"):
    path = synth["path"]
    if doc is not None:
        path = str(tmp_path / "bad.json")
        with open(path, "w") as f:
            json.dump(doc, f)
    out = str(tmp_path / f"out_{include}")
    return M.import_file(path, out, name, include), out


def test_import_all_exact_and_loadable(synth, tmp_path):
    code, out = _run(synth, tmp_path, "all")
    assert code == 0
    idx = json.load(open(os.path.join(out, "index.json")))
    assert [r["T"] for r in idx["episodes"]] == [4, 9, 27]
    assert idx["policy_id"] == "human:web"
    assert [r["success"] for r in idx["episodes"]] == [True, True, False]
    assert idx["episodes"][2]["flag"] == "unverified"
    assert not any(r["seed_path"].startswith("suite")
                   for r in idx["episodes"])
    assert [r["seed_path"] for r in idx["episodes"]] == \
        [f"human/t/{k}" for k in range(3)]
    for k, r in enumerate(idx["episodes"]):
        arr, meta = read_episode(os.path.join(out, r["episode_id"] + ".npz"))
        T = meta["T"]
        assert meta["max_state_diff"] <= 1e-9
        assert arr["obs"].shape == (T + 1, 128, 128, 3)
        assert arr["proprio"].shape == (T + 1, 4)
        assert arr["actions"].shape == (T, 3)
        assert arr["priv_state"].shape == (T + 1, 2 + 5 * 2)
        assert arr["phase"].shape == arr["stage"].shape == (T,)
        assert meta["start_state_restored"] and meta["edited"]
        assert meta["policy_steps_before"] == 3
        assert meta["policy_id"] == "human:web"
        pair = synth["doc"]["demos"][k]["pair"]
        want = [OBJ_COLOR_NAMES.index(pair[0]),
                4 if pair[1] == "pedestal"
                else TILE_COLOR_NAMES.index(pair[1])]
        assert instr_ids(meta["scene"]).tolist() == want
        # frame 0 is the restored state, rendered directly
        sc = synth["scene"]
        w = World(M.bind_pair(scene4_to_dict(sc), tuple(pair)), C)
        M.restore_state(w, synth["doc"]["demos"][k]["start"])
        assert np.array_equal(arr["obs"][0], w.render_obs())
        assert np.array_equal(arr["proprio"][0], w.proprio())
    # the stacked start really is off the generator's ground rest height
    st = synth["doc"]["demos"][2]["start"]["bodies"][0]
    assert st["z"] > rest_z("block", C) + 1.0


def test_trainer_loader_mixed_corpora(synth, tmp_path):
    _, out = _run(synth, tmp_path, "all")
    # a second corpus: the same episodes under another label
    train, val, rep = load_corpus_ext(
        [("human", out)], [("again", out)], 16, 1, "cpu")
    assert rep["per_family"]["human"]["excluded"] == 1   # the unverified
    assert val.n_samples > 0 and train.n_samples > val.n_samples
    assert train.instr.shape[1] == 2
    assert train.aux_instr.shape[1] == 22


def test_include_verified_drops_unverified(synth, tmp_path):
    code, out = _run(synth, tmp_path, "verified")
    assert code == 0
    idx = json.load(open(os.path.join(out, "index.json")))
    assert len(idx["episodes"]) == 2
    assert idx["counts"]["dropped_unverified"] == 1
    assert all(r["lab_verified"] for r in idx["episodes"])


def test_refuses_existing_index(synth, tmp_path):
    _, out = _run(synth, tmp_path, "all")
    with pytest.raises(SystemExit):
        M.import_file(synth["path"], out, "t", "all")


def _corrupt(synth, mutate):
    doc = copy.deepcopy(synth["doc"])
    mutate(doc["demos"][2])
    return doc


@pytest.mark.parametrize("what", ["action", "start", "bodies", "pair"])
def test_corruptions_are_refused(synth, tmp_path, what):
    def mutate(d):
        if what == "action":
            d["actions"][5][0] -= 0.25
        elif what == "start":
            d["start"]["bodies"][0]["x"] += 0.5
        elif what == "bodies":
            d["start"]["bodies"].append(d["start"]["bodies"][0])
    doc = _corrupt(synth, mutate)
    if what == "pair":
        have = {OBJ_COLOR_NAMES[o["color_idx"]]
                for o in doc["demos"][2]["scene"]["objects"]}
        absent = next(n for n in OBJ_COLOR_NAMES if n not in have)
        doc["demos"][2]["pair"] = [absent, "pedestal"]
    code, out = _run(synth, tmp_path, "all", doc=doc)
    assert code == 1
    idx = json.load(open(os.path.join(out, "index.json")))
    assert len(idx["episodes"]) == 2          # the other two survive
    assert idx["counts"]["refused"] == 1


def test_wrong_format_refused(synth, tmp_path):
    doc = copy.deepcopy(synth["doc"])
    doc["format"] = "toy-wm-demo/2"
    with pytest.raises(SystemExit):
        _run(synth, tmp_path, "all", doc=doc)


def test_page_verdict_mismatch_warns_not_refuses(synth, tmp_path, capsys):
    code, _ = _run(synth, tmp_path, "all")
    assert code == 0
    assert "page verified=True but lab rule says False" in \
        capsys.readouterr().err


@pytest.mark.skipif(not os.path.exists(FIXTURE),
                    reason="web/fixtures/demo_export.json not produced yet")
def test_web_fixture_replays_exactly(tmp_path):
    with open(FIXTURE) as f:
        doc = json.load(f)
    demos = M.validate_export(doc)
    assert demos
    for k, d in enumerate(demos):
        M.validate_demo(d, f"demos[{k}]")
        r = M.replay_demo(d, "fixture", k)
        assert r.max_diff <= 1e-9, (d["id"], r.max_diff)
