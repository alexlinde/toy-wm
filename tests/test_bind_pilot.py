"""R8 amendment #29 pilot BIND: arm F (additive FiLM generators, model
only) and arm G (wildcard instructions, --task commanded_any, data only).
Both are switches that default to the recipe; the recipe's own behaviour
is covered by the existing tests."""

import json
import os
import sys
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import (any_scene_from_dict, check_bands,  # noqa: E402
                                 demo_scenes, run_collection, scene_dict_of)
from toy_wm.data.schema import read_episode  # noqa: E402
from toy_wm.train.dataset import (DEST_NULL, N_DEST_IDS, N_OBJ_IDS,  # noqa: E402
                                  NULL_INSTR, OBJ_NULL, aux_targets_ground,
                                  instr_ids, load_corpus)
from toy_wm.train.model import (INSTR_EMB, PolicyModel, config_for,  # noqa: E402
                                config_from_dict, config_to_dict)
from toy_wm.train.policy import CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS as C  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402
from toy_wm.world.scenes import ObjectSpec  # noqa: E402
from toy_wm.world.scenes4 import (DEST_PED, Scene4Spec,  # noqa: E402
                                  TaskAnySpec, bind_instruction,
                                  bind_wildcard, generate_scene4,
                                  is_heldout, resolve_wildcard,
                                  scene4_from_dict, scene4_hash,
                                  scene4_to_dict, wild_kind)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS = "test/bind_any"
GREEN, BLUE, MAGENTA = 1, 2, 1


def _batch(B, seed):
    g = torch.Generator().manual_seed(seed)
    return {"obs_t": torch.rand(B, 3, OBS_PX, OBS_PX, generator=g),
            "obs_tm1": torch.rand(B, 3, OBS_PX, OBS_PX, generator=g),
            "proprio": torch.rand(B, 4, generator=g)}


# ------------------------------------------------------------- arm F

def test_film_modes_parameter_layout():
    torch.manual_seed(0)
    joint = PolicyModel(config_for(16, "joint"))
    add = PolicyModel(config_for(16, "additive"))
    jk = {k: tuple(v.shape) for k, v in joint.state_dict().items()}
    ak = {k: tuple(v.shape) for k, v in add.state_dict().items()}
    # joint keeps the one generator under its old name
    assert jk["trunk.film.0.weight"] == (128, 2 * INSTR_EMB)
    assert not any("film_obj" in k or "film_dest" in k for k in jk)
    assert not any(k.startswith("trunk.film.") for k in ak)
    for g in ("film_obj", "film_dest"):
        assert ak[f"trunk.{g}.0.weight"] == (128, INSTR_EMB)
        assert ak[f"trunk.{g}.2.weight"] == jk["trunk.film.2.weight"]
    assert {k for k in jk if "film" not in k.split(".")[1]} == \
        {k for k in ak if "film" not in k.split(".")[1]}
    with pytest.raises(RuntimeError):          # strict: modes do not mix
        add.load_state_dict(joint.state_dict())


def test_additive_blind_at_init_equals_unmodulated_trunk():
    """Zero-init last layers: the additive trunk at init is the trunk with
    no modulation — same cond as a joint trunk sharing every non-FiLM
    weight, for any instruction."""
    torch.manual_seed(0)
    add = PolicyModel(config_for(16, "additive")).eval()
    joint = PolicyModel(config_for(16, "joint")).eval()
    shared = {k: v for k, v in add.state_dict().items()
              if not k.startswith("trunk.film_")}
    joint.load_state_dict({**joint.state_dict(), **shared})
    b = {k: v.expand(3, *v.shape[1:]) for k, v in _batch(1, 1).items()}
    ids = torch.tensor([[0, 0], [2, DEST_PED], [OBJ_NULL, 3]])
    with torch.no_grad():
        ca = add.encode(b["obs_t"], b["obs_tm1"], b["proprio"], ids)
        cj = joint.encode(b["obs_t"], b["obs_tm1"], b["proprio"], ids)
        ivec = add.instr_enc(ids)
        assert float(add.trunk.film_params(ivec).abs().max()) == 0.0
    assert torch.equal(ca["cond"], cj["cond"])
    assert torch.equal(ca["cond"][0], ca["cond"][1])
    assert not torch.equal(ca["head_cond"][0], ca["head_cond"][1])


def test_additive_is_a_sum_of_object_and_destination_terms():
    torch.manual_seed(0)
    m = PolicyModel(config_for(16, "additive")).eval()
    tr = m.trunk
    with torch.no_grad():
        tr.film_obj[2].weight.normal_(0, 0.1)
        tr.film_dest[2].weight.normal_(0, 0.1)
        a = m.instr_enc(torch.tensor([[0, DEST_PED]]))
        b = m.instr_enc(torch.tensor([[BLUE, DEST_PED]]))   # object only
        h = INSTR_EMB
        for v in (a, b):
            assert torch.allclose(tr.film_params(v),
                                  tr.film_obj(v[:, :h])
                                  + tr.film_dest(v[:, h:]))
        # changing only the object id leaves the destination term alone
        assert torch.equal(tr.film_dest(a[:, h:]), tr.film_dest(b[:, h:]))
        assert not torch.allclose(tr.film_obj(a[:, :h]),
                                  tr.film_obj(b[:, :h]))
        assert not torch.allclose(tr.film_params(a), tr.film_params(b))
        # and the modulation reaches the cond vector
        bb = _batch(1, 2)
        ca = m.encode(bb["obs_t"], bb["obs_tm1"], bb["proprio"],
                      torch.tensor([[0, DEST_PED]]))["cond"]
        cb = m.encode(bb["obs_t"], bb["obs_tm1"], bb["proprio"],
                      torch.tensor([[BLUE, DEST_PED]]))["cond"]
    assert not torch.allclose(ca, cb)


def test_film_config_roundtrip_and_old_dict_loads_joint():
    for mode in ("joint", "additive"):
        cfg = config_for(16, mode)
        d = config_to_dict(cfg)
        assert d["film"] == mode
        assert config_from_dict(d) == cfg
    old = {k: v for k, v in config_to_dict(config_for(16, "joint")).items()
           if k != "film"}
    assert config_from_dict(old).film == "joint"
    assert config_from_dict(old) == config_for(16, "joint")
    with pytest.raises(ValueError, match="film"):
        config_from_dict({**old, "film": "concat"})
    with pytest.raises(TypeError):              # otherwise still strict
        config_from_dict({**old, "film_mode": "joint"})


def test_checkpoint_policy_loads_both_modes_and_pre_switch_config(tmp_path):
    ids = np.array([OBJ_NULL, DEST_PED], dtype=np.int64)
    frame = np.zeros((OBS_PX, OBS_PX, 3), np.uint8)
    prop = np.array([32.0, 40.0, 0.0, 0.0], np.float32)
    for mode, drop in (("joint", False), ("additive", False),
                       ("joint", True)):
        torch.manual_seed(0)
        m = PolicyModel(config_for(16, mode))
        cfg = config_to_dict(m.cfg)
        if drop:                                # a pre-#29 checkpoint
            cfg = {k: v for k, v in cfg.items() if k != "film"}
        path = str(tmp_path / f"{mode}_{drop}.pt")
        torch.save({"arm": "dp", "config": cfg,
                    "model_state": m.state_dict(), "ema_state": None}, path)
        pol = CheckpointPolicy.from_file(path, "cpu", "x", ids)
        assert pol.model.cfg.film == mode
        a, _ = pol.act_pixels(frame, prop)
        assert a.shape == (3,) and np.isfinite(a).all()


# ------------------------------------------------------------- arm G

def _hand(xs, tile_xa, tile_xb, ped_x):
    return Scene4Spec(
        scene_id="hand", seed_path="hand",
        objects=(ObjectSpec("ball", 0, xs[0]), ObjectSpec("block", 2, xs[1])),
        tile_xa=tile_xa, tile_xb=tile_xb, tile_colors=(1, 3), ped_x=ped_x,
        eff_x0=32.0, eff_z0=36.0)


def test_resolution_rules_and_ties():
    s = _hand((20.0, 40.0), 30.0, 50.0, 10.0)
    # any object -> D: the nearer object, tie -> slot 0 (D keeps its slot)
    assert resolve_wildcard(s, "obj", 1, "tile_a") == (0, "tile_a")  # tie
    assert resolve_wildcard(s, "obj", 0, "tile_b") == (1, "tile_b")
    assert resolve_wildcard(s, "obj", 1, "ped") == (0, "ped")
    s2 = _hand((20.0, 35.0), 30.0, 50.0, 10.0)
    assert resolve_wildcard(s2, "obj", 0, "tile_a") == (1, "tile_a")
    # O -> any tile: the nearer tile centre, tie -> tile_a (O keeps its
    # slot; the drawn goal is ignored, the pedestal is never chosen)
    s3 = _hand((30.0, 50.0), 25.0, 35.0, 10.0)
    assert resolve_wildcard(s3, "dest", 0, "ped") == (0, "tile_a")    # tie
    assert resolve_wildcard(s3, "dest", 1, "tile_a") == (1, "tile_b")
    s4 = _hand((30.0, 50.0), 25.0, 33.0, 10.0)
    assert resolve_wildcard(s4, "dest", 0, "tile_a") == (0, "tile_b")
    with pytest.raises(ValueError, match="wildcard kind"):
        resolve_wildcard(s, "both", 0, "ped")
    t = bind_wildcard(s3, "dest", 0, "ped")
    assert (t.obj_slot, t.goal_slot, t.wild) == (0, "tile_a", "dest")
    assert t.scene_id == "hand__0_tile_a__anydest"
    # a TaskAnySpec whose slots are not the rule's resolution is refused
    with pytest.raises(ValueError, match="resolves to"):
        TaskAnySpec(**{**t.__dict__, "goal_slot": "tile_b"})
    with pytest.raises(ValueError, match="resolves to"):
        TaskAnySpec(**{**t.__dict__, "goal_slot": "ped"})


def test_wild_kind_is_its_own_stream():
    kinds = [wild_kind(f"{NS}/{i}") for i in range(200)]
    assert kinds == [wild_kind(f"{NS}/{i}") for i in range(200)]
    n = Counter(kinds)
    assert set(n) == {"obj", "dest"} and 70 <= n["obj"] <= 130


@pytest.fixture(scope="module")
def any_scenes():
    return demo_scenes("commanded_any", NS, 340, ["trained"], frozenset())


def test_commanded_any_deterministic(any_scenes):
    again = demo_scenes("commanded_any", NS, 340, ["trained"], frozenset())
    assert again[1] == any_scenes[1]
    assert [scene4_to_dict(t) for t in again[0]] == \
        [scene4_to_dict(t) for t in any_scenes[0]]


def test_commanded_any_skips_never_trained_resolutions(any_scenes):
    scenes, skipped = any_scenes
    last = int(scenes[-1].seed_path.rsplit("/", 1)[1])
    assert last >= 399                         # >= 400 indices scanned
    assert all(isinstance(t, TaskAnySpec) for t in scenes)
    assert not any(t.heldout for t in scenes)
    # recount the skips independently over the indices consumed
    from toy_wm.data.collect import allowed_instructions
    want, kinds_skipped = 0, Counter()
    for i in range(last + 1):
        base = generate_scene4(f"{NS}/{i}", C)
        allowed = allowed_instructions(base, ["trained"])
        t = bind_wildcard(base, wild_kind(base.seed_path),
                          *allowed[i % len(allowed)])
        if is_heldout(t.pair):
            want += 1
            kinds_skipped[(t.wild, t.band)] += 1
    assert skipped == {"no_allowed": 0, "infeasible": 0,
                       "heldout_resolved": want}
    assert len(scenes) + want == last + 1
    # the two cases the amendment names were met and skipped
    assert kinds_skipped[("obj", "blue-ped")] > 0
    assert kinds_skipped[("dest", "green-magenta")] > 0
    for t in scenes:
        oc = t.objects[t.obj_slot].color_idx
        dest = t.pair[1]
        assert not (t.wild == "obj" and t.goal_slot == "ped" and oc == BLUE)
        assert not (t.wild == "dest" and oc == GREEN and dest == MAGENTA)
        assert not (t.wild == "dest" and t.goal_slot == "ped")
    assert {t.wild for t in scenes} == {"obj", "dest"}


def test_commanded_any_ids_and_grounded_aux(any_scenes):
    for t in any_scenes[0]:
        d = scene4_to_dict(t)
        ids = instr_ids(d).tolist()
        oc = t.objects[t.obj_slot].color_idx
        dest = t.pair[1]
        assert ids == ([OBJ_NULL, dest] if t.wild == "obj"
                       else [oc, DEST_NULL])
        assert tuple(ids) != NULL_INSTR
        assert 0 <= ids[0] < N_OBJ_IDS and 0 <= ids[1] < N_DEST_IDS
        gx = {"tile_a": t.tile_xa, "tile_b": t.tile_xb,
              "ped": t.ped_x}[t.goal_slot]
        assert aux_targets_ground(d).tolist() == pytest.approx(
            [1.0, t.objects[t.obj_slot].x0 / 32.0 - 1.0, gx / 32.0 - 1.0])
        # the dict without `wild` is the plain concrete instruction
        plain = {k: v for k, v in d.items() if k != "wild"}
        assert instr_ids(plain).tolist() == [oc, dest]
    d = scene4_to_dict(any_scenes[0][0])
    with pytest.raises(ValueError, match="wildcard kind"):
        instr_ids({**d, "wild": "any"})


def test_commanded_any_base_scene_and_draw_match_commanded(any_scenes):
    scenes = any_scenes[0]
    last = int(scenes[-1].seed_path.rsplit("/", 1)[1])
    cmd, sk = demo_scenes("commanded", NS, last + 1, ["trained"],
                          frozenset())
    assert sk["no_allowed"] == 0               # index i <-> cmd[i]
    geo = ("seed_path", "objects", "tile_xa", "tile_xb", "tile_colors",
           "ped_x", "eff_x0", "eff_z0")
    for t in scenes:
        c = cmd[int(t.seed_path.rsplit("/", 1)[1])]
        assert all(getattr(t, k) == getattr(c, k) for k in geo)
        if t.wild == "obj":
            assert t.goal_slot == c.goal_slot
        else:
            assert t.obj_slot == c.obj_slot


def test_wildcard_scene_dict_roundtrip_and_hash():
    base = generate_scene4(f"{NS}/0", C)
    t = bind_wildcard(base, "obj", 1, "ped")
    d = scene4_to_dict(t)
    assert d["wild"] == "obj" and d["band"] == t.band
    assert scene4_from_dict(d) == t and any_scene_from_dict(d) == t
    assert scene_dict_of(scene4_from_dict(d)) == d
    concrete = bind_instruction(base, t.obj_slot, t.goal_slot)
    assert "wild" not in scene4_to_dict(concrete)
    assert scene4_hash(t) != scene4_hash(concrete)
    with pytest.raises(ValueError, match="wildcard kind"):
        scene4_from_dict({**d, "wild": "any"})
    with pytest.raises(ValueError, match="resolves to"):
        scene4_from_dict({**d, "obj_slot": 1 - d["obj_slot"],
                          "band": d["band"]})
    with pytest.raises(ValueError, match="one bound instruction"):
        scene4_from_dict({**d, "pairs": [[0, "ped"], [1, "tile_a"]]})


def test_check_bands_commanded_any():
    check_bands("commanded_any", ["trained"])
    for bad in (["all"], ["heldout"], ["red-cyan"]):
        with pytest.raises(ValueError, match="trained only"):
            check_bands("commanded_any", bad)


def test_language_layer_refuses_wildcards():
    from toy_wm.lang.data import own_candidates
    from toy_wm.lang.loop import true_pairs
    base = generate_scene4(f"{NS}/1", C)
    t = bind_wildcard(base, "dest", 0, "ped")
    with pytest.raises(ValueError, match="wildcard"):
        own_candidates(scene4_to_dict(t))
    with pytest.raises(ValueError, match="wildcard"):
        true_pairs(t)
    c = bind_instruction(base, t.obj_slot, t.goal_slot)
    assert own_candidates(scene4_to_dict(c)) == own_candidates(
        {k: v for k, v in scene4_to_dict(t).items() if k != "wild"})
    assert len(true_pairs(c)) == 1


@pytest.fixture(scope="module")
def any_corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("any_corpus"))
    idx = run_collection("demos", "", 6, "test/bind_any_corpus",
                         ["trained"], "teacher:auto4_v2", 0.0, out, "",
                         "commanded_any", None, None, None)
    return out, idx


def test_commanded_any_collect_smoke(any_corpus):
    out, idx = any_corpus
    assert idx["counts"]["total"] == 6
    sk = idx["counts"]["skipped_indices"]
    assert set(sk) == {"no_allowed", "infeasible", "heldout_resolved"}
    assert sum(idx["counts"]["wild"].values()) == 6
    for r in idx["episodes"]:
        _, meta = read_episode(os.path.join(out, f"{r['episode_id']}.npz"))
        sc = meta["scene"]
        assert sc["wild"] == r["wild"] and not r["heldout"]
        assert meta["task_family"] == "commanded_any_v1"
        assert scene4_from_dict(sc).scene_id == sc["scene_id"]
        ids = instr_ids(sc)
        assert (ids[0] == OBJ_NULL) if r["wild"] == "obj" \
            else (ids[1] == DEST_NULL)
    train_ds, val_ds, _ = load_corpus([("any", out)], 16, 1, "cpu")
    got = {tuple(v) for v in train_ds.instr.tolist()} | \
        {tuple(v) for v in val_ds.instr.tolist()}
    assert any(OBJ_NULL in v or DEST_NULL in v for v in got)
    assert NULL_INSTR not in got


def test_mixed_corpus_training_smoke_additive(any_corpus, tmp_path,
                                              monkeypatch):
    from toy_wm.train import train as train_mod
    monkeypatch.setattr(train_mod, "eval_model_bundle",
                        lambda *args: {"suite": "stub", "successes": 0,
                                       "n": 0})
    concrete = str(tmp_path / "concrete")
    run_collection("demos", "", 3, "test/bind_concrete", ["trained"],
                   "teacher:auto4_v2", 0.0, concrete, "", "commanded",
                   None, None, None)
    out = str(tmp_path / "t")
    argv = ["train.py", "--demos", f"instr:{concrete},any:{any_corpus[0]}",
            "--steps", "20", "--batch", "4", "--seed", "0", "--lr", "1e-4",
            "--device", "cpu", "--out", out, "--dev-suite",
            os.path.join(REPO, "suites", "suite_f5_dev_small_v1.json"),
            "--val-episodes", "1", "--warmup", "5", "--horizon", "16",
            "--film", "additive"]
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()
    path = os.path.join(out, "ckpt_000020.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["config"]["film"] == "additive"
    assert set(ck["corpus_report"]["per_family"]) == {"instr", "any"}
    rows = [json.loads(ln) for ln in open(os.path.join(out, "log.jsonl"))]
    assert rows[0]["run"]["config"]["film"] == "additive"
    assert np.isfinite([r for r in rows if "train_loss" in r][-1]
                       ["train_loss"])
    pol = CheckpointPolicy.from_file(
        path, "cpu", "x", np.array([OBJ_NULL, DEST_PED], dtype=np.int64))
    assert pol.model.cfg.film == "additive"
