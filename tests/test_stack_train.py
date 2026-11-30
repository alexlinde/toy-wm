"""Stacking, trainer side: destination id 5 (stack), per-frame base-x
labels, the legal-instruction sampler's table, and grow_dest_emb."""

import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import grow_dest_emb  # noqa: E402
from toy_wm.train.dataset import (ALT_INSTRUCTIONS, DEST_NULL,  # noqa: E402
                                  N_DEST_IDS, alt_instr_tables,
                                  aux_targets_ground, frame_object_labels,
                                  instr_ids, stack_legal_dict)
from toy_wm.train.model import (PolicyModel,  # noqa: E402
                                config_for)
from toy_wm.train.policy import CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS as C  # noqa: E402
from toy_wm.world.scenes4 import (DEST_OBJ, DEST_PED, bind_instruction,  # noqa: E402
                                  generate_scene4, scene4_to_dict,
                                  stack_legal)


def _stack_scene(prefix: str):
    """(scene, obj_slot) with a legal stack instruction, and one scene
    whose other object is a ball for obj_slot."""
    for i in range(200):
        sc = generate_scene4(f"{prefix}/{i}", C)
        for o in (0, 1):
            if stack_legal(sc, o):
                return sc, o
    raise AssertionError("no stack scene")


def _ball_base_scene():
    for i in range(200):
        sc = generate_scene4(f"test/ball/{i}", C)
        for o in (0, 1):
            if not stack_legal(sc, o):
                return sc, o
    raise AssertionError("no ball-base scene")


def test_ids_and_nulls():
    assert (DEST_OBJ, DEST_PED) == (5, 4)
    assert DEST_NULL == 6 and N_DEST_IDS == 7
    sc, o = _stack_scene("test/st")
    d = scene4_to_dict(bind_instruction(sc, o, "obj"))
    ids = instr_ids(d)
    assert ids.tolist() == [sc.objects[o].color_idx, DEST_OBJ]


def test_illegal_stack_refused_and_legality_matches_core():
    sc, o = _ball_base_scene()
    assert not stack_legal(sc, o)
    with pytest.raises(ValueError):
        bind_instruction(sc, o, "obj")
    d = {**scene4_to_dict(bind_instruction(sc, o, "ped")), "goal_slot": "obj"}
    with pytest.raises(ValueError, match="illegal stack"):
        instr_ids(d)
    with pytest.raises(ValueError, match="illegal stack"):
        aux_targets_ground(d)
    for i in range(40):
        s = generate_scene4(f"test/leg/{i}", C)
        dd = scene4_to_dict(bind_instruction(s, 0, "ped"))
        for k in (0, 1):
            assert stack_legal_dict(dd, k) == stack_legal(s, k)


def test_ground_target_of_a_stack_is_the_base_and_follows_it():
    sc, o = _stack_scene("test/st")
    d = scene4_to_dict(bind_instruction(sc, o, "obj"))
    g = aux_targets_ground(d)
    assert g[1] == pytest.approx(d["objects"][o]["x0"] / 32.0 - 1.0)
    assert g[2] == pytest.approx(d["objects"][1 - o]["x0"] / 32.0 - 1.0)
    T = 4
    x = np.zeros((T, 2), dtype=np.float32)
    x[:, o] = np.linspace(5.0, 9.0, T)
    x[:, 1 - o] = np.linspace(30.0, 20.0, T)       # the base moves
    _, ag, _, alg, legal = frame_object_labels(d, x)
    xn = x / 32.0 - 1.0
    assert np.array_equal(ag[:, 2], xn[:, 1 - o])
    assert np.array_equal(ag[:, 1], xn[:, o])
    k = ALT_INSTRUCTIONS.index((o, "obj"))
    assert legal[k]
    assert np.array_equal(alg[:, k, 2], xn[:, 1 - o])
    # a placement instruction's destination x does not move
    kp = ALT_INSTRUCTIONS.index((o, "ped"))
    assert np.all(alg[:, kp, 2] == alg[0, kp, 2])


def test_alt_table_marks_ball_base_illegal():
    sc, o = _ball_base_scene()
    d = scene4_to_dict(bind_instruction(sc, o, "ped"))
    ids, gr, legal = alt_instr_tables(d)
    k = ALT_INSTRUCTIONS.index((o, "obj"))
    assert not legal[k] and tuple(ids[k]) == (4, DEST_NULL)
    assert legal[:6].all()


# ------------------------------------------------------------- grow script

def _old_ckpt(tmp_path):
    cfg = config_for(16)
    from toy_wm.train.model import config_to_dict
    m = PolicyModel(cfg)
    sd = m.state_dict()
    k = "instr_enc.dest_emb.weight"
    g = torch.Generator().manual_seed(1)
    sd[k] = torch.randn(7, 32, generator=g)[:6].clone()
    ema = {n: (v + 0.01).clone() for n, v in sd.items()}
    ema[k] = torch.randn(6, 32, generator=g)
    ck = {"arm": "x", "config": config_to_dict(cfg), "model_state": sd,
          "ema_state": ema, "step": 7}
    path = str(tmp_path / "old.pt")
    torch.save(ck, path)
    return path, ck


def test_grow_table_layout_and_refusals():
    w = torch.arange(6 * 3, dtype=torch.float32).reshape(6, 3)
    g = grow_dest_emb.grow_table(w)
    assert g.shape == (7, 3)
    assert torch.equal(g[:5], w[:5])
    assert torch.equal(g[5], w[4]) and torch.equal(g[6], w[5])
    for bad in (torch.zeros(5, 3), torch.zeros(7, 3), torch.zeros(6)):
        with pytest.raises(ValueError):
            grow_dest_emb.grow_table(bad)


def test_grown_checkpoint_loads_and_acts_identically(tmp_path):
    src, ck = _old_ckpt(tmp_path)
    out = grow_dest_emb.grow_checkpoint(ck, src,
                                        grow_dest_emb.sha256_file(src))
    assert out["grown_from"]["sha256"] == grow_dest_emb.sha256_file(src)
    with pytest.raises(ValueError, match="already grown"):
        grow_dest_emb.grow_checkpoint(out, src, "x")
    dst = str(tmp_path / "new.pt")
    torch.save(out, dst)
    k = "instr_enc.dest_emb.weight"
    for sk in ("model_state", "ema_state"):
        assert out[sk][k].shape == (7, 32)
        assert torch.equal(out[sk][k][5], ck[sk][k][4])
    # train.py --init-ckpt path: this tree's model loads it strictly
    m = PolicyModel(config_for(16))
    init = torch.load(dst, map_location="cpu", weights_only=False)
    m.load_state_dict(init["model_state"])
    m.load_state_dict(init["ema_state"])
    assert init["grown_from"]["step"] == 7
    # ckpt: policy path (from_file reads ema_state)
    sc = generate_scene4("test/old/0", C)
    ids = instr_ids(scene4_to_dict(bind_instruction(sc, 0, "ped")))
    pol = CheckpointPolicy.from_file(dst, "cpu", "test/g", ids)
    assert pol.model.instr_enc.dest_emb.weight.shape == (7, 32)
    assert torch.equal(pol.model.instr_enc.dest_emb.weight[5],
                       ck["ema_state"][k][4])


def test_old_instruction_chunks_bit_identical_to_original(tmp_path):
    """The contract of the grow: a 6-row model and its grown 7-row twin
    produce identical chunks for every old instruction."""
    torch.manual_seed(3)
    cfg = config_for(16)
    new = PolicyModel(cfg)                       # 7 rows (this tree)
    sd = new.state_dict()
    k = "instr_enc.dest_emb.weight"
    # reconstruct the 6-row "old" state from the grown one: rows 0-4, NULL
    old_tab = torch.cat([sd[k][:5], sd[k][6:7]])
    grown = grow_dest_emb.grow_table(old_tab)
    # grown rows reproduce every old id's row; the NULL id moved 5 -> 6
    assert torch.equal(grown[:5], sd[k][:5]) and torch.equal(grown[6], sd[k][6])
    sd2 = dict(sd)
    sd2[k] = grown
    other = PolicyModel(cfg)
    other.load_state_dict(sd2)
    new.eval(), other.eval()
    sc = generate_scene4("test/old/1", C)
    frame = torch.rand(1, 3, 128, 128)
    prop = torch.zeros(1, 4)
    for o in (0, 1):
        for g in ("tile_a", "tile_b", "ped"):
            ids = torch.from_numpy(
                instr_ids(scene4_to_dict(bind_instruction(sc, o, g))))[None]
            c1 = new.sample_chunk(frame, frame, prop, ids,
                                  torch.Generator().manual_seed(5))
            c2 = other.sample_chunk(frame, frame, prop, ids,
                                    torch.Generator().manual_seed(5))
            assert torch.equal(c1, c2)
