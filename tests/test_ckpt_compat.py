"""Checkpoint compatibility across the 2026-11-10 dead-code cleanup.

Golden values in fixtures/ckpt_compat.json were recorded with the
PRE-cleanup code (commit 13b0256). The live checkpoints (R3 united_nt =
R6/R7 base, R6 RL a2/tf2_carry, R4.5 F4 marker t3_ssm_aux) must load
strictly and act bit-identically: dp cond vector, DDIM-10 / DDPM-100 draws
on a pinned generator, CheckpointPolicy replan, and the RL acting rule
(base draws, act_batch choice and Q, RLPolicy replan). Legacy config
fields of deleted features load only at their inert values.
Skipped when runs/ is absent."""

import hashlib
import json
import os

import numpy as np
import pytest
import torch

from toy_wm.train.model import (PolicyModel, config_from_dict, config_for,
                                config_to_dict)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GOLD = os.path.join(HERE, "fixtures", "ckpt_compat.json")
BASES = {f"united_nt_s{i}": f"runs/r3/united_nt_s{i}/ckpt_060000.pt"
         for i in range(3)}
BASES["t3_ssm_aux_s0"] = "runs/r45/t3_ssm_aux_s0/ckpt_060000.pt"
RLS = {"a2_s0": "runs/r6/p1/a2_s0/ckpt_final.pt",
       "a2_s1": "runs/r6/p1/a2_s1/ckpt_final.pt",
       "a2_s2": "runs/r6/p1/a2_s2/ckpt_final.pt",
       "tf2_carry_s2": "runs/r6/p2/tf2_carry_s2/ckpt_final.pt"}


def _p(rel):
    return os.path.join(ROOT, rel)


def _need(*rels):
    missing = [r for r in rels if not os.path.exists(_p(r))]
    if missing:
        pytest.skip(f"needs runs/ checkpoints: {missing}")


def sha(t):
    return hashlib.sha256(np.ascontiguousarray(
        t.detach().cpu().numpy()).tobytes()).hexdigest()


def _gold():
    with open(GOLD) as f:
        return json.load(f)


def _frames(scene):
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.world import World
    w = World(scene, CONSTANTS)
    f0 = w.render_obs()
    w.step(np.array([0.6, -0.4, 0.0], np.float32))
    return f0, w.render_obs(), w.proprio()


def _f2_scene():
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.scenes2 import generate_scene2
    return generate_scene2("suite/r2_heldout_color_v1/A/0", "A", CONSTANTS)


def _f4_scene():
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.scenes4 import bind_instruction, generate_scene4
    return bind_instruction(generate_scene4("suite/f4_heldout_v1/3", CONSTANTS),
                            1, "ped", True)


def _dp_values(rel, scene, with_aux):
    from toy_wm.train.dataset import norm_pixels, norm_proprio
    from toy_wm.train.policy import CheckpointPolicy
    f0, f1, prop = _frames(scene)
    ck = torch.load(_p(rel), map_location="cpu", weights_only=False)
    m = PolicyModel(config_from_dict(ck["config"]))
    m.load_state_dict(ck["ema_state"])            # strict
    m.eval()
    with torch.no_grad():
        cond = m.trunk(norm_pixels(torch.from_numpy(f1[None])),
                       norm_pixels(torch.from_numpy(f0[None])),
                       norm_proprio(torch.from_numpy(prop[None])))["cond"]
        out = {"cond": sha(cond),
               "ddim10": sha(m.head.sample_ddim(
                   cond, torch.Generator().manual_seed(7), 10)),
               "ddpm100": sha(m.head.sample(
                   cond, torch.Generator().manual_seed(7)))}
        if with_aux:
            out["aux"] = sha(m.aux_head(cond))
    pol = CheckpointPolicy.from_file(_p(rel), "cpu", scene.seed_path,
                                     "ddim10", "")
    pol.prev_frame = f0
    pol._replan(f1, prop)
    out["policy_ddim10_buffer"] = sha(torch.from_numpy(np.stack(pol.buffer)))
    return out


def test_united_nt_s1_bit_identical():
    _need(BASES["united_nt_s1"])
    got = _dp_values(BASES["united_nt_s1"], _f2_scene(), False)
    assert got == _gold()["united_nt_s1"]


def test_f4_marker_t3_ssm_aux_bit_identical():
    _need(BASES["t3_ssm_aux_s0"])
    got = _dp_values(BASES["t3_ssm_aux_s0"], _f4_scene(), True)
    assert got == _gold()["t3_ssm_aux_s0"]


@pytest.mark.parametrize("name", ["a2_s1", "tf2_carry_s2"])
def test_rl_acting_bit_identical(name):
    _need(RLS[name])
    from toy_wm.rl.act import act_batch
    from toy_wm.rl.base import draw_prefix
    from toy_wm.rl.policy import RLPolicy
    scene = _f2_scene()
    f0, f1, prop = _frames(scene)
    pol = RLPolicy.from_file(_p(RLS[name]), "cpu", scene.seed_path, "",
                              None)
    pol.prev_frame = f0
    pol._replan(f1, prop)
    draws = pol.base.draws(f1[None], f0[None], prop[None],
                           [draw_prefix("eval", scene.seed_path, 0)])
    chosen, idx, q, nc = act_batch(pol.agent, f1[None], f0[None], prop[None],
                                   draws, "eval", [scene.seed_path], [0],
                                   False, "cpu", 1.0)
    got = {"draws": sha(draws), "chosen": sha(chosen), "idx": int(idx[0]),
           "q": float(q[0]), "q_sha": sha(q), "n_cand": int(nc),
           "policy_buffer": sha(torch.from_numpy(np.stack(pol.buffer))),
           "policy_last_q": pol.last_q}
    assert got == _gold()[name]


def test_all_live_checkpoints_load_strict():
    _need(*BASES.values(), *RLS.values())
    from toy_wm.rl.base import model_from_state
    for rel in BASES.values():
        ck = torch.load(_p(rel), map_location="cpu", weights_only=False)
        for key in ("model_state", "ema_state"):
            PolicyModel(config_from_dict(ck["config"])).load_state_dict(
                ck[key], strict=True)
    for rel in RLS.values():
        ck = torch.load(_p(rel), map_location="cpu", weights_only=False)
        model_from_state(ck["base"]["config"], ck["base"]["state"], "cpu")


LEGACY = {"arm": "dp", "stage_token": False, "stage_dropout": 0.3,
          "task_token": False, "channel": "none", "channel_dropout": 0.0,
          "trunk": "ssm_aux", "horizon": 16, "act_dim": 3, "num_kp": 32,
          "cond_dim": 128, "dp_steps": 100, "dp_kernel": 5,
          "dp_time_dim": 64, "act_d_model": 128, "act_nhead": 4,
          "act_layers": 2, "act_ffn": 256, "act_latent": 32, "act_kl": 10.0,
          "l1_hidden": 512}


def test_legacy_config_inert_fields_accepted_and_dropped():
    assert config_from_dict(LEGACY) == config_for("dp", 16, "ssm_aux")
    old = {k: v for k, v in LEGACY.items() if k not in
           ("channel", "channel_dropout", "trunk")}       # pre-R4 form
    assert config_from_dict(old) == config_for("dp", 16, "ssm")
    new = config_to_dict(config_for("dp", 16, "ssm"))
    assert config_from_dict(new) == config_for("dp", 16, "ssm")


@pytest.mark.parametrize("field,value", [
    ("arm", "l1"), ("arm", "act"), ("task_token", True),
    ("stage_token", True), ("channel", "flat"), ("channel", "comp"),
    ("channel", "tape"), ("trunk", "ssm_feat")])
def test_legacy_config_live_feature_refused(field, value):
    with pytest.raises(ValueError, match=f"removed feature {field}.*13b0256"):
        config_from_dict({**LEGACY, field: value})


def test_ssm_aux_base_rl_encoder_and_draws():
    """R7: an ssm_aux dp base (t3_ssm_aux_s0, the B*/B*4 trunk form) is a
    legal RL base. The critic encoders start as copies of model.trunk
    ONLY (the aux head is never part of the critic), and BaseProposer's
    draws equal CheckpointPolicy's ddim10 chunk on the same pinned noise
    (prefix p, draw 0 <-> CheckpointPolicy noise path f"{p}/0")."""
    _need(BASES["t3_ssm_aux_s0"])
    from toy_wm.rl.base import BaseProposer, load_base_model
    from toy_wm.rl.trainer import build_agent
    from toy_wm.train.policy import CheckpointPolicy
    rel = BASES["t3_ssm_aux_s0"]
    model, cfg_d, state = load_base_model(_p(rel), "cpu")
    assert cfg_d["trunk"] == "ssm_aux" and model.aux_head is not None
    agent = build_agent({"num_kp": cfg_d["num_kp"],
                         "cond_dim": cfg_d["cond_dim"], "n_heads": 2,
                         "hidden": 16, "layers": 2, "beta": 0.1,
                         "alpha0": 0.01}, "cpu")
    agent.init_encoder_from_base(model.trunk)
    trunk = model.trunk.state_dict()
    for enc in (agent.critic.encoder, agent.critic_target.encoder):
        sd = enc.state_dict()
        assert sd.keys() == trunk.keys()
        assert all(torch.equal(sd[k], trunk[k]) for k in sd)
    assert not any("aux" in k for k in agent.state_dict())
    scene = _f4_scene()
    f0, f1, prop = _frames(scene)
    salt = "rlchk"
    d = BaseProposer(model, "cpu", 1).draws(
        f1[None], f0[None], prop[None], [f"sample/{salt}/{scene.seed_path}"])
    pol = CheckpointPolicy.from_file(_p(rel), "cpu", scene.seed_path,
                                     "ddim10", salt)
    pol.prev_frame = f0
    pol._replan(f1, prop)
    assert torch.equal(d[0, 0], torch.from_numpy(np.stack(pol.buffer)))
