"""Web export, world v2 / R3 (design §8): the united multi-task
policies only — v1/R2 models deleted per user directive 2026-08-21.

  web/public/model/l1.onnx        single graph (obs2+proprio+task -> chunk)
  web/public/model/dp_cond.onnx   obs2+proprio+task -> cond [1,144]
  web/public/model/dp_eps.onnx    (x [1,3,16], t [1] i64, cond) -> eps
  web/public/model/manifest.json  arms, tasks, task ids, heldout scores,
                                  DDPM schedule for the TS sampling loop
  web/fixtures/*                  golden fixtures (rng/scenes/scenes2/
                                  scenes3/frames* + per-arm policy_io).
                                  Physics parity is gated separately by
                                  fixtures/engine_goldens.json (bit-exact);
                                  the old tolerance trajectories are gone
                                  with pymunk.

Torch<->onnxruntime parity gates: full-chunk (l1) and eps (dp). The dp
browser sampler uses its own noise stream (non-contract): eps parity is
the gate, not full-chunk parity.

R6 (outcome-reward RL, research/2026-11-07_r6_design.md) adds:
  r6_base{,_tf2}_cond.onnx / _eps.onnx   frozen token-free base dp; the
                                  eps graph has a DYNAMIC batch axis (the
                                  RL arm decodes N=32 draws per call)
  r6_rl{,_tf2}_score.onnx         (obs_t, obs_tm1, proprio, draws [N,8,3])
                                  -> (edited [N,8,3] = clip(draw + beta *
                                  tanh(mu)), q [n_heads, 2N] = the critic
                                  TARGET ensemble on exec_window of
                                  base ∪ edited). The browser does only the
                                  head-pair choice, min-2, argmax, execute.
  fixtures/policy_io_r6.json      eps (batched) + rl_score goldens
  fixtures/scenes6.json, frames6.json   TF1/TF2 generation + t=0 raster
  fixtures/tf_episodes.json       lab TF episodes (recorded RL actions)
                                  replayed: engine checkpoints, per-step
                                  tracker hold counts, mid-episode frames
Gates: batched-eps parity; draw parity (ORT eps + the numpy twin of the
TS batched DDIM loop vs BaseProposer.draws on the pinned noise); full
rl_score output parity; and a SEMANTICS gate — on the same draws and
head pair, argmax over the ORT outputs must pick the same candidate (and
Q) as toy_wm/rl/act.py act_batch. The browser's draw noise and head-pair
choice are non-contract (its own RNG), as for dp.
"""

import argparse
import base64
import hashlib
import json
import math
import os

import numpy as np
import torch

from toy_wm.data.rollout import rollout
from toy_wm.eval.truth import make_tracker
from toy_wm.rl.act import act_batch, redq_path
from toy_wm.rl.base import (N_DDIM, BaseProposer, draw_noise, draw_prefix,
                            model_from_state)
from toy_wm.rl.nets import WIN, candidates, exec_window, head_pair_from_path
from toy_wm.rl.policy import eval_tag
from toy_wm.rl.trainer import CKPT_KIND, build_agent
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import PushTeacher
from toy_wm.teachers.push2 import Push2Teacher
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.util import git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH
from toy_wm.world.rng import SceneRandom, seed_from_path
from toy_wm.world.scenes import BANDS, generate_scene, scene_to_dict
from toy_wm.world.scenes2 import BANDS2, generate_scene2, scene2_to_dict
from toy_wm.world.scenes3 import BANDS3, generate_scene3, scene3_to_dict
from toy_wm.world.scenes4 import (INSTRUCTIONS4, bind_instruction,
                                  generate_scene4, scene4_to_dict)
from toy_wm.world.scenes6 import (BAND6, generate_scene6, scene6_hash,
                                  scene6_to_dict)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_IDS = {"push": 0, "push_push": 1, "pick_place": 2}


class Erf32GELU(torch.nn.Module):
    """Exact GELU with explicit float32 tensors (the tracer's aten::gelu
    decomposition emits a float64 Erf path onnxruntime lacks)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("inv_sqrt2",
                             torch.tensor(0.7071067811865476,
                                          dtype=torch.float32))
        self.register_buffer("c_half", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("c_one", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x):
        return x * self.c_half * (self.c_one + torch.erf(x * self.inv_sqrt2))


def swap_gelu(module: torch.nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, torch.nn.GELU):
            setattr(module, name, Erf32GELU())
        else:
            swap_gelu(child)


class CondNet(torch.nn.Module):
    """Raw obs/proprio/task -> conditioning vector (incl. task embedding),
    normalization inside — mirrors PolicyModel._cond at eval."""

    def __init__(self, model: PolicyModel):
        super().__init__()
        self.model = model
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def cond(self, obs_t, obs_tm1, proprio, task):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        feats = self.model.trunk(pt, ptm1, prop)
        return self.model._cond(feats, None, task, None, None, False)


class FullPolicy(CondNet):
    """l1: one graph to the action chunk."""

    def forward(self, obs_t, obs_tm1, proprio, task):
        return self.model.head._forward(
            self.cond(obs_t, obs_tm1, proprio, task)).clamp(-1, 1)


class DPCond(CondNet):
    def forward(self, obs_t, obs_tm1, proprio, task):
        return self.cond(obs_t, obs_tm1, proprio, task)


class DPCondPlain(CondNet):
    """No-token models (R4.5 marker trunks): obs/proprio only."""

    def forward(self, obs_t, obs_tm1, proprio):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        feats = self.model.trunk(pt, ptm1, prop)
        return self.model._cond(feats, None, None, None, None, False)


class DPEps(torch.nn.Module):
    def __init__(self, model: PolicyModel):
        super().__init__()
        self.net = model.head.net

    def forward(self, x, t, cond):
        return self.net(x, t, cond)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def load_model(ckpt_path: str) -> tuple:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PolicyModel(config_from_dict(ckpt["config"]))
    state = ckpt["ema_state"] if ckpt.get("ema_state") is not None \
        else ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    swap_gelu(model)
    return model, ckpt


def sample_policy_inputs():
    """Two mid-rollout rows per family, tagged with the family task id."""
    out = []
    fams = [
        ("push", BANDS, generate_scene, lambda s: PushTeacher(CONSTANTS)),
        ("push_push", BANDS2, generate_scene2,
         lambda s: Push2Teacher(CONSTANTS, "color", s.seed_path)),
        ("pick_place", BANDS3, generate_scene3,
         lambda s: PickPlaceTeacher(CONSTANTS, CONSTANTS.ground_z + CONSTANTS.ped_height)),
    ]
    for fam, bands, gen, mk in fams:
        for i in range(2):
            band = sorted(bands)[i % 3]
            s = gen(f"webio3/{fam}/{band}/{i}", band, CONSTANTS)
            res = rollout(s, mk(s), CONSTANTS, 0.0, s.seed_path, True)
            t = min(5 + 23 * (i + 1), res.T - 1)
            out.append((res.obs[t], res.obs[max(t - 1, 0)], res.proprio[t],
                        TASK_IDS[fam]))
    return out


def feeds_for(ex_row):
    obs_t, obs_tm1, prop, task = ex_row
    return {"obs_t": obs_t[None].astype(np.float32),
            "obs_tm1": obs_tm1[None].astype(np.float32),
            "proprio": prop[None].astype(np.float32),
            "task": np.array([task], dtype=np.int64)}


def torch_feeds(f):
    return (torch.from_numpy(f["obs_t"]), torch.from_numpy(f["obs_tm1"]),
            torch.from_numpy(f["proprio"]), torch.from_numpy(f["task"]))


def export_full(model, out_path: str, ex) -> list:
    import onnxruntime as ort
    web = FullPolicy(model).eval()
    f0 = feeds_for(ex[0])
    torch.onnx.export(web, torch_feeds(f0), out_path,
                      input_names=["obs_t", "obs_tm1", "proprio", "task"],
                      output_names=["chunk"], opset_version=17, dynamo=False)
    sess = ort.InferenceSession(out_path)
    rows, max_d = [], 0.0
    for row in ex:
        f = feeds_for(row)
        y = sess.run(["chunk"], f)[0]
        with torch.no_grad():
            y_t = web(*torch_feeds(f)).numpy()
        max_d = max(max_d, float(np.abs(y - y_t).max()))
        rows.append({"obs_t_b64": b64(row[0]), "obs_tm1_b64": b64(row[1]),
                     "proprio": row[2].tolist(), "task": row[3],
                     "chunk": y[0].tolist()})
    if max_d >= 1e-4:
        raise SystemExit(f"PARITY FAIL {out_path}: {max_d}")
    print(f"{os.path.basename(out_path)} parity ok ({max_d:.2e})")
    return rows


def export_dp(model, out_dir: str, ex, prefix: str) -> tuple:
    import onnxruntime as ort
    cond_net = DPCond(model).eval()
    eps_net = DPEps(model).eval()
    cond_path = os.path.join(out_dir, f"{prefix}_cond.onnx")
    eps_path = os.path.join(out_dir, f"{prefix}_eps.onnx")
    f0 = feeds_for(ex[0])
    torch.onnx.export(cond_net, torch_feeds(f0), cond_path,
                      input_names=["obs_t", "obs_tm1", "proprio", "task"],
                      output_names=["cond"], opset_version=17, dynamo=False)
    with torch.no_grad():
        cond_dim = cond_net(*torch_feeds(f0)).shape[-1]
    x0 = torch.zeros(1, 3, model.cfg.horizon)
    t0 = torch.tensor([50], dtype=torch.long)
    c0 = torch.zeros(1, cond_dim)
    torch.onnx.export(eps_net, (x0, t0, c0), eps_path,
                      input_names=["x", "t", "cond"], output_names=["eps"],
                      opset_version=17, dynamo=False)
    sc, se = ort.InferenceSession(cond_path), ort.InferenceSession(eps_path)
    rows, max_d = [], 0.0
    rng = np.random.default_rng(7)
    for row in ex:
        f = feeds_for(row)
        cond = sc.run(["cond"], f)[0]
        x = rng.standard_normal((1, 3, model.cfg.horizon)).astype(np.float32)
        eps = None
        for k in (99, 50, 3):
            eps = se.run(["eps"], {"x": x, "t": np.array([k], dtype=np.int64),
                                   "cond": cond})[0]
            with torch.no_grad():
                e_t = eps_net(torch.from_numpy(x),
                              torch.tensor([k], dtype=torch.long),
                              torch.from_numpy(cond)).numpy()
            max_d = max(max_d, float(np.abs(eps - e_t).max()))
        rows.append({"obs_t_b64": b64(row[0]), "obs_tm1_b64": b64(row[1]),
                     "proprio": row[2].tolist(), "task": row[3],
                     "cond": cond[0].tolist(),
                     "x_b64": b64(x), "k": 3, "eps": eps[0].tolist()})
    if max_d >= 1e-4:
        raise SystemExit(f"PARITY FAIL dp: {max_d}")
    print(f"{prefix}_cond+{prefix}_eps parity ok ({max_d:.2e})")
    head = model.head
    schedule = {
        "n_steps": head.n_steps,
        "betas": [float(v) for v in head.betas],
        "alphas": [float(v) for v in head.alphas],
        "abar": [float(v) for v in head.abar],
        "abar_prev": [float(v) for v in head.abar_prev],
    }
    return rows, schedule


def fixtures_static(out_dir: str) -> None:
    golden = {}
    for seed in (0, 54, 123456789):
        r = SceneRandom(seed)
        golden[str(seed)] = [r.next_u32() for _ in range(8)]
    paths = ["suite/dev_v1/A/0", "web/1234/B/0", "demos/r1/v1/C/7"]
    with open(os.path.join(out_dir, "rng.json"), "w") as f:
        json.dump({"u32": golden,
                   "seed64": {p: str(seed_from_path(p)) for p in paths}}, f,
                  indent=1)
    scenes, frames = [], []
    i = 0
    for band in sorted(BANDS):
        for k in range(7):
            sp = f"webfix/{band}/{k}"
            s = generate_scene(sp, band, CONSTANTS)
            scenes.append({"seed_path": sp, "band": band,
                           "scene": scene_to_dict(s)})
            if i % 4 == 0:
                frames.append({"seed_path": sp,
                               "obs_b64": b64(World(s, CONSTANTS).render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump(frames, f, indent=1)


def fixtures_r2(out_dir: str) -> None:
    scenes, frames = [], []
    i = 0
    for band in sorted(BANDS2):
        for k in range(5):
            sp = f"webfix2/{band}/{k}"
            sc = generate_scene2(sp, band, CONSTANTS)
            scenes.append({"seed_path": sp, "band": band,
                           "scene": scene2_to_dict(sc)})
            if i % 3 == 0:
                frames.append({"seed_path": sp,
                               "obs_b64": b64(World(sc, CONSTANTS).render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes2.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames2.json"), "w") as f:
        json.dump(frames, f, indent=1)


def fixtures_r3(out_dir: str) -> None:
    """scenes3 generation contract + pedestal-render byte-exact frames."""
    scenes, frames = [], []
    i = 0
    for band in sorted(BANDS3):
        for k in range(5):
            sp = f"webfix3/{band}/{k}"
            sc = generate_scene3(sp, band, CONSTANTS)
            scenes.append({"seed_path": sp, "band": band,
                           "scene": scene3_to_dict(sc)})
            if i % 3 == 0:
                frames.append({"seed_path": sp,
                               "obs_b64": b64(World(sc, CONSTANTS).render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes3.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames3.json"), "w") as f:
        json.dump(frames, f, indent=1)


def sample_policy_inputs_f4(n: int):
    """Mid-rollout rows from F4 marker teacher episodes (no task)."""
    from toy_wm.data.collect import _POLICY_SCENE, make_policy
    out = []
    for i in range(n):
        base = generate_scene4(f"webio4/{i}", CONSTANTS)
        o, g = INSTRUCTIONS4[i % 6]
        t4 = bind_instruction(base, o, g, True)
        _POLICY_SCENE["scene"] = t4
        pol = make_policy("teacher:auto4", t4.seed_path, "")
        res = rollout(t4, pol, CONSTANTS, 0.0, t4.seed_path, True)
        t = min(5 + 19 * (i + 1), res.T - 1)
        out.append((res.obs[t], res.obs[max(t - 1, 0)], res.proprio[t]))
    return out


def feeds_plain(ex_row):
    obs_t, obs_tm1, prop = ex_row
    return {"obs_t": obs_t[None].astype(np.float32),
            "obs_tm1": obs_tm1[None].astype(np.float32),
            "proprio": prop[None].astype(np.float32)}


def export_dp_plain(model, out_dir: str, ex, prefix: str) -> tuple:
    import onnxruntime as ort
    cond_net = DPCondPlain(model).eval()
    eps_net = DPEps(model).eval()
    cond_path = os.path.join(out_dir, f"{prefix}_cond.onnx")
    eps_path = os.path.join(out_dir, f"{prefix}_eps.onnx")
    f0 = feeds_plain(ex[0])
    args0 = (torch.from_numpy(f0["obs_t"]), torch.from_numpy(f0["obs_tm1"]),
             torch.from_numpy(f0["proprio"]))
    torch.onnx.export(cond_net, args0, cond_path,
                      input_names=["obs_t", "obs_tm1", "proprio"],
                      output_names=["cond"], opset_version=17, dynamo=False)
    with torch.no_grad():
        cond_dim = cond_net(*args0).shape[-1]
    x0 = torch.zeros(1, 3, model.cfg.horizon)
    t0 = torch.tensor([50], dtype=torch.long)
    c0 = torch.zeros(1, cond_dim)
    torch.onnx.export(eps_net, (x0, t0, c0), eps_path,
                      input_names=["x", "t", "cond"], output_names=["eps"],
                      opset_version=17, dynamo=False)
    sc = ort.InferenceSession(cond_path)
    se = ort.InferenceSession(eps_path)
    rows, max_d = [], 0.0
    rng = np.random.default_rng(11)
    for row in ex:
        f = feeds_plain(row)
        cond = sc.run(["cond"], f)[0]
        x = rng.standard_normal((1, 3, model.cfg.horizon)).astype(np.float32)
        eps = None
        for k in (99, 50, 3):
            eps = se.run(["eps"], {"x": x, "t": np.array([k], dtype=np.int64),
                                   "cond": cond})[0]
            with torch.no_grad():
                e_t = eps_net(torch.from_numpy(x),
                              torch.tensor([k], dtype=torch.long),
                              torch.from_numpy(cond)).numpy()
            max_d = max(max_d, float(np.abs(eps - e_t).max()))
        rows.append({"obs_t_b64": b64(row[0]), "obs_tm1_b64": b64(row[1]),
                     "proprio": row[2].tolist(), "cond": cond[0].tolist(),
                     "x_b64": b64(x), "k": 3, "eps": eps[0].tolist()})
    if max_d >= 1e-4:
        raise SystemExit(f"PARITY FAIL {prefix}: {max_d}")
    print(f"{prefix} parity ok ({max_d:.2e})")
    head = model.head
    schedule = {
        "n_steps": head.n_steps,
        "betas": [float(v) for v in head.betas],
        "alphas": [float(v) for v in head.alphas],
        "abar": [float(v) for v in head.abar],
        "abar_prev": [float(v) for v in head.abar_prev],
    }
    return rows, schedule


def fixtures_r4marker(out_dir: str) -> None:
    scenes, frames = [], []
    for i in range(12):
        base = generate_scene4(f"webfix4/{i}", CONSTANTS)
        o, g = INSTRUCTIONS4[i % 6]
        t4 = bind_instruction(base, o, g, True)
        scenes.append({"seed_path": t4.seed_path, "instr": [o, g],
                       "scene": scene4_to_dict(t4)})
        if i % 4 == 0:
            frames.append({"seed_path": t4.seed_path, "instr": [o, g],
                           "obs_b64": b64(World(t4, CONSTANTS).render_obs())})
    with open(os.path.join(out_dir, "scenes4.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames4.json"), "w") as f:
        json.dump(frames, f, indent=1)


# ---------------------------------------------------------------- R6

class RLScore(torch.nn.Module):
    """One graph for the R6 edit+critic head (toy_wm/rl/act.py at deploy:
    the MEAN edit, no exploration noise). Raw uint8-valued float pixels and
    raw proprio in; normalization inside (norm_pixels / norm_proprio)."""

    def __init__(self, agent):
        super().__init__()
        self.agent = agent
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def forward(self, obs_t, obs_tm1, proprio, draws):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        enc_on, pf_on = self.agent.critic.encode(pt, ptm1, prop)
        enc_tg, pf_tg = self.agent.critic_target.encode(pt, ptm1, prop)
        cands = candidates(self.agent, enc_on, pf_on, draws.unsqueeze(0), None)
        q = self.agent.critic_target.q_values(enc_tg, pf_tg,
                                              exec_window(cands))
        n = draws.shape[0]
        return cands[0, n:], q[:, 0, :]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_rl(rl_path: str, base_path: str) -> tuple:
    """-> (agent eval on CPU, ckpt dict). Fails loudly unless the RL
    checkpoint's embedded base IS the given base checkpoint (sha256 AND
    every tensor of the EMA state identical) — the browser shares the
    base's cond/eps graphs between the base arm and the RL arm."""
    ck = torch.load(rl_path, map_location="cpu", weights_only=False)
    if ck.get("kind") != CKPT_KIND:
        raise SystemExit(f"{rl_path} is not an R6 RL checkpoint")
    if ck["base"]["sha256"] != sha256_file(base_path):
        raise SystemExit(f"{rl_path} was trained on a different base than "
                         f"{base_path}")
    raw = torch.load(base_path, map_location="cpu", weights_only=False)
    key = "ema_state" if raw.get("ema_state") is not None else "model_state"
    emb = ck["base"]["state"]
    if set(emb) != set(raw[key]) or not all(
            torch.equal(emb[k], raw[key][k]) for k in emb):
        raise SystemExit(f"embedded base state of {rl_path} != {base_path}")
    meta = ck["agent_meta"]
    agent = build_agent(meta, "cpu")
    agent.critic.load_state_dict(ck["critic"])
    agent.critic_target.load_state_dict(ck["critic_target"])
    if agent.actor is None:
        raise SystemExit(f"{rl_path} has no edit actor (beta 0)")
    agent.actor.load_state_dict(ck["actor"])
    agent.eval()
    swap_gelu(agent)
    return agent, ck


def schedule_of(model) -> dict:
    head = model.head
    return {
        "n_steps": head.n_steps,
        "betas": [float(v) for v in head.betas],
        "alphas": [float(v) for v in head.alphas],
        "abar": [float(v) for v in head.abar],
        "abar_prev": [float(v) for v in head.abar_prev],
    }


def export_dp_batched(model, out_dir: str, ex, prefix: str,
                      n_batch: int) -> tuple:
    """Token-free base dp: cond graph (batch 1) + eps graph with a DYNAMIC
    batch axis; eps parity gated at batch n_batch."""
    import onnxruntime as ort
    cond_net = DPCondPlain(model).eval()
    eps_net = DPEps(model).eval()
    cond_path = os.path.join(out_dir, f"{prefix}_cond.onnx")
    eps_path = os.path.join(out_dir, f"{prefix}_eps.onnx")
    f0 = feeds_plain(ex[0])
    args0 = (torch.from_numpy(f0["obs_t"]), torch.from_numpy(f0["obs_tm1"]),
             torch.from_numpy(f0["proprio"]))
    torch.onnx.export(cond_net, args0, cond_path,
                      input_names=["obs_t", "obs_tm1", "proprio"],
                      output_names=["cond"], opset_version=17, dynamo=False)
    with torch.no_grad():
        cond_dim = cond_net(*args0).shape[-1]
    x0 = torch.zeros(2, 3, model.cfg.horizon)
    t0 = torch.tensor([50, 50], dtype=torch.long)
    c0 = torch.zeros(2, cond_dim)
    torch.onnx.export(eps_net, (x0, t0, c0), eps_path,
                      input_names=["x", "t", "cond"], output_names=["eps"],
                      dynamic_axes={"x": {0: "B"}, "t": {0: "B"},
                                    "cond": {0: "B"}, "eps": {0: "B"}},
                      opset_version=17, dynamo=False)
    sc = ort.InferenceSession(cond_path)
    se = ort.InferenceSession(eps_path)
    rows, max_c, max_e = [], 0.0, 0.0
    rng = np.random.default_rng(23)
    for row in ex:
        f = feeds_plain(row)
        cond = sc.run(["cond"], f)[0]
        with torch.no_grad():
            c_t = cond_net(*(torch.from_numpy(f[k]) for k in
                             ("obs_t", "obs_tm1", "proprio"))).numpy()
        max_c = max(max_c, float(np.abs(cond - c_t).max()))
        x = rng.standard_normal((n_batch, 3, model.cfg.horizon)).astype(np.float32)
        cb = np.repeat(cond, n_batch, axis=0)
        eps = None
        for k in (99, 50, 3):
            tk = np.full((n_batch,), k, dtype=np.int64)
            eps = se.run(["eps"], {"x": x, "t": tk, "cond": cb})[0]
            with torch.no_grad():
                e_t = eps_net(torch.from_numpy(x), torch.from_numpy(tk),
                              torch.from_numpy(cb)).numpy()
            max_e = max(max_e, float(np.abs(eps - e_t).max()))
        rows.append({"obs_t_b64": b64(row[0]), "obs_tm1_b64": b64(row[1]),
                     "proprio": row[2].tolist(), "cond": cond[0].tolist(),
                     "n": n_batch, "x_b64": b64(x), "k": 3,
                     "eps_b64": b64(eps.astype(np.float32))})
    if max(max_c, max_e) >= 1e-4:
        raise SystemExit(f"PARITY FAIL {prefix}: cond {max_c} eps {max_e}")
    print(f"{prefix} parity ok (cond {max_c:.2e}, eps@B={n_batch} {max_e:.2e})")
    return rows, schedule_of(model), {"cond": max_c, "eps": max_e}


def ts_ddim_draws(se, cond: np.ndarray, x_t: np.ndarray, abar: list,
                  n_steps: int, n_ddim: int) -> np.ndarray:
    """numpy twin of PolicyRunner.ddimDraws (web/lib/policy.ts): double
    arithmetic per element, stored back to float32 each step; x_t
    [N,3,H] -> first-8 windows [N,8,3]."""
    n = x_t.shape[0]
    taus = [math.floor(j * (n_steps - 1) / (n_ddim - 1) + 0.5)
            for j in range(n_ddim - 1, -1, -1)]
    x = x_t.astype(np.float32)
    cb = np.repeat(cond, n, axis=0)
    for j, k in enumerate(taus):
        last = j + 1 >= len(taus)
        ab = abar[k]
        ab_next = 1.0 if last else abar[taus[j + 1]]
        eps = se.run(["eps"], {"x": x, "t": np.full((n,), k, dtype=np.int64),
                               "cond": cb})[0].astype(np.float64)
        x0 = np.clip((x.astype(np.float64) - math.sqrt(1 - ab) * eps)
                     / math.sqrt(ab), -1.0, 1.0)
        nxt = x0 if last else math.sqrt(ab_next) * x0 + math.sqrt(1 - ab_next) * eps
        x = nxt.astype(np.float32)
    return np.clip(x.transpose(0, 2, 1), -1.0, 1.0)[:, :WIN].copy()


def export_rl(agent, ck, base_model, out_dir: str, ex, prefix: str,
              base_prefix: str, seed_tag: str) -> tuple:
    """rl_score graph + gates (see module docstring). ex rows are
    (obs_t, obs_tm1, proprio) uint8/float32 numpy."""
    import onnxruntime as ort
    meta = ck["agent_meta"]
    n = meta["n_draws"]
    web = RLScore(agent).eval()
    path = os.path.join(out_dir, f"{prefix}_score.onnx")
    sc = ort.InferenceSession(os.path.join(out_dir, f"{base_prefix}_cond.onnx"))
    se = ort.InferenceSession(os.path.join(out_dir, f"{base_prefix}_eps.onnx"))
    sched = schedule_of(base_model)
    proposer = BaseProposer(base_model, "cpu", n)
    tag = eval_tag("")
    first = True
    rows = []
    gate = {"draws": 0.0, "edited": 0.0, "q": 0.0, "q_sel": 0.0,
            "same_choice": 0, "rows": 0}
    for i, row in enumerate(ex):
        obs_t, obs_tm1, prop = row
        sp = f"webio6/{seed_tag}/{i}"
        prefix_d = draw_prefix(tag, sp, 0)
        with torch.no_grad():
            d_t = proposer.draws(obs_t[None], obs_tm1[None], prop[None],
                                 [prefix_d])                 # [1,N,8,3]
        f = feeds_plain(row)
        cond = sc.run(["cond"], f)[0]
        noise = draw_noise(prefix_d, n, base_model.cfg.horizon).numpy()
        d_ts = ts_ddim_draws(se, cond, noise, sched["abar"],
                             sched["n_steps"], N_DDIM)
        gate["draws"] = max(gate["draws"],
                            float(np.abs(d_ts - d_t[0].numpy()).max()))
        draws = d_t[0].numpy().astype(np.float32)
        feeds = {"obs_t": f["obs_t"], "obs_tm1": f["obs_tm1"],
                 "proprio": f["proprio"], "draws": draws}
        if first:
            torch.onnx.export(web, tuple(torch.from_numpy(feeds[k]) for k in
                                         ("obs_t", "obs_tm1", "proprio",
                                          "draws")), path,
                              input_names=["obs_t", "obs_tm1", "proprio",
                                           "draws"],
                              output_names=["edited", "q"], opset_version=17,
                              dynamo=False)
            ss = ort.InferenceSession(path)
            first = False
        edited, q = ss.run(["edited", "q"], feeds)
        with torch.no_grad():
            e_t, q_t = web(*(torch.from_numpy(feeds[k]) for k in
                             ("obs_t", "obs_tm1", "proprio", "draws")))
        gate["edited"] = max(gate["edited"],
                             float(np.abs(edited - e_t.numpy()).max()))
        gate["q"] = max(gate["q"], float(np.abs(q - q_t.numpy()).max()))
        # semantics: the lab's own acting rule on the same draws + pair
        chosen, idx, val, nc = act_batch(agent, obs_t[None], obs_tm1[None],
                                         prop[None], d_t, tag, [sp], [0],
                                         False, "cpu")
        a, b = head_pair_from_path(redq_path(tag, sp, 0), agent.n_heads)
        qm = np.minimum(q[a], q[b])
        j = int(np.argmax(qm))
        cands = np.concatenate([draws, edited], axis=0)
        if nc != 2 * n or j != int(idx[0]) or \
                float(np.abs(cands[j] - chosen[0].numpy()).max()) >= 1e-4:
            raise SystemExit(f"SEMANTICS FAIL {prefix} row {i}: ort pick {j} "
                             f"vs act_batch {int(idx[0])}")
        gate["same_choice"] += 1
        gate["rows"] += 1
        gate["q_sel"] = max(gate["q_sel"], abs(float(qm[j]) - float(val[0])))
        srt = np.sort(qm)
        rows.append({"obs_t_b64": b64(obs_t), "obs_tm1_b64": b64(obs_tm1),
                     "proprio": prop.tolist(), "noise_b64": b64(noise),
                     "draws_b64": b64(draws),
                     "chosen": chosen[0].numpy().astype(np.float64).tolist(),
                     "edited_b64": b64(edited.astype(np.float32)),
                     "q_b64": b64(q.astype(np.float32)), "pair": [a, b],
                     "idx": j, "margin": float(srt[-1] - srt[-2])})
    worst = max(gate["edited"], gate["q"], gate["q_sel"])
    if worst >= 1e-4 or gate["draws"] >= 1e-3:
        raise SystemExit(f"PARITY FAIL {prefix}: {gate}")
    print(f"{prefix}_score parity ok (draws {gate['draws']:.2e}, edited "
          f"{gate['edited']:.2e}, q {gate['q']:.2e}, q_sel "
          f"{gate['q_sel']:.2e}, choice {gate['same_choice']}/{gate['rows']})")
    return rows, gate


def tf_rows_from_episode(ep_dir: str, kind: str, ts: tuple) -> list:
    """(obs_t, obs_tm1, proprio) rows from the first SUCCESSFUL recorded
    lab episode of a teacher-free family (no teacher exists to roll out)."""
    with open(os.path.join(ep_dir, "index.json")) as f:
        idx = json.load(f)
    e = [r for r in idx["episodes"] if r["success"]][0]
    z = np.load(os.path.join(ep_dir, f"{e['episode_id']}.npz"))
    return [(z["obs"][t], z["obs"][max(t - 1, 0)],
             z["proprio"][t].astype(np.float32)) for t in ts]


def tf_goldens(ep_dir: str, kind: str, n_succ: int, n_fail: int) -> list:
    c = CONSTANTS
    with open(os.path.join(ep_dir, "index.json")) as f:
        idx = json.load(f)
    eps = [r for r in idx["episodes"] if r["success"]][:n_succ] + \
        [r for r in idx["episodes"] if not r["success"]][:n_fail]
    out = []
    for e in eps:
        scene = generate_scene6(kind, e["seed_path"], c)
        if scene6_hash(scene) != e["scene_hash"]:
            raise SystemExit(f"scene hash mismatch {e['seed_path']}")
        z = np.load(os.path.join(ep_dir, f"{e['episode_id']}.npz"))
        acts = z["actions"]
        world = World(scene, c)
        tracker = make_tracker(c, scene)
        frame_ts = sorted({0, len(acts) // 2, len(acts)})
        frames, checks, holds = {}, {}, []
        succ_t = -1

        def state():
            en = world.engine
            o = [en.eff_x, en.eff_z]
            for bd in en.bodies:
                o.extend([bd.x, bd.z, bd.vx, bd.vz])
            return o

        checks["0"] = state()
        frames["0"] = world.render_obs()
        for t, a in enumerate(acts):
            world.step(a)
            done = tracker.update(world.priv_state())
            holds.append(tracker.hold)
            if (t + 1) % 10 == 0 or t == len(acts) - 1:
                checks[str(t + 1)] = state()
            if t + 1 in frame_ts:
                frames[str(t + 1)] = world.render_obs()
            if done:
                succ_t = t
                if t != len(acts) - 1:
                    raise SystemExit(f"replay succeeded early {e['seed_path']}")
        if (succ_t >= 0) != bool(e["success"]):
            raise SystemExit(f"replay success mismatch {e['seed_path']}")
        for t, fr in frames.items():
            if not np.array_equal(fr, z["obs"][int(t)]):
                raise SystemExit(f"replay frame mismatch {e['seed_path']} t={t}")
        out.append({"kind": kind, "seed_path": e["seed_path"],
                    "scene": scene6_to_dict(scene),
                    "actions": [[float(v) for v in a] for a in acts],
                    "holds": holds, "success": succ_t >= 0, "T": len(acts),
                    "checks": checks,
                    "frames": {t: b64(fr) for t, fr in frames.items()}})
    return out


def fixtures_r6(out_dir: str, tf1_dir: str, tf2_dir: str) -> None:
    scenes, frames = [], []
    i = 0
    for kind in ("tf1", "tf2"):
        for k in range(8):
            sp = f"webfix6/{kind}/{BAND6}/{k}"
            sc = generate_scene6(kind, sp, CONSTANTS)
            scenes.append({"seed_path": sp, "kind": kind,
                           "scene": scene6_to_dict(sc)})
            if i % 3 == 0:
                frames.append({"seed_path": sp, "kind": kind,
                               "obs_b64": b64(World(sc, CONSTANTS).render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes6.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames6.json"), "w") as f:
        json.dump(frames, f, indent=1)
    eps = tf_goldens(tf2_dir, "tf2", 3, 1) + tf_goldens(tf1_dir, "tf1", 1, 0)
    with open(os.path.join(out_dir, "tf_episodes.json"), "w") as f:
        json.dump(eps, f)
    print("tf episode goldens:",
          [(e["kind"], e["seed_path"], e["T"], e["success"]) for e in eps])


def main():
    p = argparse.ArgumentParser(description="united multi-task web export")
    p.add_argument("--dp-ckpt", required=True)
    p.add_argument("--l1-ckpt", required=True)
    p.add_argument("--f4-ssm-ckpt", required=True)
    p.add_argument("--f4-aux-ckpt", required=True)
    p.add_argument("--r6-base-ckpt", required=True,
                   help="frozen token-free base dp of the F1-F3 R6 panel")
    p.add_argument("--r6-rl-ckpt", required=True,
                   help="R6 RL checkpoint trained on --r6-base-ckpt")
    p.add_argument("--r6-tf2-base-ckpt", required=True,
                   help="frozen base of the TF2 panel's RL seed")
    p.add_argument("--r6-tf2-rl-ckpt", required=True,
                   help="R6 TF2 carry checkpoint trained on --r6-tf2-base-ckpt")
    p.add_argument("--tf2-episodes", required=True,
                   help="recorded heldout_tf2 episode dir (index.json + "
                        "npz) of --r6-tf2-rl-ckpt: tracker/raster goldens")
    p.add_argument("--tf1-episodes", required=True,
                   help="recorded heldout_tf1 episode dir with >=1 success")
    p.add_argument("--heldout-note", required=True,
                   help='JSON: {"dp": "F1 30 F2 16 F3 31 /36 (seed 1)", ...}')
    p.add_argument("--out-model-dir", required=True)
    p.add_argument("--out-fixtures-dir", required=True)
    a = p.parse_args()

    os.makedirs(a.out_model_dir, exist_ok=True)
    os.makedirs(a.out_fixtures_dir, exist_ok=True)
    notes = json.loads(a.heldout_note)
    ex = sample_policy_inputs()

    io_fix = {}
    arms = ["dp", "l1"]
    manifest = {"code_git_sha": git_sha(REPO), "constants_hash": CONSTANTS_HASH,
                "exec_horizon": 8, "horizon": 16,
                "tasks": {fam: arms for fam in TASK_IDS},
                "task_ids": TASK_IDS, "models": {}}

    model, ckpt = load_model(a.l1_ckpt)
    io_fix["l1"] = export_full(model,
                               os.path.join(a.out_model_dir, "l1.onnx"), ex)
    manifest["models"]["l1"] = {
        "kind": "full", "file": "l1.onnx", "task_input": True,
        "ckpt": os.path.basename(a.l1_ckpt), "step": ckpt.get("step"),
        "heldout": notes.get("l1", "?"),
    }

    model, ckpt = load_model(a.dp_ckpt)
    rows, schedule = export_dp(model, a.out_model_dir, ex, "dp")
    io_fix["dp_eps"] = rows
    manifest["models"]["dp"] = {
        "kind": "ddpm", "cond_file": "dp_cond.onnx", "eps_file": "dp_eps.onnx",
        "task_input": True,
        "ckpt": os.path.basename(a.dp_ckpt), "step": ckpt.get("step"),
        "heldout": notes.get("dp", "?"), "schedule": schedule,
    }

    ex4 = sample_policy_inputs_f4(6)
    for arm, ck in (("marker_ssm", a.f4_ssm_ckpt),
                    ("marker_aux", a.f4_aux_ckpt)):
        model, ckpt = load_model(ck)
        rows, schedule = export_dp_plain(model, a.out_model_dir, ex4, arm)
        io_fix[f"{arm}_eps"] = rows
        manifest["models"][arm] = {
            "kind": "ddpm", "cond_file": f"{arm}_cond.onnx",
            "eps_file": f"{arm}_eps.onnx", "task_input": False,
            "ckpt": os.path.basename(ck), "step": ckpt.get("step"),
            "heldout": notes.get(arm, "?"), "schedule": schedule,
        }
    manifest["tasks"]["commanded_marker"] = ["marker_aux", "marker_ssm"]
    fixtures_r4marker(a.out_fixtures_dir)

    # ---- R6: base vs RL on identical scenes (F1-F3) + the TF2 stack panel
    ex_plain = [(o, om, pr) for o, om, pr, _task in ex]
    ex_tf2 = tf_rows_from_episode(a.tf2_episodes, "tf2", (8, 40, 72))
    io6 = {}
    r6_gates = {}
    for base_arm, rl_arm, base_ck, rl_ck, rows_ex, family_note in (
            ("r6_base", "r6_rl", a.r6_base_ckpt, a.r6_rl_ckpt, ex_plain,
             "f123"),
            ("r6_base_tf2", "r6_rl_tf2", a.r6_tf2_base_ckpt, a.r6_tf2_rl_ckpt,
             ex_tf2, "tf2")):
        agent, rck = load_rl(rl_ck, base_ck)
        meta = rck["agent_meta"]
        model, ckpt = load_model(base_ck)
        rows, schedule, g_eps = export_dp_batched(
            model, a.out_model_dir, rows_ex, base_arm, meta["n_draws"])
        io6[f"{base_arm}_eps"] = rows[:2]
        manifest["models"][base_arm] = {
            "kind": "ddpm", "cond_file": f"{base_arm}_cond.onnx",
            "eps_file": f"{base_arm}_eps.onnx", "task_input": False,
            "ckpt": os.path.basename(base_ck), "step": ckpt.get("step"),
            "heldout": notes.get(base_arm, "?"), "schedule": schedule,
        }
        base_model = model_from_state(rck["base"]["config"],
                                      rck["base"]["state"], "cpu")
        rows, g_rl = export_rl(agent, rck, base_model, a.out_model_dir,
                               rows_ex, rl_arm, base_arm, family_note)
        io6[f"{rl_arm}_score"] = rows[:3]
        r6_gates[base_arm] = g_eps
        r6_gates[rl_arm] = g_rl
        manifest["models"][rl_arm] = {
            "kind": "rl", "base_arm": base_arm,
            "cond_file": f"{base_arm}_cond.onnx",
            "eps_file": f"{base_arm}_eps.onnx",
            "score_file": f"{rl_arm}_score.onnx", "task_input": False,
            "ckpt": os.path.basename(rl_ck),
            "run": os.path.basename(os.path.dirname(rl_ck)),
            "step": rck["env_steps"], "step_unit": "env_steps",
            "base_ckpt": os.path.basename(base_ck),
            "base_run": os.path.basename(os.path.dirname(base_ck)),
            "heldout": notes.get(rl_arm, "?"), "schedule": schedule,
            "sampler": "ddim10", "ddim_steps": N_DDIM,
            "n_draws": meta["n_draws"], "beta": meta["beta"],
            "n_heads": meta["n_heads"], "exec_window": WIN,
        }
    manifest["r6_tasks"] = {"push": ["r6_base", "r6_rl"],
                            "push_push": ["r6_base", "r6_rl"],
                            "pick_place": ["r6_base", "r6_rl"],
                            "tf2_stack": ["r6_base_tf2", "r6_rl_tf2"]}
    manifest["r6_parity"] = r6_gates
    with open(os.path.join(a.out_fixtures_dir, "policy_io_r6.json"), "w") as f:
        json.dump(io6, f)
    fixtures_r6(a.out_fixtures_dir, a.tf1_episodes, a.tf2_episodes)

    with open(os.path.join(a.out_fixtures_dir, "policy_io.json"), "w") as f:
        json.dump(io_fix, f)
    fixtures_static(a.out_fixtures_dir)
    fixtures_r2(a.out_fixtures_dir)
    fixtures_r3(a.out_fixtures_dir)
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"exported united dp+l1, F4 markers, R6 -> {a.out_model_dir}")


if __name__ == "__main__":
    main()
