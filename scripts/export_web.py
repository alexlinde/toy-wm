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
"""

import argparse
import base64
import json
import os

import numpy as np
import torch

from toy_wm.data.rollout import rollout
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


def main():
    p = argparse.ArgumentParser(description="united multi-task web export")
    p.add_argument("--dp-ckpt", required=True)
    p.add_argument("--l1-ckpt", required=True)
    p.add_argument("--f4-ssm-ckpt", required=True)
    p.add_argument("--f4-aux-ckpt", required=True)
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

    with open(os.path.join(a.out_fixtures_dir, "policy_io.json"), "w") as f:
        json.dump(io_fix, f)
    fixtures_static(a.out_fixtures_dir)
    fixtures_r2(a.out_fixtures_dir)
    fixtures_r3(a.out_fixtures_dir)
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"exported united dp+l1 -> {a.out_model_dir}")


if __name__ == "__main__":
    main()
