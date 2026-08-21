"""Web export, multi-arm (web viewer design note + user directive
2026-08-21): exports EVERY R1 arm so the site can compare them.

  web/public/model/l1.onnx        single graph  (obs2+proprio -> chunk)
  web/public/model/act.onnx       single graph  (z=0 decode)
  web/public/model/dp_cond.onnx   obs2+proprio -> cond [1,128]
  web/public/model/dp_eps.onnx    (x [1,3,16], t [1] i64, cond) -> eps
  web/public/model/manifest.json  arms, files, heldout scores, DDPM
                                  schedule for the TS sampling loop
  web/fixtures/*                  golden fixtures (rng/scenes/frames/
                                  trajectories + per-arm policy_io)

Torch<->onnxruntime parity gates: full-chunk (l1/act) and eps (dp).
The dp browser sampler uses its own noise stream (non-contract): eps
parity is the gate, not full-chunk parity.
"""

import argparse
import base64
import json
import os

import numpy as np
import torch

from toy_wm.data.rollout import rollout
from toy_wm.teachers.push import PushTeacher
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.util import git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH
from toy_wm.world.rng import SceneRandom, seed_from_path
from toy_wm.world.scenes import BANDS, generate_scene, scene_to_dict
from toy_wm.world.scenes2 import (BANDS2, generate_scene2, scene2_to_dict)
from toy_wm.teachers.push2 import Push2Teacher
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    """Raw obs/proprio -> trunk features, normalization inside."""

    def __init__(self, model: PolicyModel):
        super().__init__()
        self.model = model
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def feats(self, obs_t, obs_tm1, proprio):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        return self.model.trunk(pt, ptm1, prop), prop


class FullPolicy(CondNet):
    """l1 / act: one graph to the action chunk."""

    def forward(self, obs_t, obs_tm1, proprio):
        feats, prop = self.feats(obs_t, obs_tm1, proprio)
        arm = self.model.cfg.arm
        if arm == "l1":
            return self.model.head._forward(feats["cond"]).clamp(-1, 1)
        if arm == "act":
            z = torch.zeros((proprio.shape[0], self.model.head.latent_dim),
                            device=proprio.device)
            return self.model.head._decode(feats, prop, z).clamp(-1, 1)
        raise ValueError(f"arm {arm!r} has no single-graph export")


class DPCond(CondNet):
    def forward(self, obs_t, obs_tm1, proprio):
        feats, _ = self.feats(obs_t, obs_tm1, proprio)
        return feats["cond"]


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


def sample_policy_inputs(n: int):
    out = []
    for i in range(n):
        band = sorted(BANDS)[i % 3]
        s = generate_scene(f"webio/{band}/{i}", band, CONSTANTS)
        res = rollout(s, PushTeacher(CONSTANTS), CONSTANTS, 0.0,
                      s.seed_path, True)
        t = min(5 + 17 * i, res.T - 1)
        out.append((res.obs[t], res.obs[max(t - 1, 0)], res.proprio[t]))
    return out


def feeds_for(ex_row):
    obs_t, obs_tm1, prop = ex_row
    return {"obs_t": obs_t[None].astype(np.float32),
            "obs_tm1": obs_tm1[None].astype(np.float32),
            "proprio": prop[None].astype(np.float32)}


def export_full(model, out_path: str, ex) -> list:
    import onnxruntime as ort
    web = FullPolicy(model).eval()
    a0 = feeds_for(ex[0])
    torch.onnx.export(web, (torch.from_numpy(a0["obs_t"]),
                            torch.from_numpy(a0["obs_tm1"]),
                            torch.from_numpy(a0["proprio"])), out_path,
                      input_names=["obs_t", "obs_tm1", "proprio"],
                      output_names=["chunk"], opset_version=17, dynamo=False)
    sess = ort.InferenceSession(out_path)
    rows, max_d = [], 0.0
    for row in ex:
        f = feeds_for(row)
        y = sess.run(["chunk"], f)[0]
        with torch.no_grad():
            y_t = web(torch.from_numpy(f["obs_t"]),
                      torch.from_numpy(f["obs_tm1"]),
                      torch.from_numpy(f["proprio"])).numpy()
        max_d = max(max_d, float(np.abs(y - y_t).max()))
        rows.append({"obs_t_b64": b64(row[0]), "obs_tm1_b64": b64(row[1]),
                     "proprio": row[2].tolist(), "chunk": y[0].tolist()})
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
    a0 = feeds_for(ex[0])
    torch.onnx.export(cond_net, (torch.from_numpy(a0["obs_t"]),
                                 torch.from_numpy(a0["obs_tm1"]),
                                 torch.from_numpy(a0["proprio"])), cond_path,
                      input_names=["obs_t", "obs_tm1", "proprio"],
                      output_names=["cond"], opset_version=17, dynamo=False)
    x0 = torch.zeros(1, 3, 16)
    t0 = torch.tensor([50], dtype=torch.long)
    c0 = torch.zeros(1, model.cfg.cond_dim)
    torch.onnx.export(eps_net, (x0, t0, c0), eps_path,
                      input_names=["x", "t", "cond"], output_names=["eps"],
                      opset_version=17, dynamo=False)
    sc, se = ort.InferenceSession(cond_path), ort.InferenceSession(eps_path)
    rows, max_d = [], 0.0
    rng = np.random.default_rng(7)
    for row in ex:
        f = feeds_for(row)
        cond = sc.run(["cond"], f)[0]
        x = rng.standard_normal((1, 3, 16)).astype(np.float32)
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
        raise SystemExit(f"PARITY FAIL dp: {max_d}")
    print(f"dp_cond+dp_eps parity ok ({max_d:.2e})")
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
    rows = []
    for band in sorted(BANDS):
        for k in range(2):
            sp = f"webtraj/{band}/{k}"
            s = generate_scene(sp, band, CONSTANTS)
            res = rollout(s, PushTeacher(CONSTANTS), CONSTANTS, 0.0, sp, False)
            n_obj = len(s.objects)
            obj_xz = [[[round(float(res.priv_state[t, 2 + 5 * j]), 3),
                        round(float(res.priv_state[t, 3 + 5 * j]), 3)]
                       for j in range(n_obj)]
                      for t in range(res.priv_state.shape[0])]
            rows.append({"seed_path": sp, "scene": scene_to_dict(s),
                         "actions": res.actions.tolist(), "obj_xz": obj_xz,
                         "success": res.success,
                         "final_dist": round(res.final_dist, 3)})
    with open(os.path.join(out_dir, "trajectories.json"), "w") as f:
        json.dump(rows, f, indent=1)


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
    rows = []
    for band in sorted(BANDS2):
        sp = f"webtraj2/{band}/0"
        sc = generate_scene2(sp, band, CONSTANTS)
        res = rollout(sc, Push2Teacher(CONSTANTS, "color", sp), CONSTANTS,
                      0.0, sp, False)
        n_obj = len(sc.objects)
        obj_xz = [[[round(float(res.priv_state[t, 2 + 5 * j]), 3),
                    round(float(res.priv_state[t, 3 + 5 * j]), 3)]
                   for j in range(n_obj)]
                  for t in range(res.priv_state.shape[0])]
        rows.append({"seed_path": sp, "scene": scene2_to_dict(sc),
                     "actions": res.actions.tolist(), "obj_xz": obj_xz,
                     "success": res.success,
                     "final_dist": round(res.final_dist, 3)})
    with open(os.path.join(out_dir, "trajectories2.json"), "w") as f:
        json.dump(rows, f, indent=1)


def sample_policy_inputs_r2(n: int):
    out = []
    for i in range(n):
        band = sorted(BANDS2)[i % 3]
        sc = generate_scene2(f"webio2/{band}/{i}", band, CONSTANTS)
        res = rollout(sc, Push2Teacher(CONSTANTS, "color", sc.seed_path),
                      CONSTANTS, 0.0, sc.seed_path, True)
        t = min(5 + 29 * i, res.T - 1)
        out.append((res.obs[t], res.obs[max(t - 1, 0)], res.proprio[t]))
    return out


def main():
    p = argparse.ArgumentParser(description="multi-arm web export")
    p.add_argument("--l1-ckpt", required=True)
    p.add_argument("--act-ckpt", required=True)
    p.add_argument("--dp-ckpt", required=True)
    p.add_argument("--r2-dp-ckpt", required=True)
    p.add_argument("--r2-l1-ckpt", required=True)
    p.add_argument("--heldout-note", required=True,
                   help='JSON: {"l1": "31/36 (median seed)", ...}')
    p.add_argument("--out-model-dir", required=True)
    p.add_argument("--out-fixtures-dir", required=True)
    a = p.parse_args()

    os.makedirs(a.out_model_dir, exist_ok=True)
    os.makedirs(a.out_fixtures_dir, exist_ok=True)
    notes = json.loads(a.heldout_note)
    ex = sample_policy_inputs(5)

    io_fix = {}
    manifest = {"code_git_sha": git_sha(REPO), "constants_hash": CONSTANTS_HASH,
                "exec_horizon": 8, "horizon": 16, "models": {},
                "tasks": {"push": ["l1", "act", "dp"],
                          "push_push": ["r2_dp", "r2_l1"]}}

    for arm, ckpt_path in (("l1", a.l1_ckpt), ("act", a.act_ckpt)):
        model, ckpt = load_model(ckpt_path)
        rows = export_full(model, os.path.join(a.out_model_dir,
                                               f"{arm}.onnx"), ex)
        io_fix[arm] = rows
        manifest["models"][arm] = {
            "kind": "full", "file": f"{arm}.onnx",
            "ckpt": os.path.basename(ckpt_path), "step": ckpt.get("step"),
            "heldout": notes.get(arm, "?"),
        }

    model, ckpt = load_model(a.dp_ckpt)
    rows, schedule = export_dp(model, a.out_model_dir, ex, "dp")
    io_fix["dp_eps"] = rows
    manifest["models"]["dp"] = {
        "kind": "ddpm", "cond_file": "dp_cond.onnx", "eps_file": "dp_eps.onnx",
        "ckpt": os.path.basename(a.dp_ckpt), "step": ckpt.get("step"),
        "heldout": notes.get("dp", "?"), "schedule": schedule,
    }

    ex2 = sample_policy_inputs_r2(4)
    model, ckpt = load_model(a.r2_l1_ckpt)
    rows = export_full(model, os.path.join(a.out_model_dir, "r2_l1.onnx"), ex2)
    io_fix["r2_l1"] = rows
    manifest["models"]["r2_l1"] = {
        "kind": "full", "file": "r2_l1.onnx",
        "ckpt": os.path.basename(a.r2_l1_ckpt), "step": ckpt.get("step"),
        "heldout": notes.get("r2_l1", "?"),
    }
    model, ckpt = load_model(a.r2_dp_ckpt)
    rows, schedule = export_dp(model, a.out_model_dir, ex2, "r2_dp")
    io_fix["r2_dp_eps"] = rows
    manifest["models"]["r2_dp"] = {
        "kind": "ddpm", "cond_file": "r2_dp_cond.onnx",
        "eps_file": "r2_dp_eps.onnx",
        "ckpt": os.path.basename(a.r2_dp_ckpt), "step": ckpt.get("step"),
        "heldout": notes.get("r2_dp", "?"), "schedule": schedule,
    }
    fixtures_r2(a.out_fixtures_dir)

    with open(os.path.join(a.out_fixtures_dir, "policy_io.json"), "w") as f:
        json.dump(io_fix, f)
    fixtures_static(a.out_fixtures_dir)
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"exported 3 arms -> {a.out_model_dir}")


if __name__ == "__main__":
    main()
