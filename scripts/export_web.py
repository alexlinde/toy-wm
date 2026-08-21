"""Web export (web viewer design note): regenerates everything the site
consumes from a trained checkpoint —
  web/public/model/policy.onnx + manifest.json   (normalization inside
  the graph; raw 0..255 frames + raw proprio in, 16x3 chunk out)
  web/fixtures/rng.json          golden PCG32 vectors + seed64s
  web/fixtures/scenes.json       golden scenes (byte-exact contract)
  web/fixtures/frames.json       golden t=0 obs (byte-exact rasterizer)
  web/fixtures/policy_io.json    golden ONNX inputs/outputs (parity)
  web/fixtures/trajectories.json golden pymunk episodes (physics
                                 TOLERANCE gate — approximate by design)
Includes a torch<->onnxruntime parity gate (max |delta| < 1e-4).
"""

import argparse
import base64
import json
import os

import numpy as np
import torch

from toy_wm.data.rollout import rollout
from toy_wm.teachers.push import PushTeacher
from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.util import git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH
from toy_wm.world.rng import SceneRandom, seed_from_path
from toy_wm.world.scenes import BANDS, generate_scene, scene_to_dict
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class WebPolicy(torch.nn.Module):
    """ONNX wrapper: raw inputs, normalization inside the graph.
    Normalization is inlined with explicit static-dim ops (the library's
    dim-generic norm_pixels / in-place norm_proprio blow up the tracer's
    constant folding). Parity with the library transforms is asserted at
    export time below."""

    def __init__(self, model: PolicyModel):
        super().__init__()
        self.model = model
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def forward(self, obs_t, obs_tm1, proprio):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        feats = self.model.trunk(pt, ptm1, prop)
        arm = self.model.cfg.arm
        if arm == "l1":
            return self.model.head._forward(feats["cond"]).clamp(-1, 1)
        if arm == "act":
            z = torch.zeros((proprio.shape[0], self.model.head.latent_dim),
                            device=proprio.device)
            return self.model.head._decode(feats, prop, z).clamp(-1, 1)
        raise ValueError(f"arm {arm!r} is not web-exportable")


class Erf32GELU(torch.nn.Module):
    """Exact GELU written with explicit float32 tensors: the tracer's
    built-in aten::gelu decomposition emits a float64 Erf path that
    onnxruntime has no kernel for. Same math, float32 graph."""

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


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def fixtures_rng(out_dir: str) -> None:
    golden = {}
    for seed in (0, 54, 123456789):
        r = SceneRandom(seed)
        golden[str(seed)] = [r.next_u32() for _ in range(8)]
    paths = ["suite/dev_v1/A/0", "web/1234/B/0", "demos/r1/v1/C/7"]
    with open(os.path.join(out_dir, "rng.json"), "w") as f:
        json.dump({"u32": golden,
                   "seed64": {p: str(seed_from_path(p)) for p in paths}}, f,
                  indent=1)


def fixtures_scenes_frames(out_dir: str) -> None:
    scenes, frames = [], []
    i = 0
    for band in sorted(BANDS):
        for k in range(7):
            sp = f"webfix/{band}/{k}"
            s = generate_scene(sp, band, CONSTANTS)
            scenes.append({"seed_path": sp, "band": band,
                           "scene": scene_to_dict(s)})
            if i % 4 == 0:
                world = World(s, CONSTANTS)
                frames.append({"seed_path": sp,
                               "obs_b64": b64(world.render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump(frames, f, indent=1)


def fixtures_trajectories(out_dir: str) -> None:
    rows = []
    for band in sorted(BANDS):
        for k in range(2):
            sp = f"webtraj/{band}/{k}"
            s = generate_scene(sp, band, CONSTANTS)
            res = rollout(s, PushTeacher(CONSTANTS), CONSTANTS, 0.0, sp, False)
            n_obj = len(s.objects)
            obj_xz = []
            for t in range(res.priv_state.shape[0]):
                row = []
                for j in range(n_obj):
                    base = 2 + 5 * j
                    row.append([round(float(res.priv_state[t, base]), 3),
                                round(float(res.priv_state[t, base + 1]), 3)])
                obj_xz.append(row)
            rows.append({"seed_path": sp, "scene": scene_to_dict(s),
                         "actions": res.actions.tolist(),
                         "obj_xz": obj_xz,
                         "success": res.success,
                         "final_dist": round(res.final_dist, 3)})
    with open(os.path.join(out_dir, "trajectories.json"), "w") as f:
        json.dump(rows, f, indent=1)


def sample_policy_inputs(n: int):
    """Fixture inputs from teacher rollouts (varied t)."""
    out = []
    for i in range(n):
        band = sorted(BANDS)[i % 3]
        s = generate_scene(f"webio/{band}/{i}", band, CONSTANTS)
        res = rollout(s, PushTeacher(CONSTANTS), CONSTANTS, 0.0,
                      s.seed_path, True)
        t = min(5 + 17 * i, res.T - 1)
        obs_t = res.obs[t]
        obs_tm1 = res.obs[max(t - 1, 0)]
        prop = res.proprio[t]
        out.append((obs_t, obs_tm1, prop))
    return out


def main():
    p = argparse.ArgumentParser(description="export web model + fixtures")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--out-model-dir", required=True)
    p.add_argument("--out-fixtures-dir", required=True)
    a = p.parse_args()

    os.makedirs(a.out_model_dir, exist_ok=True)
    os.makedirs(a.out_fixtures_dir, exist_ok=True)

    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = PolicyModel(config_from_dict(ckpt["config"]))
    state = ckpt["ema_state"] if ckpt.get("ema_state") is not None \
        else ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    swap_gelu(model)
    web = WebPolicy(model).eval()

    ex = sample_policy_inputs(5)
    args0 = (torch.from_numpy(ex[0][0][None]).float(),
             torch.from_numpy(ex[0][1][None]).float(),
             torch.from_numpy(ex[0][2][None]).float())
    onnx_path = os.path.join(a.out_model_dir, "policy.onnx")
    torch.onnx.export(web, args0, onnx_path,
                      input_names=["obs_t", "obs_tm1", "proprio"],
                      output_names=["chunk"], opset_version=20,
                      dynamo=False)

    # parity gate + golden io
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path)
    max_delta = 0.0
    io_rows = []
    for obs_t, obs_tm1, prop in ex:
        feeds = {"obs_t": obs_t[None].astype(np.float32),
                 "obs_tm1": obs_tm1[None].astype(np.float32),
                 "proprio": prop[None].astype(np.float32)}
        y_ort = sess.run(["chunk"], feeds)[0]
        with torch.no_grad():
            y_t = web(torch.from_numpy(feeds["obs_t"]),
                      torch.from_numpy(feeds["obs_tm1"]),
                      torch.from_numpy(feeds["proprio"])).numpy()
            # library-transform parity: inlined normalization == dataset.py's
            y_lib = model.sample_chunk(
                norm_pixels(torch.from_numpy(obs_t[None])),
                norm_pixels(torch.from_numpy(obs_tm1[None])),
                norm_proprio(torch.from_numpy(prop[None])), None, None).numpy()
        max_delta = max(max_delta, float(np.abs(y_ort - y_t).max()),
                        float(np.abs(y_ort - y_lib).max()))
        io_rows.append({"obs_t_b64": b64(obs_t), "obs_tm1_b64": b64(obs_tm1),
                        "proprio": prop.tolist(),
                        "chunk": y_ort[0].tolist()})
    if max_delta >= 1e-4:
        raise SystemExit(f"PARITY FAIL: max|delta|={max_delta}")
    print(f"parity ok: max|delta|={max_delta:.2e}")

    with open(os.path.join(a.out_fixtures_dir, "policy_io.json"), "w") as f:
        json.dump(io_rows, f)
    fixtures_rng(a.out_fixtures_dir)
    fixtures_scenes_frames(a.out_fixtures_dir)
    fixtures_trajectories(a.out_fixtures_dir)

    manifest = {
        "arm": a.arm, "ckpt": os.path.basename(a.ckpt),
        "ckpt_step": ckpt.get("step"), "code_git_sha": git_sha(REPO),
        "constants_hash": CONSTANTS_HASH,
        "dev_result": ckpt.get("dev_result"),
        "exec_horizon": 8, "horizon": 16,
    }
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"exported {onnx_path} + fixtures -> {a.out_fixtures_dir}")


if __name__ == "__main__":
    main()
