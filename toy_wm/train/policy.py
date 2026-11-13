"""CheckpointPolicy: a trained model deployed with the R1 execution
protocol — predict T_p=16, execute T_a=8, replan with fresh 2-frame obs
(design §4; fidelity diff D3). Plugs into the existing rollout/collect/
evaluate machinery as policy name "ckpt:<path>".

Instruction models (cfg.instr != "none") take the scene's instruction ids
(dataset.instr_ids of the scene dict) at construction; collect.make_policy
computes them once per scene. None, or an all-NULL instruction (a scene
with no bound instruction), raises for such a model. An instr="none"
model ignores the ids (it has no instruction input)."""

import numpy as np
import torch

from toy_wm.teachers.base import PHASE_NONE, PixelPolicy
from toy_wm.train.dataset import (INSTR_LEN, NULL_INSTR, norm_pixels,
                                  norm_proprio)
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.world.rng import seed_from_path

MASK63 = (1 << 63) - 1


class CheckpointPolicy(PixelPolicy):
    def __init__(self, model: PolicyModel, device: str, seed_path: str,
                 exec_horizon: int, sampler, noise_salt, instr):
        """sampler: "ddpm100" | "ddim10". noise_salt: "" = legacy sample
        seed string (bit-exact); non-empty = eval-only independent noise
        stream. instr: int64 [4] instruction ids of the scene, or None
        (no instruction available); required (and must not be all-NULL)
        when model.cfg.instr != "none", ignored otherwise."""
        if model.cfg.instr != "none":
            if instr is None:
                raise ValueError(f"instr={model.cfg.instr!r} checkpoint "
                                 "needs the scene's instruction ids; none "
                                 "were provided by this caller")
            instr = np.asarray(instr)
            if instr.shape != (INSTR_LEN,) or instr.dtype != np.int64:
                raise ValueError(f"instr ids must be int64 [{INSTR_LEN}], "
                                 f"got {instr.dtype} {instr.shape}")
            if tuple(int(v) for v in instr) == NULL_INSTR:
                raise ValueError(f"instr={model.cfg.instr!r} checkpoint on a "
                                 "scene with no instruction (all-NULL ids)")
            self.instr = torch.from_numpy(instr.copy())[None].to(device)
        else:
            self.instr = None
        self.sampler = sampler
        self.noise_salt = noise_salt
        self.model = model.to(device).eval()
        self.device = device
        self.seed_path = seed_path
        self.exec_horizon = exec_horizon
        self.buffer = []
        self.prev_frame = None
        self.replan_count = 0

    @classmethod
    def from_file(cls, path: str, device: str, seed_path: str, sampler,
                  noise_salt, instr):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = config_from_dict(ckpt["config"])
        model = PolicyModel(cfg)
        state_key = "ema_state" if ckpt.get("ema_state") is not None else "model_state"
        model.load_state_dict(ckpt[state_key])
        return cls(model, device, seed_path, cfg.horizon // 2, sampler,
                   noise_salt, instr)

    def _replan(self, frame: np.ndarray, proprio: np.ndarray) -> None:
        prev = self.prev_frame if self.prev_frame is not None else frame
        obs_t = norm_pixels(torch.from_numpy(frame[None]).to(self.device))
        obs_tm1 = norm_pixels(torch.from_numpy(prev[None]).to(self.device))
        prop = norm_proprio(torch.from_numpy(proprio[None]).to(self.device))
        gen = torch.Generator(device=self.device)
        if self.noise_salt:
            sp = f"sample/{self.noise_salt}/{self.seed_path}/{self.replan_count}"
        else:
            sp = f"sample/{self.seed_path}/{self.replan_count}"
        gen.manual_seed(seed_from_path(sp) & MASK63)
        with torch.no_grad():
            chunk = self.model.sample_chunk(obs_t, obs_tm1, prop, self.instr,
                                            gen, self.sampler)
        self.replan_count += 1
        self.buffer = [chunk[0, i].cpu().numpy() for i in range(self.exec_horizon)]

    def act_pixels(self, frame: np.ndarray, proprio: np.ndarray) -> tuple:
        if not self.buffer:
            self._replan(frame, proprio)
        self.prev_frame = frame
        a = self.buffer.pop(0).astype(np.float32).copy()
        a[2] = 1.0 if a[2] > 0.5 else 0.0
        return a, PHASE_NONE
