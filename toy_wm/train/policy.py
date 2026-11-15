"""CheckpointPolicy: a trained model deployed with the R1 execution
protocol — predict T_p=16, execute T_a=8, replan with fresh 2-frame obs
(design §4; fidelity diff D3). Plugs into the existing rollout/collect/
evaluate machinery as policy name "ckpt:<path>".

The model takes ONE instruction's ids [object colour, destination] at
construction: collect.make_policy computes them once per scene with
dataset.instr_ids (which refuses a two-instruction scene), or a caller
supplies them (e.g. one pair of a sequence at a time). None, or an
all-NULL instruction, raises."""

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
                 exec_horizon: int, sampler, noise_salt, instr,
                 coherent_k: int):
        """sampler: "ddpm100" | "ddim10". noise_salt: "" = legacy sample
        seed string (bit-exact); non-empty = eval-only independent noise
        stream. instr: int64 [2] instruction ids (required, and must
        not be all-NULL). exec_horizon: actions executed per plan,
        1..horizon. coherent_k: candidates per re-plan (1 = off); K > 1
        keeps the candidate whose head best continues the previous plan."""
        horizon = model.cfg.horizon
        if not 1 <= exec_horizon <= horizon:
            raise ValueError(f"exec_horizon must be in [1, {horizon}], "
                             f"got {exec_horizon}")
        if coherent_k < 1:
            raise ValueError(f"coherent_k must be >= 1, got {coherent_k}")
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
        self.sampler = sampler
        self.noise_salt = noise_salt
        self.model = model.to(device).eval()
        self.device = device
        self.seed_path = seed_path
        self.exec_horizon = exec_horizon
        self.coherent_k = coherent_k
        self.prev_chunk = None
        self.buffer = []
        self.prev_frame = None
        self.replan_count = 0

    @classmethod
    def from_file(cls, path: str, device: str, seed_path: str, sampler,
                  noise_salt, instr, exec_horizon: int, coherent_k: int):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = config_from_dict(ckpt["config"])
        model = PolicyModel(cfg)
        state_key = "ema_state" if ckpt.get("ema_state") is not None else "model_state"
        model.load_state_dict(ckpt[state_key])
        return cls(model, device, seed_path, exec_horizon, sampler,
                   noise_salt, instr, coherent_k)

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
        if self.coherent_k == 1:
            with torch.no_grad():
                chunk = self.model.sample_chunk(obs_t, obs_tm1, prop,
                                                self.instr, gen, self.sampler)
            self.replan_count += 1
            self.buffer = [chunk[0, i].cpu().numpy()
                           for i in range(self.exec_horizon)]
            return
        k = self.coherent_k
        with torch.no_grad():
            cands = self.model.sample_chunk(
                obs_t.expand(k, *obs_t.shape[1:]),
                obs_tm1.expand(k, *obs_tm1.shape[1:]),
                prop.expand(k, *prop.shape[1:]),
                self.instr.expand(k, *self.instr.shape[1:]),
                gen, self.sampler)
        self.replan_count += 1
        if self.prev_chunk is None:
            best = 0
        else:
            e = self.exec_horizon
            n = cands.shape[1] - e
            if n > 0:
                err = ((cands[:, :n] - self.prev_chunk[None, e:e + n]) ** 2
                       ).mean(dim=(1, 2))
                best = int(torch.argmin(err))
            else:
                best = 0
        self.prev_chunk = cands[best]
        self.buffer = [cands[best, i].cpu().numpy()
                       for i in range(self.exec_horizon)]

    def act_pixels(self, frame: np.ndarray, proprio: np.ndarray) -> tuple:
        if not self.buffer:
            self._replan(frame, proprio)
        self.prev_frame = frame
        a = self.buffer.pop(0).astype(np.float32).copy()
        a[2] = 1.0 if a[2] > 0.5 else 0.0
        return a, PHASE_NONE
