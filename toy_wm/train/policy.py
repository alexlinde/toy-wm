"""CheckpointPolicy: a trained model deployed with the R1 execution
protocol — predict T_p=16, execute T_a=8, replan with fresh 2-frame obs
(design §4; fidelity diff D3). Plugs into the existing rollout/collect/
evaluate machinery as policy name "ckpt:<path>"."""

import numpy as np
import torch

from toy_wm.teachers.base import PHASE_NONE, PixelPolicy
from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.train.model import (EXEC_HORIZON, PolicyModel, config_from_dict)
from toy_wm.world.rng import seed_from_path

MASK63 = (1 << 63) - 1


class CheckpointPolicy(PixelPolicy):
    def __init__(self, model: PolicyModel, device: str, seed_path: str,
                 exec_horizon: int, stage_mode: str, task_id: int):
        """task_id: family id fed to the task token (0-2), 3 = NULL row —
        the token-confusion diagnostic passes a wrong or NULL id."""
        if stage_mode not in ("null", "oracle"):
            raise ValueError(f"unknown stage_mode {stage_mode!r}")
        self.task_id = task_id
        self.model = model.to(device).eval()
        self.device = device
        self.seed_path = seed_path
        self.exec_horizon = exec_horizon
        self.stage_mode = stage_mode
        self.buffer = []
        self.prev_frame = None
        self.replan_count = 0
        self._oracle = 255

    @classmethod
    def from_file(cls, path: str, device: str, seed_path: str,
                  stage_mode: str, task_id: int):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = config_from_dict(ckpt["config"])
        model = PolicyModel(cfg)
        state_key = "ema_state" if ckpt.get("ema_state") is not None else "model_state"
        model.load_state_dict(ckpt[state_key])
        return cls(model, device, seed_path, cfg.horizon // 2, stage_mode,
                   task_id)

    def _replan(self, frame: np.ndarray, proprio: np.ndarray) -> None:
        prev = self.prev_frame if self.prev_frame is not None else frame
        obs_t = norm_pixels(torch.from_numpy(frame[None]).to(self.device))
        obs_tm1 = norm_pixels(torch.from_numpy(prev[None]).to(self.device))
        prop = norm_proprio(torch.from_numpy(proprio[None]).to(self.device))
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed_from_path(
            f"sample/{self.seed_path}/{self.replan_count}") & MASK63)
        stage = None
        if self.model.cfg.stage_token:
            v = self._oracle if self.stage_mode == "oracle" else 255
            stage = torch.tensor([v], dtype=torch.long, device=self.device)
        task = None
        if self.model.cfg.task_token:
            task = torch.tensor([self.task_id], dtype=torch.long,
                                device=self.device)
        with torch.no_grad():
            chunk = self.model.sample_chunk(obs_t, obs_tm1, prop, gen,
                                            stage, task)
        self.replan_count += 1
        self.buffer = [chunk[0, i].cpu().numpy() for i in range(self.exec_horizon)]

    def act_pixels(self, frame: np.ndarray, proprio: np.ndarray,
                   oracle_stage: int) -> tuple:
        self._oracle = oracle_stage
        if not self.buffer:
            self._replan(frame, proprio)
        self.prev_frame = frame
        a = self.buffer.pop(0).astype(np.float32).copy()
        a[2] = 1.0 if a[2] > 0.5 else 0.0
        return a, PHASE_NONE
