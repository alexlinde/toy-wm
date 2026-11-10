"""CheckpointPolicy: a trained model deployed with the R1 execution
protocol — predict T_p=16, execute T_a=8, replan with fresh 2-frame obs
(design §4; fidelity diff D3). Plugs into the existing rollout/collect/
evaluate machinery as policy name "ckpt:<path>"."""

import json
import os

import numpy as np
import torch

from toy_wm.teachers.base import PHASE_NONE, PixelPolicy
from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.train.model import (EXEC_HORIZON, TAPE_K, PolicyModel,
                                config_from_dict)
from toy_wm.world.rng import seed_from_path

MASK63 = (1 << 63) - 1

GOAL_SLOTS = ("tile_a", "tile_b", "ped")


def instr_of_scene(scene):
    """(obj_slot, goal_idx) for a bound F4 scene, else None."""
    if hasattr(scene, "obj_slot"):
        return (scene.obj_slot, GOAL_SLOTS.index(scene.goal_slot))
    return None


class TapeLibrary:
    """Eval-time tape source (R4 design §4): a demos dir whose episodes
    are grouped by instruction cell (the index rows' band labels). One
    tape per eval episode, chosen deterministically from seed_path."""

    def __init__(self, demos_dir: str):
        if not demos_dir:
            raise ValueError("tape channel requires a tape library dir")
        self.dir = demos_dir
        with open(os.path.join(demos_dir, "index.json")) as f:
            index = json.load(f)
        self.cells = {}
        for r in index["episodes"]:
            if r["success"]:
                self.cells.setdefault(r["band"], []).append(r["episode_id"])

    def sample(self, instr: tuple, seed_path: str) -> tuple:
        cell = f"o{instr[0]}_{GOAL_SLOTS[instr[1]]}"
        eps = self.cells[cell]
        pick = eps[seed_from_path(f"tape/{seed_path}") % len(eps)]
        d = np.load(os.path.join(self.dir, f"{pick}.npz"))
        acts = d["actions"]
        T = acts.shape[0]
        ts = np.round(np.linspace(0, T - 1, TAPE_K)).astype(int)
        return d["obs"][ts], acts[ts].astype(np.float32)


class CheckpointPolicy(PixelPolicy):
    def __init__(self, model: PolicyModel, device: str, seed_path: str,
                 exec_horizon: int, stage_mode: str, task_id: int,
                 instr, tape, sampler, noise_salt):
        """sampler: "ddpm100" | "ddim10". noise_salt: "" = legacy sample
        seed string (bit-exact); non-empty = eval-only independent noise
        stream. task_id: family id fed to the task token (0-2), 3 = NULL row —
        the token-confusion diagnostic passes a wrong or NULL id.
        instr: (obj_slot, goal_idx) for R4 channel models, or None =
        NULL channel (deploy-null diagnostics). tape: (obs [K,64,64,3]
        uint8, act [K,3]) for the tape channel, or None = zero tape."""
        if stage_mode not in ("null", "oracle"):
            raise ValueError(f"unknown stage_mode {stage_mode!r}")
        self.sampler = sampler
        self.noise_salt = noise_salt
        self.task_id = task_id
        self.instr = instr
        self.model = model.to(device).eval()
        self.device = device
        self.seed_path = seed_path
        self.exec_horizon = exec_horizon
        self.stage_mode = stage_mode
        self.buffer = []
        self.prev_frame = None
        self.replan_count = 0
        self._oracle = 255
        if tape is not None:
            self.tape_obs = norm_pixels(
                torch.from_numpy(tape[0][None]).to(device))
            self.tape_act = torch.from_numpy(tape[1][None]).to(device)
        else:
            self.tape_obs = None
            self.tape_act = None

    @classmethod
    def from_file(cls, path: str, device: str, seed_path: str,
                  stage_mode: str, task_id: int, instr, tape,
                  sampler, noise_salt):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = config_from_dict(ckpt["config"])
        model = PolicyModel(cfg)
        state_key = "ema_state" if ckpt.get("ema_state") is not None else "model_state"
        model.load_state_dict(ckpt[state_key])
        return cls(model, device, seed_path, cfg.horizon // 2, stage_mode,
                   task_id, instr, tape, sampler, noise_salt)

    def _chan(self):
        cfg = self.model.cfg
        if cfg.channel == "none":
            return None
        if cfg.channel == "tape":
            if self.tape_obs is None:
                return None
            return {"tape_obs": self.tape_obs, "tape_act": self.tape_act}
        if self.instr is None:
            return None
        obj, goal = self.instr
        if cfg.channel == "flat":
            return {"instr": torch.tensor([obj * 3 + goal], dtype=torch.long,
                                          device=self.device)}
        return {"obj": torch.tensor([obj], dtype=torch.long,
                                    device=self.device),
                "goal": torch.tensor([goal], dtype=torch.long,
                                     device=self.device)}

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
                                            stage, task, self._chan(),
                                            self.sampler)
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
