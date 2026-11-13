"""RLPolicy: an R6 checkpoint deployed exactly as it acts at train time
(toy_wm/rl/act.py) — frozen base (DDIM-10, N pinned draws per replan) +
critic target ensemble + edit actor, OTF argmax of min-2 target Q, execute
the first 8 steps, replan. Differences from train-time acting, by design:
the edit is the MEAN (beta * tanh(mu)), never sampled (no exploration
noise); draw/edit/head-pair seeds use tag "eval" (or "eval/<noise_salt>")
instead of the run tag. Grip is binarized >0.5 at execution exactly as
CheckpointPolicy does; dx,dz are clipped (as the rollout engine also does).

Pixels + proprio only: the rollout engine dispatches PixelPolicy.act_pixels.
Plugs into collect.py as policy "rl:<checkpoint_path>" (ddim10 only).
"""

import numpy as np
import torch

from toy_wm.rl.act import act_batch
from toy_wm.rl.base import BaseProposer, draw_prefix, model_from_state
from toy_wm.rl.nets import exec_window
from toy_wm.rl.trainer import CKPT_KIND, build_agent
from toy_wm.teachers.base import PHASE_NONE, PixelPolicy


def eval_tag(noise_salt: str) -> str:
    return "eval" if not noise_salt else f"eval/{noise_salt}"


class RLPolicy(PixelPolicy):
    def __init__(self, agent, base: BaseProposer, device: str,
                 seed_path: str, tag: str, edit_scale: float):
        self.agent = agent.eval()
        self.base = base
        self.device = device
        self.seed_path = seed_path
        self.tag = tag
        self.edit_scale = edit_scale
        self.buffer = []
        self.prev_frame = None
        self.replan_count = 0
        self.last_q = None

    @classmethod
    def from_file(cls, path: str, device: str, seed_path: str,
                  noise_salt: str, edit_scale):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("kind") != CKPT_KIND:
            raise ValueError(f"{path} is not an R6 RL checkpoint")
        meta = ck["agent_meta"]
        agent = build_agent(meta, device)
        agent.critic.load_state_dict(ck["critic"])
        agent.critic_target.load_state_dict(ck["critic_target"])
        if agent.actor is not None:
            agent.actor.load_state_dict(ck["actor"])
        model = model_from_state(ck["base"]["config"], ck["base"]["state"],
                                 device)
        base = BaseProposer(model, device, meta["n_draws"])
        if edit_scale is None:
            if "deploy_edit_scale" not in meta:
                raise KeyError(f"{path}: agent_meta has no 'deploy_edit_scale'"
                               " and no explicit edit scale was passed")
            edit_scale = meta["deploy_edit_scale"]
        return cls(agent, base, device, seed_path, eval_tag(noise_salt),
                   float(edit_scale))

    def _replan(self, frame: np.ndarray, proprio: np.ndarray) -> None:
        prev = self.prev_frame if self.prev_frame is not None else frame
        r = self.replan_count
        draws = self.base.draws(frame[None], prev[None], proprio[None],
                                [draw_prefix(self.tag, self.seed_path, r)])
        chosen, _idx, q, _nc = act_batch(
            self.agent, frame[None], prev[None], proprio[None], draws,
            self.tag, [self.seed_path], [r], False, self.device,
            self.edit_scale)
        ex = exec_window(chosen)[0].cpu().numpy().astype(np.float32)
        self.last_q = float(q[0])
        self.replan_count += 1
        self.buffer = [ex[i] for i in range(ex.shape[0])]

    def act_pixels(self, frame: np.ndarray, proprio: np.ndarray) -> tuple:
        if not self.buffer:
            self._replan(frame, proprio)
        self.prev_frame = frame
        return self.buffer.pop(0).copy(), PHASE_NONE
