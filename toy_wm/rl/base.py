"""Frozen-base proposals (design §2.2, §3 "Candidates per replan", §8.2).

The R6 base is a frozen dp PolicyModel with EMA weights (loaded exactly as
CheckpointPolicy.from_file does) sampled with DDIM-10 eta=0, whose noise ->
chunk map is deterministic. N draws per replan, executed window = first 8
of the 16-step chunk.

PINNED DRAW SCHEME (the cache, RLPolicy and every test depend on it):
draw i at replan r of the episode with scene seed path SP under tag TAG is
    x_T = randn((3, 16), generator=CPU Generator seeded with
                 seed_from_path(f"sample/{TAG}/{SP}/{r}/{i}") & (2^63-1))
    chunk = DPHead._ddim_loop(x_T, cond(frame_t, frame_{t-1}, proprio_t), 10)
Noise is drawn on CPU and moved to the device, so the noise stream is
device-independent (only float rounding of the U-Net differs CPU vs CUDA).
TAG = the run tag during training (demo seeding included), "eval" (or
"eval/<noise_salt>") at deploy via RLPolicy.
"""

import torch

from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.train.model import EXEC_HORIZON, PolicyModel, config_from_dict
from toy_wm.rl.nets import ACT_DIM, MASK63
from toy_wm.world.rng import seed_from_path

N_DDIM = 10
MAX_ROWS = 4096   # draws decoded per U-Net call (memory bound, not semantics)


def load_base_model(path: str, device: str) -> tuple:
    """-> (PolicyModel in eval mode on device, raw config dict, state dict).
    EMA weights when present (CheckpointPolicy.from_file rule)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg_d = ckpt["config"]
    key = "ema_state" if ckpt.get("ema_state") is not None else "model_state"
    return model_from_state(cfg_d, ckpt[key], device), cfg_d, ckpt[key]


def model_from_state(cfg_d: dict, state: dict, device: str) -> PolicyModel:
    cfg = config_from_dict(cfg_d)
    if cfg.instr != "none":
        raise ValueError(f"instruction policies not supported here yet: "
                         f"the R6 RL base/critic has no instruction input "
                         f"(base instr={cfg.instr!r})")
    if cfg.arm != "dp":
        raise ValueError(f"R6 base must be a dp head, got arm {cfg.arm!r}")
    # ssm_aux (R7 B*/B*4, R4.5 t3_ssm_aux): the aux head is training-only;
    # it is loaded (strict) but never used: draws read trunk + head and the
    # critic encoder copies model.trunk only (the same Trunk class).
    if cfg.trunk not in ("ssm", "ssm_aux"):
        raise ValueError(f"R6 critic encoder copies an 'ssm' trunk; base "
                         f"trunk is {cfg.trunk!r}")
    model = PolicyModel(cfg)
    model.load_state_dict(state)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def draw_prefix(tag: str, seed_path: str, replan: int) -> str:
    return f"sample/{tag}/{seed_path}/{replan}"


def draw_noise(prefix: str, n_draws: int, horizon: int) -> torch.Tensor:
    """[N, 3, H] CPU noise for the N draws of one replan."""
    out = torch.empty((n_draws, ACT_DIM, horizon))
    for i in range(n_draws):
        g = torch.Generator(device="cpu")
        g.manual_seed(seed_from_path(f"{prefix}/{i}") & MASK63)
        out[i] = torch.randn((ACT_DIM, horizon), generator=g)
    return out


class BaseProposer:
    def __init__(self, model: PolicyModel, device: str, n_draws: int):
        if n_draws < 1:
            raise ValueError("n_draws must be >= 1")
        self.model = model
        self.device = device
        self.n_draws = n_draws
        self.horizon = model.cfg.horizon
        if self.horizon // 2 != EXEC_HORIZON:
            raise ValueError("R6 assumes predict 16 / execute 8")

    @torch.no_grad()
    def draws(self, frames_t, frames_tm1, proprio, prefixes: list) -> torch.Tensor:
        """frames_*: uint8 numpy/tensor [B,64,64,3]; proprio raw [B,4];
        prefixes: B draw prefixes (draw_prefix). -> continuous executed
        windows [B, N, 8, 3] on device (first 8 of each 16-chunk)."""
        B = len(prefixes)
        if B == 0:
            return torch.empty((0, self.n_draws, EXEC_HORIZON, ACT_DIM),
                               device=self.device)
        obs_t = norm_pixels(torch.as_tensor(frames_t).to(self.device))
        obs_tm1 = norm_pixels(torch.as_tensor(frames_tm1).to(self.device))
        prop = norm_proprio(torch.as_tensor(proprio).to(self.device))
        cond = self.model.encode(obs_t, obs_tm1, prop, None)["head_cond"]
        cond = cond.repeat_interleave(self.n_draws, dim=0)       # [B*N, c]
        noise = torch.cat([draw_noise(p, self.n_draws, self.horizon)
                           for p in prefixes]).to(self.device)   # [B*N,3,H]
        outs = []
        for s in range(0, B * self.n_draws, MAX_ROWS):
            outs.append(self.model.head._ddim_loop(
                noise[s:s + MAX_ROWS], cond[s:s + MAX_ROWS], N_DDIM))
        chunks = torch.cat(outs)                                 # [B*N,H,3]
        return chunks[:, :EXEC_HORIZON].reshape(
            B, self.n_draws, EXEC_HORIZON, ACT_DIM).contiguous()
