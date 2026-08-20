"""R1 model registry: pinned arm configs (design §3-§4) and construction.
Values here are design-pinned; changing one is an R1 amendment."""

from dataclasses import asdict, dataclass

import torch.nn as nn

from toy_wm.train.heads.act import ACTHead
from toy_wm.train.heads.dp import DPHead
from toy_wm.train.heads.l1 import L1Head
from toy_wm.train.trunk import Trunk

ACT_DIM = 3
HORIZON = 16       # T_p (diff D2)
EXEC_HORIZON = 8   # T_a (diff D3)


@dataclass(frozen=True)
class ModelConfig:
    arm: str
    horizon: int
    act_dim: int
    num_kp: int
    cond_dim: int
    dp_steps: int
    dp_kernel: int
    dp_time_dim: int
    act_d_model: int
    act_nhead: int
    act_layers: int
    act_ffn: int
    act_latent: int
    act_kl: float
    l1_hidden: int


def config_for(arm: str) -> ModelConfig:
    if arm not in ("dp", "act", "l1"):
        raise ValueError(f"unknown arm {arm!r}")
    return ModelConfig(
        arm=arm, horizon=HORIZON, act_dim=ACT_DIM, num_kp=32, cond_dim=128,
        dp_steps=100, dp_kernel=5, dp_time_dim=64,
        act_d_model=128, act_nhead=4, act_layers=2, act_ffn=256,
        act_latent=32, act_kl=10.0,
        l1_hidden=512,
    )


class PolicyModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.trunk = Trunk(num_kp=cfg.num_kp, cond_dim=cfg.cond_dim)
        if cfg.arm == "dp":
            self.head = DPHead(cfg.act_dim, cfg.horizon, cfg.cond_dim,
                               cfg.dp_steps, cfg.dp_kernel, cfg.dp_time_dim)
        elif cfg.arm == "act":
            self.head = ACTHead(cfg.act_dim, cfg.horizon, cfg.num_kp,
                                cfg.act_d_model, cfg.act_nhead, cfg.act_layers,
                                cfg.act_ffn, cfg.act_latent, cfg.act_kl)
        else:
            self.head = L1Head(cfg.act_dim, cfg.horizon, cfg.cond_dim,
                               cfg.l1_hidden)

    def loss(self, batch: dict, gen) -> "torch.Tensor":
        feats = self.trunk(batch["obs_t"], batch["obs_tm1"], batch["proprio"])
        if self.cfg.arm == "dp":
            return self.head.loss(feats["cond"], batch["chunks"],
                                  batch["valid"], gen)
        if self.cfg.arm == "act":
            return self.head.loss(feats, batch["proprio"], batch["chunks"],
                                  batch["valid"], gen)
        return self.head.loss(feats["cond"], batch["chunks"], batch["valid"])

    def sample_chunk(self, obs_t, obs_tm1, proprio, gen) -> "torch.Tensor":
        feats = self.trunk(obs_t, obs_tm1, proprio)
        if self.cfg.arm == "dp":
            return self.head.sample(feats["cond"], gen)
        if self.cfg.arm == "act":
            return self.head.sample(feats, proprio)
        return self.head.sample(feats["cond"])


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    return ModelConfig(**d)
