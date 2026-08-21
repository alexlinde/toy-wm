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


STAGE_NULL = 2       # embedding row for "no stage token" (pi0.7 form)
STAGE_EMB_DIM = 16
TASK_NULL = 3        # embedding row for "no task token" (R3)
TASK_EMB_DIM = 16
TASK_IDS = {"push_to_goal": 0, "push_push_v1": 1, "pick_place_v1": 2}


@dataclass(frozen=True)
class ModelConfig:
    arm: str
    stage_token: bool
    stage_dropout: float
    task_token: bool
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


def config_for(arm: str, stage_token: bool, stage_dropout: float,
               horizon: int, task_token: bool) -> ModelConfig:
    if arm not in ("dp", "act", "l1"):
        raise ValueError(f"unknown arm {arm!r}")
    if stage_token and arm == "act":
        raise ValueError("stage_token is not plumbed for the act arm")
    return ModelConfig(
        arm=arm, stage_token=stage_token, stage_dropout=stage_dropout,
        task_token=task_token,
        horizon=horizon, act_dim=ACT_DIM, num_kp=32, cond_dim=128,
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
        import torch
        self.stage_emb = nn.Embedding(3, STAGE_EMB_DIM) if cfg.stage_token \
            else None
        self.task_emb = nn.Embedding(4, TASK_EMB_DIM) if cfg.task_token \
            else None
        head_cond = cfg.cond_dim + (STAGE_EMB_DIM if cfg.stage_token else 0) \
            + (TASK_EMB_DIM if cfg.task_token else 0)
        if cfg.arm == "dp":
            self.head = DPHead(cfg.act_dim, cfg.horizon, head_cond,
                               cfg.dp_steps, cfg.dp_kernel, cfg.dp_time_dim)
        elif cfg.arm == "act":
            self.head = ACTHead(cfg.act_dim, cfg.horizon, cfg.num_kp,
                                cfg.act_d_model, cfg.act_nhead, cfg.act_layers,
                                cfg.act_ffn, cfg.act_latent, cfg.act_kl)
        else:
            self.head = L1Head(cfg.act_dim, cfg.horizon, head_cond,
                               cfg.l1_hidden)

    def _cond(self, feats, stage, task, gen, train: bool):
        import torch
        cond = feats["cond"]
        if self.cfg.task_token:
            if task is None:
                task = torch.full((cond.shape[0],), TASK_NULL,
                                  dtype=torch.long, device=cond.device)
            task = task.long().clamp(0, TASK_NULL)
            cond = torch.cat([cond, self.task_emb(task)], dim=-1)
        if self.cfg.stage_token:
            if stage is None:
                stage = torch.full((cond.shape[0],), STAGE_NULL,
                                   dtype=torch.long, device=cond.device)
            stage = stage.long().clamp(0, STAGE_NULL)
            stage = torch.where(stage > STAGE_NULL, STAGE_NULL, stage)
            if train and self.cfg.stage_dropout > 0.0:
                u = torch.rand(stage.shape, generator=gen, device=stage.device)
                stage = torch.where(u < self.cfg.stage_dropout,
                                    torch.full_like(stage, STAGE_NULL), stage)
            cond = torch.cat([cond, self.stage_emb(stage)], dim=-1)
        return cond

    def loss(self, batch: dict, gen) -> "torch.Tensor":
        feats = self.trunk(batch["obs_t"], batch["obs_tm1"], batch["proprio"])
        cond = self._cond(feats, batch.get("stage"), batch.get("task"),
                          gen, True)
        if self.cfg.arm == "dp":
            return self.head.loss(cond, batch["chunks"], batch["valid"], gen)
        if self.cfg.arm == "act":
            return self.head.loss(feats, batch["proprio"], batch["chunks"],
                                  batch["valid"], gen)
        return self.head.loss(cond, batch["chunks"], batch["valid"])

    def sample_chunk(self, obs_t, obs_tm1, proprio, gen, stage,
                     task) -> "torch.Tensor":
        feats = self.trunk(obs_t, obs_tm1, proprio)
        cond = self._cond(feats, stage, task, gen, False)
        if self.cfg.arm == "dp":
            return self.head.sample(cond, gen)
        if self.cfg.arm == "act":
            return self.head.sample(feats, proprio)
        return self.head.sample(cond)


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    # versioned migration: R1 checkpoints predate the stage-token fields
    d = dict(d)
    if "stage_token" not in d:
        d["stage_token"] = False
        d["stage_dropout"] = 0.0
    if "task_token" not in d:
        d["task_token"] = False
    return ModelConfig(**d)
