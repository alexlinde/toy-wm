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

# R4 channels (design §5, §7). NULL rows are TRAINED via channel
# dropout — the R3 untrained-NULL confound is closed by construction.
CHANNELS = ("none", "flat", "comp", "tape")
INSTR_NULL = 6       # flat: 6 instructions + NULL
OBJ_NULL = 2         # comp object slot: 2 + NULL
GOAL_NULL = 3        # comp goal slot: 3 + NULL
CHANNEL_EMB_DIM = 16
TAPE_DIM = 32
TAPE_K = 8           # (obs, action) pairs per tape
AUX_W = 0.1          # ssm_aux reconstruction weight (R4.5 §3, pinned)


@dataclass(frozen=True)
class ModelConfig:
    arm: str
    stage_token: bool
    stage_dropout: float
    task_token: bool
    channel: str
    channel_dropout: float
    trunk: str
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


SAMPLERS = ("ddpm100", "ddim10")


def config_for(arm: str, stage_token: bool, stage_dropout: float,
               horizon: int, task_token: bool, channel: str,
               channel_dropout: float, trunk: str) -> ModelConfig:
    if arm not in ("dp", "act", "l1"):
        raise ValueError(f"unknown arm {arm!r}")
    if stage_token and arm == "act":
        raise ValueError("stage_token is not plumbed for the act arm")
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}")
    if channel != "none" and (arm == "act" or task_token):
        raise ValueError("R4 channels require arm in (dp, l1), no task token")
    if trunk not in ("ssm", "ssm_feat", "ssm_aux"):
        raise ValueError(f"unknown trunk {trunk!r}")
    return ModelConfig(
        arm=arm, stage_token=stage_token, stage_dropout=stage_dropout,
        task_token=task_token, channel=channel,
        channel_dropout=channel_dropout, trunk=trunk,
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
        self.trunk = Trunk(num_kp=cfg.num_kp, cond_dim=cfg.cond_dim,
                           variant="ssm_feat" if cfg.trunk == "ssm_feat"
                           else "ssm")
        # ssm_aux (R4.5 B10 candidate b): attribute-reconstruction head
        # on the cond vector, trained jointly (weight AUX_W), discarded
        # at deploy. Targets per slot: present, x0, goal_x, shape.
        self.aux_head = nn.Sequential(
            nn.Linear(cfg.cond_dim, 64), nn.ReLU(), nn.Linear(64, 8)) \
            if cfg.trunk == "ssm_aux" else None
        import torch
        self.stage_emb = nn.Embedding(3, STAGE_EMB_DIM) if cfg.stage_token \
            else None
        self.task_emb = nn.Embedding(4, TASK_EMB_DIM) if cfg.task_token \
            else None
        # R4 instruction channels (design §5, §7)
        self.instr_emb = nn.Embedding(INSTR_NULL + 1, CHANNEL_EMB_DIM) \
            if cfg.channel == "flat" else None
        self.obj_emb = nn.Embedding(OBJ_NULL + 1, CHANNEL_EMB_DIM) \
            if cfg.channel == "comp" else None
        self.goal_emb = nn.Embedding(GOAL_NULL + 1, CHANNEL_EMB_DIM) \
            if cfg.channel == "comp" else None
        if cfg.channel == "tape":
            self.tape_frame_mlp = nn.Sequential(
                nn.Linear(2 * cfg.num_kp + ACT_DIM, 64), nn.ReLU())
            self.tape_proj = nn.Linear(64, TAPE_DIM)
        else:
            self.tape_frame_mlp = None
            self.tape_proj = None
        chan_dim = {"none": 0, "flat": CHANNEL_EMB_DIM,
                    "comp": 2 * CHANNEL_EMB_DIM, "tape": TAPE_DIM}[cfg.channel]
        head_cond = cfg.cond_dim + (STAGE_EMB_DIM if cfg.stage_token else 0) \
            + (TASK_EMB_DIM if cfg.task_token else 0) + chan_dim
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

    def encode_tape(self, tape_obs, tape_act) -> "torch.Tensor":
        """tape_obs: float [B, K, 3, 64, 64] (normed); tape_act: float
        [B, K, 3] -> [B, TAPE_DIM]. Frames go through the SHARED trunk
        conv+keypoints (design §7: minimal encoder, mean-pooled)."""
        import torch
        B, K = tape_obs.shape[0], tape_obs.shape[1]
        flat = tape_obs.reshape(B * K, *tape_obs.shape[2:])
        kp = self.trunk.ssm(self.trunk.conv(flat))        # [B*K, num_kp, 2]
        kp = kp.reshape(B, K, -1)                          # [B, K, 2*num_kp]
        per = self.tape_frame_mlp(torch.cat([kp, tape_act], dim=-1))
        return self.tape_proj(per.mean(dim=1))

    def _chan_cond(self, cond, chan, gen, train: bool):
        """Append the R4 instruction-channel embedding. chan is a dict
        (or None = NULL channel at eval): flat -> {'instr'}; comp ->
        {'obj', 'goal'}; tape -> {'tape_obs', 'tape_act'}. Channel
        dropout to the NULL row / zero tape is applied at train time."""
        import torch
        B, dev = cond.shape[0], cond.device
        p = self.cfg.channel_dropout

        def drop(ids, null_v):
            if train and p > 0.0:
                u = torch.rand(ids.shape, generator=gen, device=dev)
                ids = torch.where(u < p, torch.full_like(ids, null_v), ids)
            return ids

        if self.cfg.channel == "flat":
            ids = torch.full((B,), INSTR_NULL, dtype=torch.long, device=dev) \
                if chan is None else chan["instr"].long().clamp(0, INSTR_NULL)
            return torch.cat([cond, self.instr_emb(drop(ids, INSTR_NULL))],
                             dim=-1)
        if self.cfg.channel == "comp":
            if chan is None:
                obj = torch.full((B,), OBJ_NULL, dtype=torch.long, device=dev)
                goal = torch.full((B,), GOAL_NULL, dtype=torch.long,
                                  device=dev)
            else:
                obj = chan["obj"].long().clamp(0, OBJ_NULL)
                goal = chan["goal"].long().clamp(0, GOAL_NULL)
            return torch.cat([cond, self.obj_emb(drop(obj, OBJ_NULL)),
                              self.goal_emb(drop(goal, GOAL_NULL))], dim=-1)
        if self.cfg.channel == "tape":
            if chan is None:
                vec = torch.zeros((B, TAPE_DIM), device=dev)
            else:
                vec = self.encode_tape(chan["tape_obs"], chan["tape_act"])
                if train and p > 0.0:
                    u = torch.rand((B, 1), generator=gen, device=dev)
                    vec = torch.where(u < p, torch.zeros_like(vec), vec)
            return torch.cat([cond, vec], dim=-1)
        return cond

    def _cond(self, feats, stage, task, chan, gen, train: bool):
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
        return self._chan_cond(cond, chan, gen, train)

    def _chan_from_batch(self, batch: dict):
        if self.cfg.channel == "none":
            return None
        if self.cfg.channel == "flat":
            return {"instr": batch["instr"]}
        if self.cfg.channel == "comp":
            return {"obj": batch["obj_slot"], "goal": batch["goal_slot"]}
        return {"tape_obs": batch["tape_obs"], "tape_act": batch["tape_act"]}

    def loss(self, batch: dict, gen) -> "torch.Tensor":
        import torch
        feats = self.trunk(batch["obs_t"], batch["obs_tm1"], batch["proprio"])
        cond = self._cond(feats, batch.get("stage"), batch.get("task"),
                          self._chan_from_batch(batch), gen, True)
        if self.cfg.arm == "dp":
            main = self.head.loss(cond, batch["chunks"], batch["valid"], gen)
        elif self.cfg.arm == "act":
            main = self.head.loss(feats, batch["proprio"], batch["chunks"],
                                  batch["valid"], gen)
        else:
            main = self.head.loss(cond, batch["chunks"], batch["valid"])
        if self.aux_head is not None and "aux" in batch:
            tgt = batch["aux"]                       # [B, 8]
            pred = self.aux_head(feats["cond"])
            present = tgt[:, 0::4]                   # [B, 2]
            l1 = ((pred[:, 1::4] - tgt[:, 1::4]).abs()
                  + (pred[:, 2::4] - tgt[:, 2::4]).abs()) * present
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                pred[:, 3::4], tgt[:, 3::4], reduction="none") * present
            denom = present.sum().clamp(min=1.0)
            main = main + AUX_W * ((l1.sum() + bce.sum()) / denom)
        return main

    def sample_chunk(self, obs_t, obs_tm1, proprio, gen, stage, task,
                     chan, sampler) -> "torch.Tensor":
        """sampler in SAMPLERS; ddim10 is dp-only and fails loudly else."""
        if sampler not in SAMPLERS:
            raise ValueError(f"unknown sampler {sampler!r}")
        if sampler != "ddpm100" and self.cfg.arm != "dp":
            raise ValueError(f"sampler {sampler!r} requires the dp head, "
                             f"got arm {self.cfg.arm!r}")
        feats = self.trunk(obs_t, obs_tm1, proprio)
        cond = self._cond(feats, stage, task, chan, gen, False)
        if self.cfg.arm == "dp":
            if sampler == "ddim10":
                return self.head.sample_ddim(cond, gen, 10)
            return self.head.sample(cond, gen)
        if self.cfg.arm == "act":
            return self.head.sample(feats, proprio)
        return self.head.sample(cond)


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    # versioned migration: older checkpoints predate newer fields
    d = dict(d)
    if "stage_token" not in d:
        d["stage_token"] = False
        d["stage_dropout"] = 0.0
    if "task_token" not in d:
        d["task_token"] = False
    if "channel" not in d:
        d["channel"] = "none"
        d["channel_dropout"] = 0.0
    if "trunk" not in d:
        d["trunk"] = "ssm"
    return ModelConfig(**d)
