"""Model registry: pinned config and construction (R1 design §3-§4; R4.5
§3 for the ssm_aux trunk). Values here are design-pinned; changing one is
an amendment.

One arm survives the 2026-11-10 cleanup: the dp head (DDPM-100 train,
DDIM-10 deploy) on the keypoint trunk, trunk "ssm" or "ssm_aux". The R1-R4
alternatives (act / l1 heads, task / stage tokens, R4 instruction
channels, the ssm_feat trunk) were deleted; checkpoints that used them
fail loudly in config_from_dict (check out REMOVED_FEATURES_COMMIT)."""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from toy_wm.train.heads.dp import DPHead
from toy_wm.train.trunk import Trunk

ACT_DIM = 3
EXEC_HORIZON = 8   # T_a (diff D3)
AUX_W = 0.1        # ssm_aux reconstruction weight (R4.5 §3, pinned)

ARMS = ("dp",)
TRUNKS = ("ssm", "ssm_aux")
SAMPLERS = ("ddpm100", "ddim10")

REMOVED_FEATURES_COMMIT = "13b0256"
# Legacy config fields of deleted features, accepted ONLY at the value
# that made them inert (pre-cleanup checkpoints, e.g. the R3 united_nt
# base, carry them). Any other value means the checkpoint used the
# feature -> refuse.
_LEGACY_INERT = {"stage_token": False, "task_token": False,
                 "channel": "none"}
# Legacy fields that are inert whenever the features above are off
# (dropout rates of an absent token/channel) or the arm is dp (the act/l1
# head hyperparameters): dropped on load whatever their value.
_LEGACY_DROPPED = ("stage_dropout", "channel_dropout", "act_d_model",
                   "act_nhead", "act_layers", "act_ffn", "act_latent",
                   "act_kl", "l1_hidden")


@dataclass(frozen=True)
class ModelConfig:
    arm: str
    trunk: str
    horizon: int
    act_dim: int
    num_kp: int
    cond_dim: int
    dp_steps: int
    dp_kernel: int
    dp_time_dim: int


def config_for(arm: str, horizon: int, trunk: str) -> ModelConfig:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if trunk not in TRUNKS:
        raise ValueError(f"unknown trunk {trunk!r}")
    return ModelConfig(
        arm=arm, trunk=trunk, horizon=horizon, act_dim=ACT_DIM, num_kp=32,
        cond_dim=128, dp_steps=100, dp_kernel=5, dp_time_dim=64,
    )


def _removed(field: str, value) -> ValueError:
    return ValueError(
        f"checkpoint was trained with removed feature {field}={value!r}; "
        f"check out commit {REMOVED_FEATURES_COMMIT} to use it")


class PolicyModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.trunk = Trunk(num_kp=cfg.num_kp, cond_dim=cfg.cond_dim)
        # ssm_aux (R4.5 B10 candidate b): attribute-reconstruction head
        # on the cond vector, trained jointly (weight AUX_W), discarded
        # at deploy. Targets per slot: present, x0, goal_x, shape.
        self.aux_head = nn.Sequential(
            nn.Linear(cfg.cond_dim, 64), nn.ReLU(), nn.Linear(64, 8)) \
            if cfg.trunk == "ssm_aux" else None
        self.head = DPHead(cfg.act_dim, cfg.horizon, cfg.cond_dim,
                           cfg.dp_steps, cfg.dp_kernel, cfg.dp_time_dim)

    def loss(self, batch: dict, gen) -> torch.Tensor:
        feats = self.trunk(batch["obs_t"], batch["obs_tm1"], batch["proprio"])
        main = self.head.loss(feats["cond"], batch["chunks"], batch["valid"],
                              gen)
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

    def sample_chunk(self, obs_t, obs_tm1, proprio, gen,
                     sampler) -> torch.Tensor:
        """sampler in SAMPLERS."""
        if sampler not in SAMPLERS:
            raise ValueError(f"unknown sampler {sampler!r}")
        cond = self.trunk(obs_t, obs_tm1, proprio)["cond"]
        if sampler == "ddim10":
            return self.head.sample_ddim(cond, gen, 10)
        return self.head.sample(cond, gen)


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    """Versioned load. Pre-cleanup checkpoints carry fields of deleted
    features: accepted only at their inert values, then dropped. Older
    checkpoints predate the trunk field (-> "ssm")."""
    d = dict(d)
    for field, inert in _LEGACY_INERT.items():
        if field in d:
            v = d.pop(field)
            if v != inert:
                raise _removed(field, v)
    for field in _LEGACY_DROPPED:
        d.pop(field, None)
    if d.get("arm") not in ARMS:
        raise _removed("arm", d.get("arm"))
    d.setdefault("trunk", "ssm")
    if d["trunk"] not in TRUNKS:
        raise _removed("trunk", d["trunk"])
    return ModelConfig(**d)
