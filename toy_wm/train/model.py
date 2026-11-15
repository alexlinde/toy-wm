"""Model registry: pinned config and construction (R1 design §3-§4; R4.5
§3 for the ssm_aux trunk). Values here are design-pinned; changing one is
an amendment.

One arm survives the 2026-11-10 cleanup: the dp head (DDPM-100 train,
DDIM-10 deploy) on the keypoint trunk, trunk "ssm" or "ssm_aux". The R1-R4
alternatives (act / l1 heads, task / stage tokens, R4 instruction
channels, the ssm_feat trunk) were deleted; config_from_dict is strict,
so checkpoints that used them fail loudly (commit 13b0256 has them).

Instruction tokens (ModelConfig.instr; world v5, single instruction): the
ids [object colour, destination] are embedded (object table 5x32,
destination table 6x32, NULL rows included) into a 64-d vector (the
width R7c used for its four 16-d tokens) that is concatenated to the
trunk's cond before the diffusion head AND drives FiLM of the trunk's
four conv blocks (zero-init). "film" uses the instruction-independent
aux target (aux_targets_instr); "filmg" adds the instruction-grounded
aux target (aux_targets_ground).

ModelConfig.obs_px records the observation resolution the model was built
for (world v4: raster.OBS_PX = 128); config_from_dict refuses a config
without it or with another value, so a pre-v4 (64 px) checkpoint fails
loudly at load."""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from toy_wm.train.dataset import (AUX_DIM_GROUND, AUX_DIM_INSTR, AUX_OBJ_END,
                                  INSTR_LEN, N_DEST_IDS, N_OBJ_IDS)
from toy_wm.train.heads.dp import DPHead
from toy_wm.train.trunk import Trunk
from toy_wm.world.raster import OBS_PX

ACT_DIM = 3
EXEC_HORIZON = 8   # T_a (diff D3)
AUX_W = 0.1        # ssm_aux reconstruction weight (R4.5 §3, pinned)

ARMS = ("dp",)
TRUNKS = ("ssm", "ssm_aux")
SAMPLERS = ("ddpm100", "ddim10")
INSTR_MODES = ("film", "filmg")
INSTR_EMB = 32                 # per-token embedding width
INSTR_VEC = INSTR_LEN * INSTR_EMB   # 64-d instruction vector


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
    instr: str                 # INSTR_MODES
    obs_px: int                # observation side the model was built for


def config_for(arm: str, horizon: int, trunk: str, instr: str) -> ModelConfig:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if trunk not in TRUNKS:
        raise ValueError(f"unknown trunk {trunk!r}")
    if instr not in INSTR_MODES:
        raise ValueError(f"unknown instr mode {instr!r}")
    return ModelConfig(
        arm=arm, trunk=trunk, horizon=horizon, act_dim=ACT_DIM, num_kp=32,
        cond_dim=128, dp_steps=100, dp_kernel=5, dp_time_dim=64,
        instr=instr, obs_px=OBS_PX,
    )


class InstrEncoder(nn.Module):
    """ids int64 [B, 2] = [object colour, destination] -> [B, 64]: the two
    embeddings concatenated."""

    def __init__(self):
        super().__init__()
        self.obj_emb = nn.Embedding(N_OBJ_IDS, INSTR_EMB)
        self.dest_emb = nn.Embedding(N_DEST_IDS, INSTR_EMB)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.dim() != 2 or ids.shape[1] != INSTR_LEN:
            raise ValueError(f"instr ids must be [B, {INSTR_LEN}], got "
                             f"{tuple(ids.shape)}")
        ids = ids.long()
        return torch.cat([self.obj_emb(ids[:, 0]), self.dest_emb(ids[:, 1])],
                         dim=-1)


class PolicyModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.instr not in INSTR_MODES:
            raise ValueError(f"unknown instr mode {cfg.instr!r}")
        if cfg.obs_px != OBS_PX:
            raise ValueError(f"model config obs_px {cfg.obs_px} != this "
                             f"world's OBS_PX {OBS_PX}")
        self.trunk = Trunk(num_kp=cfg.num_kp, cond_dim=cfg.cond_dim,
                           film_dim=INSTR_VEC, ssm_grid=cfg.obs_px // 8)
        # ssm_aux (R4.5 B10 candidate b): attribute-reconstruction head
        # on the cond vector, trained jointly (weight AUX_W), discarded
        # at deploy. Layout: aux_targets_instr (22); "filmg" adds the
        # instruction-grounded targets (aux_targets_ground).
        aux_dim = AUX_DIM_INSTR
        if cfg.instr == "filmg":
            aux_dim += AUX_DIM_GROUND
        self.aux_head = nn.Sequential(
            nn.Linear(cfg.cond_dim, 64), nn.ReLU(), nn.Linear(64, aux_dim)) \
            if cfg.trunk == "ssm_aux" else None
        self.head = DPHead(cfg.act_dim, cfg.horizon,
                           cfg.cond_dim + INSTR_VEC,
                           cfg.dp_steps, cfg.dp_kernel, cfg.dp_time_dim)
        self.instr_enc = InstrEncoder()

    def encode(self, obs_t, obs_tm1, proprio, instr) -> dict:
        """-> {"cond": trunk cond, "head_cond": what the head conditions
        on, "pfeat"}. instr: int64 [B, 2] ids (None raises)."""
        if instr is None:
            raise ValueError("the model requires instruction ids (got None)")
        ivec = self.instr_enc(instr)
        feats = self.trunk(obs_t, obs_tm1, proprio, ivec)
        return {**feats,
                "head_cond": torch.cat([feats["cond"], ivec], dim=-1)}

    def loss(self, batch: dict, gen) -> torch.Tensor:
        feats = self.encode(batch["obs_t"], batch["obs_tm1"],
                            batch["proprio"], batch["instr"])
        main = self.head.loss(feats["head_cond"], batch["chunks"],
                              batch["sup"], gen)
        if self.aux_head is not None:
            pred = self.aux_head(feats["cond"])
            main = main + AUX_W * self._aux_loss_instr(
                pred[:, :AUX_DIM_INSTR], batch["aux_instr"])
            if self.cfg.instr == "filmg":
                tg = batch["aux_ground"]             # [B, 3]
                pg = pred[:, AUX_DIM_INSTR:]
                pm = tg[:, 0]                        # [B] present
                l1g = ((pg[:, 1] - tg[:, 1]).abs()
                       + (pg[:, 2] - tg[:, 2]).abs()) * pm
                main = main + AUX_W * l1g.sum() / pm.sum().clamp(min=1.0)
        return main

    @staticmethod
    def _aux_loss_instr(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """aux_targets_instr layout (dataset.py): [:12] 4 object colours x
        (present, x0n, block), [12:] 5 landmarks (4 tile colours, pedestal)
        x (present, xn). Present entries are masks (not predicted): L1 on
        x0/landmark x, BCE on block, mean over present."""
        e = AUX_OBJ_END
        sp = tgt[:, 0:e:3]                           # [B, 4] colour present
        l1 = (pred[:, 1:e:3] - tgt[:, 1:e:3]).abs() * sp
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            pred[:, 2:e:3], tgt[:, 2:e:3], reduction="none") * sp
        lp = tgt[:, e::2]                            # [B, 5] landmark present
        l1_lm = (pred[:, e + 1::2] - tgt[:, e + 1::2]).abs() * lp
        denom = (sp.sum() + lp.sum()).clamp(min=1.0)
        return (l1.sum() + bce.sum() + l1_lm.sum()) / denom

    def sample_chunk(self, obs_t, obs_tm1, proprio, instr, gen,
                     sampler) -> torch.Tensor:
        """sampler in SAMPLERS; instr as in encode()."""
        if sampler not in SAMPLERS:
            raise ValueError(f"unknown sampler {sampler!r}")
        cond = self.encode(obs_t, obs_tm1, proprio, instr)["head_cond"]
        if sampler == "ddim10":
            return self.head.sample_ddim(cond, gen, 10)
        return self.head.sample(cond, gen)


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    """Strict load: the dict must carry exactly the ModelConfig fields
    (unknown or missing fields raise TypeError) with a live arm/trunk/
    instr, made for this world's observation size (no obs_px: the
    checkpoint predates world v4 and is refused; there is no
    compatibility path)."""
    if "obs_px" not in d:
        raise ValueError("checkpoint config has no obs_px: it predates "
                         f"world v4 ({OBS_PX} px observations) and cannot "
                         "be loaded; retrain at world v4")
    if d["obs_px"] != OBS_PX:
        raise ValueError(f"checkpoint was made for {d['obs_px']} px "
                         f"observations; this world renders {OBS_PX} px")
    cfg = ModelConfig(**d)
    if cfg.arm not in ARMS:
        raise ValueError(f"unknown arm {cfg.arm!r}")
    if cfg.trunk not in TRUNKS:
        raise ValueError(f"unknown trunk {cfg.trunk!r}")
    if cfg.instr not in INSTR_MODES:
        raise ValueError(f"unknown instr mode {cfg.instr!r}")
    return cfg
