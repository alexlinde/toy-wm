"""Model registry: pinned config and construction (R1 design §3-§4; R4.5
§3 for the ssm_aux trunk). Values here are design-pinned; changing one is
an amendment.

One arm survives the 2026-11-10 cleanup: the dp head (DDPM-100 train,
DDIM-10 deploy) on the keypoint trunk, trunk "ssm" or "ssm_aux". The R1-R4
alternatives (act / l1 heads, task / stage tokens, R4 instruction
channels, the ssm_feat trunk) were deleted; config_from_dict is strict,
so checkpoints that used them fail loudly (commit 13b0256 has them).

Instruction tokens (ModelConfig.instr, 2026-11-13): "none" = the marker-
era model, byte-identical to before; "late" = the instruction ids
[obj1, goal1, obj2, goal2] are embedded (obj table 3x16, goal table 4x16,
shared by both pairs) into a 64-d vector concatenated to the trunk's cond
before the diffusion head; "film" = "late" plus FiLM of the trunk's three
conv blocks by the same vector (zero-init, so it starts equal to "late").
instr != "none" uses the instruction-independent aux target
(aux_targets_instr)."""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from toy_wm.train.dataset import (AUX_DIM_GROUND, AUX_DIM_INSTR, INSTR_LEN,
                                  N_GOAL_IDS,
                                  N_OBJ_IDS)
from toy_wm.train.heads.dp import DPHead
from toy_wm.train.trunk import Trunk

ACT_DIM = 3
EXEC_HORIZON = 8   # T_a (diff D3)
AUX_W = 0.1        # ssm_aux reconstruction weight (R4.5 §3, pinned)

ARMS = ("dp",)
TRUNKS = ("ssm", "ssm_aux")
SAMPLERS = ("ddpm100", "ddim10")
INSTR_MODES = ("none", "late", "film", "filmg")
FILM_MODES = ("film", "filmg")
INSTR_EMB = 16                 # per-token embedding width
INSTR_VEC = INSTR_LEN * INSTR_EMB   # 64-d instruction vector
AUX_DIM = 8                    # instr == "none" aux target (aux_targets)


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
        instr=instr,
    )


class InstrEncoder(nn.Module):
    """ids int64 [B, 4] = [obj1, goal1, obj2, goal2] -> [B, 64]: the four
    embeddings concatenated; both pairs share the two tables."""

    def __init__(self):
        super().__init__()
        self.obj_emb = nn.Embedding(N_OBJ_IDS, INSTR_EMB)
        self.goal_emb = nn.Embedding(N_GOAL_IDS, INSTR_EMB)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.dim() != 2 or ids.shape[1] != INSTR_LEN:
            raise ValueError(f"instr ids must be [B, {INSTR_LEN}], got "
                             f"{tuple(ids.shape)}")
        ids = ids.long()
        return torch.cat([self.obj_emb(ids[:, 0]), self.goal_emb(ids[:, 1]),
                          self.obj_emb(ids[:, 2]), self.goal_emb(ids[:, 3])],
                         dim=-1)


class PolicyModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.instr not in INSTR_MODES:
            raise ValueError(f"unknown instr mode {cfg.instr!r}")
        # instr == "none" must build exactly the pre-instruction module:
        # same parameters, same creation order (seeded-init parity), same
        # state-dict keys. New modules are created only for instr modes.
        self.trunk = Trunk(num_kp=cfg.num_kp, cond_dim=cfg.cond_dim,
                           film_dim=INSTR_VEC if cfg.instr in FILM_MODES else 0)
        # ssm_aux (R4.5 B10 candidate b): attribute-reconstruction head
        # on the cond vector, trained jointly (weight AUX_W), discarded
        # at deploy. instr none: per slot present, x0, goal_x, shape (8);
        # instr modes: aux_targets_instr layout (12, no goal_x).
        # "filmg" adds the instruction-grounded targets (aux_targets_ground).
        aux_dim = AUX_DIM if cfg.instr == "none" else AUX_DIM_INSTR
        if cfg.instr == "filmg":
            aux_dim += AUX_DIM_GROUND
        self.aux_head = nn.Sequential(
            nn.Linear(cfg.cond_dim, 64), nn.ReLU(), nn.Linear(64, aux_dim)) \
            if cfg.trunk == "ssm_aux" else None
        head_cond = cfg.cond_dim + (0 if cfg.instr == "none" else INSTR_VEC)
        self.head = DPHead(cfg.act_dim, cfg.horizon, head_cond,
                           cfg.dp_steps, cfg.dp_kernel, cfg.dp_time_dim)
        if cfg.instr != "none":
            self.instr_enc = InstrEncoder()

    def encode(self, obs_t, obs_tm1, proprio, instr) -> dict:
        """-> {"cond": trunk cond, "head_cond": what the head conditions
        on, "pfeat"}. instr: int64 [B, 4] ids for instr != "none" (None
        raises), None for instr == "none" (ids raise)."""
        if self.cfg.instr == "none":
            if instr is not None:
                raise ValueError("instr='none' model was given instruction "
                                 "ids")
            feats = self.trunk(obs_t, obs_tm1, proprio, None)
            return {**feats, "head_cond": feats["cond"]}
        if instr is None:
            raise ValueError(f"instr={self.cfg.instr!r} model requires "
                             "instruction ids (got None)")
        ivec = self.instr_enc(instr)
        feats = self.trunk(obs_t, obs_tm1, proprio,
                           ivec if self.cfg.instr in FILM_MODES else None)
        return {**feats,
                "head_cond": torch.cat([feats["cond"], ivec], dim=-1)}

    def loss(self, batch: dict, gen) -> torch.Tensor:
        """batch["instr"] is read only by instr != "none" models (the
        dataset always carries it)."""
        instr = None if self.cfg.instr == "none" else batch["instr"]
        feats = self.encode(batch["obs_t"], batch["obs_tm1"],
                            batch["proprio"], instr)
        main = self.head.loss(feats["head_cond"], batch["chunks"],
                              batch["valid"], gen)
        if self.aux_head is not None and self.cfg.instr != "none":
            pred = self.aux_head(feats["cond"])
            main = main + AUX_W * self._aux_loss_instr(
                pred[:, :AUX_DIM_INSTR], batch["aux_instr"])
            if self.cfg.instr == "filmg":
                tg = batch["aux_ground"]             # [B, 6]
                pg = pred[:, AUX_DIM_INSTR:]
                pm = tg[:, 0::3]                     # [B, 2] pair present
                l1g = ((pg[:, 1::3] - tg[:, 1::3]).abs()
                       + (pg[:, 2::3] - tg[:, 2::3]).abs()) * pm
                main = main + AUX_W * l1g.sum() / pm.sum().clamp(min=1.0)
        elif self.aux_head is not None and "aux" in batch:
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

    @staticmethod
    def _aux_loss_instr(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """aux_targets_instr layout: [:6] 2 slots x (present, x0n, block),
        [6:] 3 landmarks x (present, xn). Present entries are masks (not
        predicted): L1 on x0/landmark x, BCE on block, mean over present."""
        sp = tgt[:, 0:6:3]                           # [B, 2] slot present
        l1 = (pred[:, 1:6:3] - tgt[:, 1:6:3]).abs() * sp
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            pred[:, 2:6:3], tgt[:, 2:6:3], reduction="none") * sp
        lp = tgt[:, 6::2]                            # [B, 3] landmark present
        l1_lm = (pred[:, 7::2] - tgt[:, 7::2]).abs() * lp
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
    instr. ONE deliberate allowance: a MISSING `instr` key reads as
    "none" (every checkpoint before 2026-11-13, incl. the deployed ones,
    predates the key)."""
    if "instr" not in d:
        d = {**d, "instr": "none"}
    cfg = ModelConfig(**d)
    if cfg.arm not in ARMS:
        raise ValueError(f"unknown arm {cfg.arm!r}")
    if cfg.trunk not in TRUNKS:
        raise ValueError(f"unknown trunk {cfg.trunk!r}")
    if cfg.instr not in INSTR_MODES:
        raise ValueError(f"unknown instr mode {cfg.instr!r}")
    return cfg
