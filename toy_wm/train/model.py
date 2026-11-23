"""Model registry: pinned config and construction (R1 design §3-§4; R4.5
§3 for the ssm_aux trunk). Values here are design-pinned; changing one is
an amendment.

One recipe survives (R8 amendment #23 strip, 2026-11-15): the dp head
(DDPM-100 training schedule, DDIM-10 sampling) on the keypoint trunk with
the ssm_aux reconstruction head and grounded FiLM instruction
conditioning ("filmg"). The retired alternatives (act / l1 heads, the
plain "ssm" trunk, plain "film" conditioning, the DDPM-100 ancestral
sampler, task / stage tokens, R4 instruction channels, the ssm_feat trunk)
are deleted; git history has them. ModelConfig still records arm / trunk /
instr (checkpoints carry them) and config_from_dict refuses any value but
the surviving one, so a checkpoint of a retired variant fails loudly.

Instruction tokens (world v5, single instruction): the ids [object
colour, destination] are embedded (object table 5x32, destination table
N_DEST_IDS x32, NULL row last) into a 64-d vector that is concatenated to the
trunk's cond before the diffusion head AND drives FiLM of the trunk's four
conv blocks (zero-init). The aux head predicts the instruction-
independent targets (aux_targets_instr) and the instruction-grounded ones
(aux_targets_ground).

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

DDIM_STEPS = 10   # the sampler: DDIM, eta = 0, 10 steps over the 100-step schedule
ARM = "dp"        # the recorded config values of the one surviving recipe
TRUNK = "ssm_aux"
INSTR = "filmg"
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
    instr: str                 # INSTR
    obs_px: int                # observation side the model was built for


def config_for(horizon: int) -> ModelConfig:
    return ModelConfig(
        arm=ARM, trunk=TRUNK, horizon=horizon, act_dim=ACT_DIM, num_kp=32,
        cond_dim=128, dp_steps=100, dp_kernel=5, dp_time_dim=64,
        instr=INSTR, obs_px=OBS_PX,
    )


def _check_recipe(cfg: ModelConfig) -> None:
    for name, want in (("arm", ARM), ("trunk", TRUNK), ("instr", INSTR)):
        if getattr(cfg, name) != want:
            raise ValueError(f"model config {name}={getattr(cfg, name)!r}: "
                             f"only {want!r} survives (retired variant)")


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
        _check_recipe(cfg)
        if cfg.obs_px != OBS_PX:
            raise ValueError(f"model config obs_px {cfg.obs_px} != this "
                             f"world's OBS_PX {OBS_PX}")
        self.trunk = Trunk(num_kp=cfg.num_kp, cond_dim=cfg.cond_dim,
                           film_dim=INSTR_VEC, ssm_grid=cfg.obs_px // 8)
        # ssm_aux (R4.5 B10 candidate b): attribute-reconstruction head
        # on the cond vector, trained jointly (weight AUX_W), discarded
        # at deploy. Layout: aux_targets_instr (22) then the
        # instruction-grounded targets (aux_targets_ground, 3).
        self.aux_head = nn.Sequential(
            nn.Linear(cfg.cond_dim, 64), nn.ReLU(),
            nn.Linear(64, AUX_DIM_INSTR + AUX_DIM_GROUND))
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
        pred = self.aux_head(feats["cond"])
        main = main + AUX_W * self._aux_loss_instr(
            pred[:, :AUX_DIM_INSTR], batch["aux_instr"])
        tg = batch["aux_ground"]                     # [B, 3]
        pg = pred[:, AUX_DIM_INSTR:]
        pm = tg[:, 0]                                # [B] present
        l1g = ((pg[:, 1] - tg[:, 1]).abs()
               + (pg[:, 2] - tg[:, 2]).abs()) * pm
        main = main + AUX_W * l1g.sum() / pm.sum().clamp(min=1.0)
        return main

    def cotrain_ground_loss(self, obs_t, obs_tm1, proprio, instr,
                            ground) -> torch.Tensor:
        """R8 #38 grounding co-training term (unweighted): the trunk sees
        `instr` (a random instruction of the scene) and the aux head's two
        grounded outputs are fit to `ground` [B, 3] (that instruction's
        aux_targets_ground with the object x replaced by its CURRENT x at
        the frame; column 0 = present, always 1, not predicted). Mean over samples; no action loss."""
        feats = self.encode(obs_t, obs_tm1, proprio, instr)
        pg = self.aux_head(feats["cond"])[:, AUX_DIM_INSTR:]
        return ((pg[:, 1] - ground[:, 1]).abs()
                + (pg[:, 2] - ground[:, 2]).abs()).mean()

    @staticmethod
    def _aux_loss_instr(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """aux_targets_instr layout (dataset.py): [:12] 4 object colours x
        (present, object xn, block), [12:] 5 landmarks (4 tile colours, pedestal)
        x (present, xn). Present entries are masks (not predicted): L1 on
        object/landmark x (object x is per-frame current x, R8 #38), BCE on block, mean over present."""
        e = AUX_OBJ_END
        sp = tgt[:, 0:e:3]                           # [B, 4] colour present
        l1 = (pred[:, 1:e:3] - tgt[:, 1:e:3]).abs() * sp
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            pred[:, 2:e:3], tgt[:, 2:e:3], reduction="none") * sp
        lp = tgt[:, e::2]                            # [B, 5] landmark present
        l1_lm = (pred[:, e + 1::2] - tgt[:, e + 1::2]).abs() * lp
        denom = (sp.sum() + lp.sum()).clamp(min=1.0)
        return (l1.sum() + bce.sum() + l1_lm.sum()) / denom

    def sample_chunk(self, obs_t, obs_tm1, proprio, instr,
                     gen) -> torch.Tensor:
        """DDIM-10 draw of one action chunk; instr as in encode()."""
        cond = self.encode(obs_t, obs_tm1, proprio, instr)["head_cond"]
        return self.head.sample_ddim(cond, gen, DDIM_STEPS)


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> ModelConfig:
    """Strict load: the dict must carry exactly the ModelConfig fields
    (unknown or missing fields raise TypeError) with the surviving arm /
    trunk / instr, made for this world's observation size (no obs_px: the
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
    _check_recipe(cfg)
    return cfg
