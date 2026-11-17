"""R9 grounded world model (design `research/2026-11-17_r9_design.md` §3;
every value here is design-pinned, a change is an amendment).

  E  encoder: the policy's keypoint Trunk on (frame t, frame t-1,
     proprioception), called with a ZERO FiLM vector (no instruction input:
     dynamics do not depend on the instruction). The two FiLM generators
     are frozen (requires_grad False) so the zero-initialised FiLM stays
     exactly inert through training, not only at init. z = trunk "cond".
  G  read-out: MLP 128 -> 64 -> STATE_DIM (toy_wm/wm/state.py layout).
  P  predictor: z' = z + MLP(128 + CHUNK*3 -> 256 -> 256 -> 128) on z and
     the next CHUNK EXECUTED actions (raw values, flattened). One
     application is CHUNK control steps; longer horizons apply P to its
     own output.

Inputs and labels are kept apart: the model reads observations,
proprioception and executed actions (batch["inputs"]) and nothing else;
the read-out labels (batch["labels"], from `state_targets`, i.e. object
x/z of a frame from priv_state on the LABEL side, SPEC §9) enter only the
read-out loss term. priv_state is never a model input.
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.train.trunk import Trunk
from toy_wm.wm.state import CHUNK, STATE_DIM, UNROLL
from toy_wm.world.raster import OBS_PX

ACT_DIM = 3
LATENT_W = 0.1         # weight of the latent forecast term (design §3)
SMOOTH_L1_BETA = 1.0   # smooth-L1 transition point of the latent term
N_TIMES = UNROLL + 1   # time points per sample: t, t+8, ..., t+8*UNROLL
KIND = "wm_r9"         # checkpoint kind tag


@dataclass(frozen=True)
class WMConfig:
    num_kp: int
    cond_dim: int
    film_dim: int
    readout_hidden: int
    state_dim: int
    pred_hidden: int
    chunk: int
    act_dim: int
    unroll: int
    latent_w: float
    obs_px: int


def wm_config() -> WMConfig:
    """The pinned R9 step-1 configuration (design §3)."""
    return WMConfig(num_kp=32, cond_dim=128, film_dim=64, readout_hidden=64,
                    state_dim=STATE_DIM, pred_hidden=256, chunk=CHUNK,
                    act_dim=ACT_DIM, unroll=UNROLL, latent_w=LATENT_W,
                    obs_px=OBS_PX)


def config_to_dict(cfg: WMConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> WMConfig:
    """Strict load: exactly the WMConfig fields (unknown or missing fields
    raise TypeError), and every value equal to the pinned wm_config()
    (anything else is a model this code does not build: ValueError). No
    compatibility path."""
    cfg = WMConfig(**d)
    want = wm_config()
    bad = {k: (v, getattr(want, k)) for k, v in asdict(cfg).items()
           if getattr(want, k) != v}
    if bad:
        raise ValueError(f"world-model config differs from the pinned R9 "
                         f"config (got, pinned): {bad}")
    return cfg


def _masked_mean(err: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """sum(err * mask) / sum(mask) (mask 0/1, same shape as err)."""
    return (err * mask).sum() / mask.sum().clamp(min=1.0)


class WorldModel(nn.Module):
    def __init__(self, cfg: WMConfig):
        super().__init__()
        config_from_dict(config_to_dict(cfg))    # refuses an unpinned config
        self.cfg = cfg
        self.trunk = Trunk(num_kp=cfg.num_kp, cond_dim=cfg.cond_dim,
                           film_dim=cfg.film_dim, ssm_grid=cfg.obs_px // 8)
        for gen in (self.trunk.film_obj, self.trunk.film_dest):
            gen.requires_grad_(False)
        self.readout_mlp = nn.Sequential(
            nn.Linear(cfg.cond_dim, cfg.readout_hidden), nn.ReLU(),
            nn.Linear(cfg.readout_hidden, cfg.state_dim))
        self.pred_mlp = nn.Sequential(
            nn.Linear(cfg.cond_dim + cfg.chunk * cfg.act_dim, cfg.pred_hidden),
            nn.ReLU(),
            nn.Linear(cfg.pred_hidden, cfg.pred_hidden), nn.ReLU(),
            nn.Linear(cfg.pred_hidden, cfg.cond_dim))

    # ---- the public pieces -------------------------------------------
    def encode(self, obs_t: torch.Tensor, obs_tm1: torch.Tensor,
               proprio: torch.Tensor) -> torch.Tensor:
        """E. obs_t, obs_tm1: float [N, 3, OBS_PX, OBS_PX] (norm_pixels);
        proprio: [N, 4] (norm_proprio). -> z [N, cond_dim]. At t = 0 the
        caller passes frame 0 as frame t-1 (as the policy dataset does)."""
        n = obs_t.shape[0]
        film = torch.zeros(n, self.cfg.film_dim, dtype=obs_t.dtype,
                           device=obs_t.device)
        return self.trunk(obs_t, obs_tm1, proprio, film)["cond"]

    def encode_raw(self, frames_t: torch.Tensor, frames_tm1: torch.Tensor,
                   proprio_raw: torch.Tensor) -> torch.Tensor:
        """encode() from stored episode arrays: frames uint8 [N, OBS_PX,
        OBS_PX, 3], proprio raw [N, 4] (eff_x, eff_z, grip_prev, latched);
        normalised here with the policy's norm_pixels / norm_proprio."""
        return self.encode(norm_pixels(frames_t), norm_pixels(frames_tm1),
                           norm_proprio(proprio_raw))

    def readout(self, z: torch.Tensor) -> torch.Tensor:
        """G. z [..., cond_dim] -> [..., STATE_DIM] (state.py layout)."""
        return self.readout_mlp(z)

    def predict(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """P, one application. z [B, cond_dim]; actions [B, CHUNK, 3] raw
        executed actions. -> z' [B, cond_dim]."""
        c = self.cfg
        if actions.dim() != 3 or actions.shape[1:] != (c.chunk, c.act_dim) \
                or actions.shape[0] != z.shape[0]:
            raise ValueError(f"predict: actions {tuple(actions.shape)} must "
                             f"be [{z.shape[0]}, {c.chunk}, {c.act_dim}]")
        return z + self.pred_mlp(torch.cat([z, actions.flatten(1)], dim=-1))

    def rollout(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """P applied k times to its own output. actions [B, CHUNK*k, 3]
        -> [B, k, cond_dim] (the latent after each application)."""
        c = self.cfg
        if actions.dim() != 3 or actions.shape[1] % c.chunk \
                or actions.shape[1] == 0:
            raise ValueError(f"rollout: actions {tuple(actions.shape)} must "
                             f"be [B, {c.chunk}*k, {c.act_dim}], k >= 1")
        out = []
        for j in range(actions.shape[1] // c.chunk):
            z = self.predict(z, actions[:, j * c.chunk:(j + 1) * c.chunk])
            out.append(z)
        return torch.stack(out, dim=1)

    # ---- training loss -------------------------------------------------
    def loss(self, batch: dict) -> tuple:
        """Design §3 loss for a batch from toy_wm/wm/dataset.py.

        batch["inputs"]: obs_t, obs_tm1 [B, N_TIMES, 3, H, W] normalised,
          proprio [B, N_TIMES, 4] normalised, actions [B, CHUNK*UNROLL, 3]
          raw executed actions (zero where invalid).
        batch["labels"]: state, state_mask [B, N_TIMES, STATE_DIM] (from
          state_targets; label side only).
        batch["valid"]: [B, UNROLL] float, 1 where time point t + 8j
          (j = 1..UNROLL) is inside the episode; a valid prefix.

        Terms (each a mean over its unmasked entries):
          read     L1(G(E(frame)), label) at t and every valid t + 8j;
          forecast L1(G(z_hat_j), stopgrad G(E(frame_{t+8j}))), valid j;
          latent   smooth-L1(z_hat_j, stopgrad E(frame_{t+8j})), valid j;
        z_hat is the self-forwarded roll from z_t. Total = read + forecast
        + latent_w * latent. -> (total, {"read", "forecast", "latent"}),
        the parts as graph-carrying tensors (callers float() them)."""
        inp, lab = batch["inputs"], batch["labels"]
        valid = batch["valid"]
        B, nt = inp["obs_t"].shape[:2]
        if nt != N_TIMES or valid.shape != (B, UNROLL):
            raise ValueError(f"loss: {nt} time points / valid "
                             f"{tuple(valid.shape)}; expected {N_TIMES} / "
                             f"({B}, {UNROLL})")
        z_all = self.encode(inp["obs_t"].flatten(0, 1),
                            inp["obs_tm1"].flatten(0, 1),
                            inp["proprio"].flatten(0, 1)).reshape(B, nt, -1)
        g_all = self.readout(z_all)                         # [B, nt, S]

        vfull = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
        read_mask = lab["state_mask"] * vfull[:, :, None]
        read = _masked_mean((g_all - lab["state"]).abs(), read_mask)

        z_hat = self.rollout(z_all[:, 0], inp["actions"])   # [B, U, D]
        tgt_z = z_all[:, 1:].detach()
        tgt_g = g_all[:, 1:].detach()
        fc_mask = lab["state_mask"][:, 1:] * valid[:, :, None]
        forecast = _masked_mean((self.readout(z_hat) - tgt_g).abs(), fc_mask)
        lat = F.smooth_l1_loss(z_hat, tgt_z, reduction="none",
                               beta=SMOOTH_L1_BETA).mean(-1)  # [B, U]
        latent = _masked_mean(lat, valid)
        total = read + forecast + self.cfg.latent_w * latent
        return total, {"read": read, "forecast": forecast, "latent": latent}


def save_checkpoint(path: str, model: WorldModel, meta: dict) -> None:
    """Write {"kind", "config", "model_state", **meta}. meta must carry
    step, seed, corpora (the --demos specs) and corpus_report; it may not
    shadow the three model keys."""
    need = ("step", "seed", "corpora", "corpus_report")
    missing = [k for k in need if k not in meta]
    if missing:
        raise ValueError(f"save_checkpoint: meta lacks {missing}")
    clash = [k for k in ("kind", "config", "model_state") if k in meta]
    if clash:
        raise ValueError(f"save_checkpoint: meta shadows {clash}")
    torch.save({"kind": KIND, "config": config_to_dict(model.cfg),
                "model_state": model.state_dict(), **meta}, path)


def load_checkpoint(path: str, device: str) -> tuple:
    """-> (WorldModel in eval mode on device, the checkpoint dict). Refuses
    another kind, a config that is not the pinned one, and any state-dict
    key mismatch (strict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != KIND:
        raise ValueError(f"{path}: kind {ck.get('kind')!r} is not {KIND!r}")
    model = WorldModel(config_from_dict(ck["config"]))
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device).eval()
    return model, ck
