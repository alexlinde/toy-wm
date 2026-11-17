"""R9 grounded world model (design `research/2026-11-17_r9_design.md` §3,
predictor variants of amendment #8; every value here is design-pinned, a
change is an amendment).

  E  encoder: the policy's keypoint Trunk on (frame t, frame t-1,
     proprioception), called with a ZERO FiLM vector (no instruction input:
     dynamics do not depend on the instruction). The two FiLM generators
     are frozen (requires_grad False) so the zero-initialised FiLM stays
     exactly inert through training, not only at init. z = trunk "cond".
  G  read-out: MLP 128 -> 64 -> STATE_DIM (toy_wm/wm/state.py layout).
  P  predictor, one of five pinned VARIANTS (amendment #8):
       jump        z' = z + MLP(128 + 8*3 -> 256 -> 256 -> 128) on z and the
                   next 8 EXECUTED actions (raw, flattened); one
                   application = 8 control steps (the step-1/1b predictor);
       jump_wide   the same, MLP 152 -> 512 -> 512 -> 512 -> 128;
       step        z' = z + MLP(128 + 3 -> 256 -> 256 -> 128) on z and ONE
                   executed action; one application = one control step,
                   8 applications (shared weights) per chunk;
       step_wide   the same, MLP 131 -> 512 -> 512 -> 512 -> 128;
       step_dense  `step`, supervised every 4 steps instead of every 8.
     Longer horizons apply P to its own output. For every variant the
     public predict() advances one CHUNK (8 control steps) and rollout()
     returns the latent after each CHUNK.

Supervision points (loss): t + sup_every*j, j = 1 .. HORIZON / sup_every
(HORIZON = CHUNK*UNROLL = 32), from a roll self-forwarded from z_t through
all 32 steps (roll_points).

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
HORIZON = CHUNK * UNROLL   # control steps of the training roll (32)
KIND = "wm_r9"         # checkpoint kind tag

# amendment #8: name -> (pred_step, pred_hidden, pred_layers, sup_every)
#   pred_step   control steps per predictor application (its action input
#               is pred_step executed actions);
#   pred_hidden width of the predictor MLP's hidden layers;
#   pred_layers number of hidden layers;
#   sup_every   control steps between supervision points.
VARIANT_TABLE = {
    "jump":       (CHUNK, 256, 2, CHUNK),
    "jump_wide":  (CHUNK, 512, 3, CHUNK),
    "step":       (1, 256, 2, CHUNK),
    "step_wide":  (1, 512, 3, CHUNK),
    "step_dense": (1, 256, 2, CHUNK // 2),
}
VARIANTS = tuple(VARIANT_TABLE)


@dataclass(frozen=True)
class WMConfig:
    variant: str
    num_kp: int
    cond_dim: int
    film_dim: int
    readout_hidden: int
    state_dim: int
    pred_step: int
    pred_hidden: int
    pred_layers: int
    sup_every: int
    chunk: int
    act_dim: int
    unroll: int
    latent_w: float
    obs_px: int


def wm_config(variant: str) -> WMConfig:
    """The pinned R9 configuration of `variant` (design §3, amendment #8);
    an unknown name raises."""
    if variant not in VARIANT_TABLE:
        raise ValueError(f"unknown world-model variant {variant!r}; pinned "
                         f"variants: {list(VARIANTS)}")
    pred_step, pred_hidden, pred_layers, sup_every = VARIANT_TABLE[variant]
    return WMConfig(variant=variant, num_kp=32, cond_dim=128, film_dim=64,
                    readout_hidden=64, state_dim=STATE_DIM,
                    pred_step=pred_step, pred_hidden=pred_hidden,
                    pred_layers=pred_layers, sup_every=sup_every,
                    chunk=CHUNK, act_dim=ACT_DIM, unroll=UNROLL,
                    latent_w=LATENT_W, obs_px=OBS_PX)


def n_sup_points(cfg: WMConfig) -> int:
    """Later supervision points per sample: HORIZON / sup_every (4 or 8);
    a batch carries 1 + this many time points (t and each point)."""
    return HORIZON // cfg.sup_every


def config_to_dict(cfg: WMConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> WMConfig:
    """Strict load: exactly the WMConfig fields (unknown or missing fields
    raise TypeError), a pinned variant name, and every value equal to that
    variant's wm_config() (anything else is a model this code does not
    build: ValueError). No compatibility path."""
    cfg = WMConfig(**d)
    if cfg.variant not in VARIANT_TABLE:
        raise ValueError(f"world-model config names variant "
                         f"{cfg.variant!r}, not one of the pinned "
                         f"{list(VARIANTS)}")
    want = wm_config(cfg.variant)
    bad = {k: (v, getattr(want, k)) for k, v in asdict(cfg).items()
           if getattr(want, k) != v}
    if bad:
        raise ValueError(f"world-model config differs from the pinned R9 "
                         f"{cfg.variant!r} config (got, pinned): {bad}")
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
        # built in the step-1 layer order (same init draws for `jump`)
        layers = [nn.Linear(cfg.cond_dim + cfg.pred_step * cfg.act_dim,
                            cfg.pred_hidden), nn.ReLU()]
        for _ in range(cfg.pred_layers - 1):
            layers += [nn.Linear(cfg.pred_hidden, cfg.pred_hidden), nn.ReLU()]
        layers.append(nn.Linear(cfg.pred_hidden, cfg.cond_dim))
        self.pred_mlp = nn.Sequential(*layers)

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

    def step_once(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """ONE application of the predictor MLP: z [B, cond_dim], actions
        [B, pred_step, 3] raw executed actions (pred_step = 8 for the jump
        variants, 1 for the step variants). -> z' = z + MLP(z, actions)."""
        c = self.cfg
        if actions.dim() != 3 \
                or actions.shape[1:] != (c.pred_step, c.act_dim) \
                or actions.shape[0] != z.shape[0]:
            raise ValueError(f"step_once: actions {tuple(actions.shape)} "
                             f"must be [{z.shape[0]}, {c.pred_step}, "
                             f"{c.act_dim}]")
        return z + self.pred_mlp(torch.cat([z, actions.flatten(1)], dim=-1))

    def roll_points(self, z: torch.Tensor, actions: torch.Tensor,
                    every: int) -> torch.Tensor:
        """The predictor self-forwarded from z over actions [B, n, 3] (n
        control steps, raw executed), one application per pred_step steps.
        -> [B, n / every, cond_dim]: the latent after every `every` steps
        (every a positive multiple of pred_step, n a multiple of every)."""
        c = self.cfg
        if every < 1 or every % c.pred_step:
            raise ValueError(f"roll_points: every={every} is not a positive "
                             f"multiple of pred_step {c.pred_step}")
        if actions.dim() != 3 or actions.shape[1] % every \
                or actions.shape[1] == 0 or actions.shape[2] != c.act_dim \
                or actions.shape[0] != z.shape[0]:
            raise ValueError(f"roll_points: actions {tuple(actions.shape)} "
                             f"must be [{z.shape[0]}, {every}*k, "
                             f"{c.act_dim}], k >= 1")
        ps = c.pred_step
        out = []
        for i in range(actions.shape[1] // ps):
            z = self.step_once(z, actions[:, i * ps:(i + 1) * ps])
            if ((i + 1) * ps) % every == 0:
                out.append(z)
        return torch.stack(out, dim=1)

    def predict(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """P over one CHUNK (8 control steps): z [B, cond_dim]; actions
        [B, CHUNK, 3] raw executed actions. -> z' [B, cond_dim]. A jump
        variant applies its MLP once; a step variant applies it CHUNK
        times, feeding action k to application k."""
        c = self.cfg
        if actions.dim() != 3 or actions.shape[1:] != (c.chunk, c.act_dim) \
                or actions.shape[0] != z.shape[0]:
            raise ValueError(f"predict: actions {tuple(actions.shape)} must "
                             f"be [{z.shape[0]}, {c.chunk}, {c.act_dim}]")
        return self.roll_points(z, actions, c.chunk)[:, 0]

    def rollout(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """P self-forwarded over k chunks. actions [B, CHUNK*k, 3]
        -> [B, k, cond_dim] (the latent after each CHUNK)."""
        c = self.cfg
        if actions.dim() != 3 or actions.shape[1] % c.chunk \
                or actions.shape[1] == 0:
            raise ValueError(f"rollout: actions {tuple(actions.shape)} must "
                             f"be [B, {c.chunk}*k, {c.act_dim}], k >= 1")
        return self.roll_points(z, actions, c.chunk)

    # ---- training loss -------------------------------------------------
    def loss(self, batch: dict) -> tuple:
        """Design §3 loss for a batch from toy_wm/wm/dataset.py.

        With P = n_sup_points(cfg) and d = cfg.sup_every (the batch must be
        drawn with every = d: ds.batch(idx, cfg.sup_every)):
        batch["inputs"]: obs_t, obs_tm1 [B, 1+P, 3, H, W] normalised (time
          points t, t+d, ..., t+HORIZON), proprio [B, 1+P, 4] normalised,
          actions [B, HORIZON, 3] raw executed actions (zero where invalid).
        batch["labels"]: state, state_mask [B, 1+P, STATE_DIM] (from
          state_targets; label side only).
        batch["valid"]: [B, P] float, 1 where time point t + d*j
          (j = 1..P) is valid (in the episode, no shake before it); a
          valid prefix.

        Terms (each a mean over its unmasked entries):
          read     L1(G(E(frame)), label) at t and every valid t + d*j;
          forecast L1(G(z_hat_j), stopgrad G(E(frame_{t+dj}))), valid j;
          latent   smooth-L1(z_hat_j, stopgrad E(frame_{t+dj})), valid j;
        z_hat is the roll self-forwarded from z_t through all HORIZON
        steps, read after every d steps. Total = read + forecast
        + latent_w * latent. -> (total, {"read", "forecast", "latent"}),
        the parts as graph-carrying tensors (callers float() them)."""
        inp, lab = batch["inputs"], batch["labels"]
        valid = batch["valid"]
        npt = n_sup_points(self.cfg)
        B, nt = inp["obs_t"].shape[:2]
        if nt != npt + 1 or valid.shape != (B, npt) \
                or inp["actions"].shape[1] != HORIZON:
            raise ValueError(f"loss: {nt} time points / valid "
                             f"{tuple(valid.shape)} / actions "
                             f"{tuple(inp['actions'].shape)}; the "
                             f"{self.cfg.variant!r} variant expects "
                             f"{npt + 1} / ({B}, {npt}) / [{B}, {HORIZON}, "
                             f"3] (batch drawn with every="
                             f"{self.cfg.sup_every}?)")
        z_all = self.encode(inp["obs_t"].flatten(0, 1),
                            inp["obs_tm1"].flatten(0, 1),
                            inp["proprio"].flatten(0, 1)).reshape(B, nt, -1)
        g_all = self.readout(z_all)                         # [B, nt, S]

        vfull = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
        read_mask = lab["state_mask"] * vfull[:, :, None]
        read = _masked_mean((g_all - lab["state"]).abs(), read_mask)

        z_hat = self.roll_points(z_all[:, 0], inp["actions"],
                                 self.cfg.sup_every)        # [B, P, D]
        tgt_z = z_all[:, 1:].detach()
        tgt_g = g_all[:, 1:].detach()
        fc_mask = lab["state_mask"][:, 1:] * valid[:, :, None]
        forecast = _masked_mean((self.readout(z_hat) - tgt_g).abs(), fc_mask)
        lat = F.smooth_l1_loss(z_hat, tgt_z, reduction="none",
                               beta=SMOOTH_L1_BETA).mean(-1)  # [B, P]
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
    """-> (WorldModel in eval mode on device, the checkpoint dict). Builds
    the variant the saved config names. Refuses another kind, a checkpoint
    written before the variant registry (R9 amendment #8: its config has
    no `variant`), a config that is not one of the pinned variants, and
    any state-dict key mismatch (strict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != KIND:
        raise ValueError(f"{path}: kind {ck.get('kind')!r} is not {KIND!r}")
    if not isinstance(ck.get("config"), dict) or "variant" not in ck["config"]:
        raise ValueError(f"{path}: this world-model checkpoint predates the "
                         f"predictor variant registry (R9 amendment #8; "
                         f"step 1 / 1b checkpoints): its config has no "
                         f"'variant'. There is no compatibility path; the "
                         f"saved evaluations (case files) are the record.")
    model = WorldModel(config_from_dict(ck["config"]))
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device).eval()
    return model, ck
