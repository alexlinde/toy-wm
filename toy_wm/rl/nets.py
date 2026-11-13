"""R6 learner networks + the OTF selection rule (design §3; EXPO-FT diff
§2.3-2.4, §4.1 X4/X6/X11).

Critic: a SEPARATE encoder (a fresh Trunk of the base's architecture,
initialized from a COPY of the base trunk weights, then trained by the
critic loss) + a REDQ ensemble of 10 heads, each MLP 3x256 with LayerNorm
over [enc cond (128) | proprio-emb (the trunk's own 32-d proprio MLP
output) | flattened executed window (8x3=24)].
Target = a full Polyak copy (encoder AND heads), tau per CLI.

Every Q read used for a DECISION (acting-time OTF argmax AND the backup's
OTF argmax/value) is min over 2 heads drawn from the TARGET ensemble.

Edit actor: tanh-Gaussian over the 24-d window, output scaled by beta;
inputs = critic-encoder cond + proprio-emb (both DETACHED: the actor loss
never trains the encoder — SAC-AE/DrQ convention; RT does not specify) +
the flattened (continuous) window being edited; 3x256 ReLU MLP.
log pi is the density of the UNSCALED tanh output in [-1,1]^24 (beta is a
constant shift of log-density, omitted so the target entropy -D/2 means the
same thing at every beta).

Grip: the critic always scores exec_window(w) = what the env executes
(dx,dz clipped to [-1,1], grip binarized >0.5), at acting, in the backup
and in the actor loss alike. In the actor loss the binarization is
straight-through (forward = the binarized value; backward = identity) so
grip edits still receive a Q-gradient.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_wm.train.trunk import Trunk
from toy_wm.world.rng import seed_from_path

WIN = 8          # executed window = EXEC_HORIZON (first 8 of 16)
ACT_DIM = 3
WIN_D = WIN * ACT_DIM   # 24
PFEAT_DIM = 32   # Trunk.proprio_mlp output width
LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
MASK63 = (1 << 63) - 1


# ------------------------------------------------------------ action windows

def exec_window(w: torch.Tensor) -> torch.Tensor:
    """[..., 8, 3] continuous window -> the window the env executes."""
    dxz = w[..., :2].clamp(-1.0, 1.0)
    g = (w[..., 2:3] > 0.5).to(w.dtype)
    return torch.cat([dxz, g], dim=-1)


def exec_window_st(w: torch.Tensor) -> torch.Tensor:
    """exec_window with a straight-through grip (actor loss only)."""
    dxz = w[..., :2].clamp(-1.0, 1.0)
    g_soft = w[..., 2:3]
    g = g_soft + ((g_soft > 0.5).to(w.dtype) - g_soft).detach()
    return torch.cat([dxz, g], dim=-1)


def clip_window(w: torch.Tensor) -> torch.Tensor:
    """Edits apply to the CONTINUOUS window, then clip to [-1,1] (all 3
    dims; the stored/replayed window is this continuous clipped value)."""
    return w.clamp(-1.0, 1.0)


# ------------------------------------------------------------ seeded draws

def gen_from_path(path: str) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed_from_path(path) & MASK63)
    return g


def noise_from_path(path: str, shape: tuple) -> torch.Tensor:
    """CPU float32 N(0,1) noise, deterministic in `path` (device-agnostic:
    the caller moves it to the compute device)."""
    return torch.randn(shape, generator=gen_from_path(path))


def head_pair_from_path(path: str, n_heads: int) -> tuple:
    """Two distinct target-ensemble heads, deterministic in `path`."""
    perm = torch.randperm(n_heads, generator=gen_from_path(path))
    return int(perm[0]), int(perm[1])


# ------------------------------------------------------------ ensemble

class EnsembleLinear(nn.Module):
    """n independent Linear layers applied as one batched matmul.
    Init per member = nn.Linear's default (kaiming_uniform a=sqrt(5),
    uniform bias)."""

    def __init__(self, n: int, d_in: int, d_out: int):
        super().__init__()
        w = torch.empty(n, d_in, d_out)
        b = torch.empty(n, 1, d_out)
        bound_b = 1.0 / math.sqrt(d_in)
        for k in range(n):
            wk = torch.empty(d_out, d_in)
            nn.init.kaiming_uniform_(wk, a=math.sqrt(5))
            w[k] = wk.t()
            nn.init.uniform_(b[k], -bound_b, bound_b)
        self.w = nn.Parameter(w)
        self.b = nn.Parameter(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [n, M, d_in] -> [n, M, d_out]
        return torch.baddbmm(self.b, x, self.w)


class QEnsemble(nn.Module):
    def __init__(self, n_heads: int, d_in: int, hidden: int, n_layers: int):
        super().__init__()
        self.n_heads = n_heads
        dims = [d_in] + [hidden] * n_layers
        self.lins = nn.ModuleList(EnsembleLinear(n_heads, a, b)
                                  for a, b in zip(dims[:-1], dims[1:]))
        self.ln_g = nn.ParameterList(nn.Parameter(torch.ones(n_heads, 1, hidden))
                                     for _ in range(n_layers))
        self.ln_b = nn.ParameterList(nn.Parameter(torch.zeros(n_heads, 1, hidden))
                                     for _ in range(n_layers))
        self.out = EnsembleLinear(n_heads, hidden, 1)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [M, d_in] (shared by all heads) -> [n_heads, M]."""
        h = x.unsqueeze(0).expand(self.n_heads, -1, -1)
        for lin, g, b in zip(self.lins, self.ln_g, self.ln_b):
            h = lin(h)
            h = F.layer_norm(h, (self.hidden,)) * g + b
            h = F.relu(h)
        return self.out(h).squeeze(-1)


# ------------------------------------------------------------ critic

class Critic(nn.Module):
    def __init__(self, num_kp: int, cond_dim: int, n_heads: int,
                 hidden: int, n_layers: int):
        super().__init__()
        self.encoder = Trunk(num_kp=num_kp, cond_dim=cond_dim, film_dim=0)
        self.q = QEnsemble(n_heads, cond_dim + PFEAT_DIM + WIN_D, hidden,
                           n_layers)
        self.cond_dim = cond_dim

    def encode(self, obs_t: torch.Tensor, obs_tm1: torch.Tensor,
               proprio: torch.Tensor) -> tuple:
        f = self.encoder(obs_t, obs_tm1, proprio, None)
        return f["cond"], f["pfeat"]

    def q_values(self, enc: torch.Tensor, pfeat: torch.Tensor,
                 windows_exec: torch.Tensor) -> torch.Tensor:
        """enc [B,128], pfeat [B,32], windows_exec [B,C,8,3] (ALREADY the
        executed form) -> [n_heads, B, C]."""
        B, C = windows_exec.shape[0], windows_exec.shape[1]
        s = torch.cat([enc, pfeat], dim=-1)
        s = s.unsqueeze(1).expand(B, C, s.shape[-1])
        x = torch.cat([s, windows_exec.reshape(B, C, WIN_D)], dim=-1)
        return self.q(x.reshape(B * C, -1)).reshape(-1, B, C)


def min2(q_all: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """q_all [n_heads, B, C]; pairs long [B, 2] -> min over the pair [B, C]."""
    B = q_all.shape[1]
    ar = torch.arange(B, device=q_all.device)
    qa = q_all[pairs[:, 0], ar]
    qb = q_all[pairs[:, 1], ar]
    return torch.minimum(qa, qb)


# ------------------------------------------------------------ edit actor

class EditActor(nn.Module):
    def __init__(self, cond_dim: int, hidden: int, n_layers: int):
        super().__init__()
        dims = [cond_dim + PFEAT_DIM + WIN_D] + [hidden] * n_layers
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 2 * WIN_D)

    def dist(self, enc: torch.Tensor, pfeat: torch.Tensor,
             w_flat: torch.Tensor) -> tuple:
        """enc [M,128], pfeat [M,32], w_flat [M,24] -> (mu, log_std) [M,24]."""
        h = self.body(torch.cat([enc, pfeat, w_flat], dim=-1))
        mu, log_std = self.head(h).chunk(2, dim=-1)
        return mu, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, enc, pfeat, w_flat, eps: torch.Tensor,
               beta: float) -> tuple:
        """Reparameterized tanh-Gaussian edit. eps [M,24] ~ N(0,1) supplied
        by the caller (seeded). -> (edit [M,24] in beta*[-1,1], logp [M])."""
        mu, log_std = self.dist(enc, pfeat, w_flat)
        std = log_std.exp()
        u = mu + std * eps
        a = torch.tanh(u)
        logp = (-0.5 * eps.pow(2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - torch.log(1.0 - a.pow(2) + 1e-6).sum(-1)
        return beta * a, logp

    def mean_edit(self, enc, pfeat, w_flat, beta: float) -> torch.Tensor:
        """Deterministic edit (eval): beta * tanh(mu)."""
        mu, _ = self.dist(enc, pfeat, w_flat)
        return beta * torch.tanh(mu)


# ------------------------------------------------------------ agent

class Agent(nn.Module):
    """critic (online), critic_target (Polyak copy), actor (None iff
    beta == 0 = arm A1 SELECT), log_alpha."""

    def __init__(self, num_kp: int, cond_dim: int, n_heads: int,
                 hidden: int, n_layers: int, beta: float, alpha0: float):
        super().__init__()
        if beta < 0.0:
            raise ValueError("beta must be >= 0")
        self.beta = float(beta)
        self.n_heads = n_heads
        self.critic = Critic(num_kp, cond_dim, n_heads, hidden, n_layers)
        self.critic_target = Critic(num_kp, cond_dim, n_heads, hidden, n_layers)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.actor = EditActor(cond_dim, hidden, n_layers) if beta > 0.0 else None
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha0)))

    def init_encoder_from_base(self, base_trunk: nn.Module) -> None:
        sd = base_trunk.state_dict()
        self.critic.encoder.load_state_dict(sd)
        self.critic_target.encoder.load_state_dict(sd)

    @torch.no_grad()
    def polyak(self, tau: float) -> None:
        # foreach form: same per-element ops in the same order; measured
        # bit-identical to the per-tensor loop on CPU and on the A100
        # (2026-11-10 bench_fetch.py), 3.6x faster on GPU.
        tp = list(self.critic_target.parameters())
        torch._foreach_mul_(tp, 1.0 - tau)
        torch._foreach_add_(tp, list(self.critic.parameters()), alpha=tau)


# ------------------------------------------------------------ OTF

def candidates(agent: Agent, enc_on: torch.Tensor, pf_on: torch.Tensor,
               draws: torch.Tensor, eps, edit_scale: float) -> torch.Tensor:
    """draws [B,N,8,3] (continuous base windows) -> candidate windows
    [B,C,8,3], C = N (beta == 0) or 2N (base ∪ clip(base + edit)).
    eps: [B,N,24] noise for a SAMPLED edit, or None for the MEAN edit.
    edit_scale: deploy-time multiplier on the edit (1.0 = training rule,
    bit-identical: the multiply is skipped)."""
    if agent.actor is None:
        return draws
    B, N = draws.shape[0], draws.shape[1]
    e = enc_on.unsqueeze(1).expand(B, N, enc_on.shape[-1]).reshape(B * N, -1)
    p = pf_on.unsqueeze(1).expand(B, N, pf_on.shape[-1]).reshape(B * N, -1)
    w = draws.reshape(B * N, WIN_D)
    if eps is None:
        edit = agent.actor.mean_edit(e, p, w, agent.beta)
    else:
        edit, _ = agent.actor.sample(e, p, w, eps.reshape(B * N, WIN_D),
                                     agent.beta)
    if edit_scale != 1.0:
        edit = edit_scale * edit
    edited = clip_window((w + edit).reshape(B, N, WIN, ACT_DIM))
    return torch.cat([draws, edited], dim=1)


def otf_value(agent: Agent, enc_tg: torch.Tensor, pf_tg: torch.Tensor,
              cands: torch.Tensor, pairs: torch.Tensor) -> tuple:
    """argmax over candidates of min-2 TARGET Q.
    -> (idx [B] long, value [B], q_min2 [B, C])."""
    q_all = agent.critic_target.q_values(enc_tg, pf_tg, exec_window(cands))
    qm = min2(q_all, pairs)
    val, idx = qm.max(dim=1)
    return idx, val, qm


def td_target(r: torch.Tensor, k: torch.Tensor, terminal: torch.Tensor,
              gamma: float, v_next: torch.Tensor) -> torch.Tensor:
    """y = r + gamma^k * (1 - terminal) * V(s'); k = control steps actually
    executed in the transition (8, or fewer on mid-window success /
    truncation at t_max). Truncation is NOT terminal (bootstrapped)."""
    return r + torch.pow(torch.full_like(r, gamma), k.to(r.dtype)) \
        * (1.0 - terminal.to(r.dtype)) * v_next
