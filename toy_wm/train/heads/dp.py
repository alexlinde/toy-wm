"""dp_mini — DDPM action head (fidelity: DP yaml, verbatim-verified).

100 train/inference steps, squaredcos_cap_v2 betas, epsilon-prediction,
clip_sample, fixed_small posterior variance. Denoiser is a small 1D
temporal U-Net over the [B, 3, H] action sequence with FiLM conditioning
on (cond, timestep-embedding). No diffusers dependency — the schedule
and sampler are ~60 lines, reimplemented small (LEARNINGS C).
"""

import math

import torch
import torch.nn as nn


def squaredcos_betas(T: int) -> torch.Tensor:
    s = 0.008
    def abar(t):
        return math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    betas = [min(1 - abar(t + 1) / abar(t), 0.999) for t in range(T)]
    return torch.tensor(betas, dtype=torch.float32)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class FiLMResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, cond_dim: int, kernel: int):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, padding=pad)
        self.gn1 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad)
        self.gn2 = nn.GroupNorm(8, c_out)
        self.film = nn.Linear(cond_dim, 2 * c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.mish(self.gn1(self.conv1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1 + scale[..., None]) + shift[..., None]
        h = torch.nn.functional.mish(self.gn2(self.conv2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    """H=16: 16 -> 8 -> 4 -> 8 -> 16; dims (64, 128, 256) scaled from DP's
    (512, 1024, 2048) — fidelity diff D1 (scale class)."""

    def __init__(self, act_dim: int, cond_dim: int, time_dim: int, kernel: int):
        super().__init__()
        full = cond_dim + time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 2), nn.Mish(), nn.Linear(time_dim * 2, time_dim))
        self.d1 = FiLMResBlock1D(act_dim, 64, full, kernel)
        self.down1 = nn.Conv1d(64, 64, 3, stride=2, padding=1)
        self.d2 = FiLMResBlock1D(64, 128, full, kernel)
        self.down2 = nn.Conv1d(128, 128, 3, stride=2, padding=1)
        self.mid = FiLMResBlock1D(128, 256, full, kernel)
        self.up2 = nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1)
        self.u2 = FiLMResBlock1D(256, 128, full, kernel)
        self.up1 = nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1)
        self.u1 = FiLMResBlock1D(128, 64, full, kernel)
        self.out = nn.Conv1d(64, act_dim, 1)
        self.time_dim = time_dim

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        temb = self.time_mlp(timestep_embedding(t, self.time_dim))
        c = torch.cat([cond, temb], dim=-1)
        h1 = self.d1(x, c)
        h2 = self.d2(self.down1(h1), c)
        m = self.mid(self.down2(h2), c)
        u2 = self.u2(torch.cat([self.up2(m), h2], dim=1), c)
        u1 = self.u1(torch.cat([self.up1(u2), h1], dim=1), c)
        return self.out(u1)


class DPHead(nn.Module):
    def __init__(self, act_dim: int, horizon: int, cond_dim: int,
                 n_steps: int, kernel: int, time_dim: int):
        super().__init__()
        self.net = UNet1D(act_dim, cond_dim, time_dim, kernel)
        betas = squaredcos_betas(n_steps)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        abar_prev = torch.cat([torch.ones(1), abar[:-1]])
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("abar", abar)
        self.register_buffer("abar_prev", abar_prev)
        self.n_steps = n_steps
        self.horizon = horizon
        self.act_dim = act_dim

    def loss(self, cond: torch.Tensor, chunks: torch.Tensor,
             sup: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        # DP-faithful: trains on the (repeat-last) padded sequence. `sup`
        # [B, H] bool masks only positions after an in-chunk disturbance
        # (their labels are already overwritten in the dataset); tail
        # padding stays supervised. All-True takes the plain mse path.
        B = chunks.shape[0]
        x0 = chunks.transpose(1, 2)                              # [B, 3, H]
        t = torch.randint(0, self.n_steps, (B,), generator=gen,
                          device=chunks.device)
        eps = torch.randn(x0.shape, generator=gen, device=chunks.device,
                          dtype=x0.dtype)
        ab = self.abar[t][:, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        eps_hat = self.net(xt, t, cond)
        if bool(sup.all()):
            return torch.nn.functional.mse_loss(eps_hat, eps)
        m = sup[:, None, :].to(eps_hat.dtype)                    # [B, 1, H]
        se = (eps_hat - eps) ** 2 * m
        den = (m.expand_as(se)).sum().clamp(min=1)
        return se.sum() / den

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        B = cond.shape[0]
        x = torch.randn((B, self.act_dim, self.horizon), generator=gen,
                        device=cond.device)
        for k in reversed(range(self.n_steps)):
            t = torch.full((B,), k, device=cond.device, dtype=torch.long)
            eps_hat = self.net(x, t, cond)
            ab, abp = self.abar[k], self.abar_prev[k]
            x0 = ((x - (1 - ab).sqrt() * eps_hat) / ab.sqrt()).clamp(-1, 1)
            mean = (abp.sqrt() * self.betas[k] / (1 - ab)) * x0 + \
                   (self.alphas[k].sqrt() * (1 - abp) / (1 - ab)) * x
            if k > 0:
                var = self.betas[k] * (1 - abp) / (1 - ab)     # fixed_small
                noise = torch.randn(x.shape, generator=gen, device=cond.device)
                x = mean + var.sqrt() * noise
            else:
                x = mean
        return x.transpose(1, 2).clamp(-1, 1)                  # [B, H, 3]

    @staticmethod
    def ddim_taus(n_steps: int, n_ddim: int) -> list:
        """Descending timestep subsequence; twin of web/lib/policy.ts
        `taus` (round(j*(n_steps-1)/(K-1)), j=K-1..0). JS Math.round
        rounds half UP, so floor(x+0.5), not Python's banker's round."""
        if n_ddim < 2:
            raise ValueError("n_ddim must be >= 2")
        return [math.floor(j * (n_steps - 1) / (n_ddim - 1) + 0.5)
                for j in range(n_ddim - 1, -1, -1)]

    @torch.no_grad()
    def sample_ddim(self, cond: torch.Tensor, gen: torch.Generator,
                    n_ddim: int) -> torch.Tensor:
        """DDIM eta=0 over `n_ddim` timesteps; line-by-line twin of the
        ddimSteps>0 branch of web/lib/policy.ts ddpmSample. Initial noise is
        drawn exactly as in sample() (same x_T per seed); no further draws.
        Scalar coefficients are computed in float64 (JS doubles), tensor
        math is float32."""
        B = cond.shape[0]
        x = torch.randn((B, self.act_dim, self.horizon), generator=gen,
                        device=cond.device)
        return self._ddim_loop(x, cond, n_ddim)

    @torch.no_grad()
    def _ddim_loop(self, x: torch.Tensor, cond: torch.Tensor,
                   n_ddim: int) -> torch.Tensor:
        B = cond.shape[0]
        taus = self.ddim_taus(self.n_steps, n_ddim)
        for j, k in enumerate(taus):
            last = j + 1 >= len(taus)
            ab = float(self.abar[k])
            ab_next = 1.0 if last else float(self.abar[taus[j + 1]])
            t = torch.full((B,), k, device=cond.device, dtype=torch.long)
            eps = self.net(x, t, cond)
            x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-1, 1)
            if last:
                x = x0
            else:
                x = math.sqrt(ab_next) * x0 + math.sqrt(1 - ab_next) * eps
        return x.transpose(1, 2).clamp(-1, 1)                  # [B, H, 3]
