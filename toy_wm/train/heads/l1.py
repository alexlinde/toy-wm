"""l1_mini — deterministic chunked L1 head (R1 design §3): the parent's
unimodal head class under our trunk/chunking/execution. The B1
regime-read reference arm."""

import torch
import torch.nn as nn


class L1Head(nn.Module):
    def __init__(self, act_dim: int, horizon: int, cond_dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, horizon * act_dim),
        )
        self.horizon = horizon
        self.act_dim = act_dim

    def _forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.mlp(cond).reshape(-1, self.horizon, self.act_dim)

    def loss(self, cond: torch.Tensor, chunks: torch.Tensor,
             valid: torch.Tensor) -> torch.Tensor:
        a_hat = self._forward(cond)
        return (torch.abs(chunks - a_hat) * valid[..., None]).sum() / \
            (valid.sum() * chunks.shape[-1]).clamp(min=1)

    @torch.no_grad()
    def sample(self, cond: torch.Tensor) -> torch.Tensor:
        return self._forward(cond).clamp(-1, 1)
