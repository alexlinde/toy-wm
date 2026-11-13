"""Shared visual trunk (R1 design §4; fidelity diff D1).

Per-frame shared small CNN (GroupNorm) -> spatial-softmax over 32 learned
keypoints -> 64-d per frame; concat 2 frames + proprio MLP -> cond vector.
From scratch, trained end-to-end (DP verified: e2e 94% vs frozen 58%).
"""

import torch
import torch.nn as nn


class SpatialSoftmax(nn.Module):
    def __init__(self, in_channels: int, num_kp: int, grid: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, num_kp, 1)
        self.num_kp = num_kp
        # Fixed float32 coordinate buffers (persistent=False: not in the
        # state dict, so existing checkpoints load unchanged). A runtime
        # torch.linspace here gets constant-folded to float64 by the ONNX
        # tracer, poisoning the whole downstream graph.
        coords = torch.linspace(-1.0, 1.0, grid, dtype=torch.float32)
        self.register_buffer("xs", coords.clone(), persistent=False)
        self.register_buffer("ys", coords.clone(), persistent=False)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.forward_with_attn(feat)[0]

    def forward_with_attn(self, feat: torch.Tensor) -> tuple:
        B, _, H, W = feat.shape
        logits = self.proj(feat).reshape(B, self.num_kp, H * W)
        attn = torch.softmax(logits, dim=-1).reshape(B, self.num_kp, H, W)
        ex = (attn.sum(dim=2) * self.xs).sum(-1)     # [B, K]
        ey = (attn.sum(dim=3) * self.ys).sum(-1)     # [B, K]
        return torch.stack([ex, ey], dim=-1), attn   # [B, K, 2], [B,K,H,W]


CONV_CHANNELS = (32, 64, 64)   # the three conv blocks (FiLM targets)
FILM_HIDDEN = 128


class Trunk(nn.Module):
    """Keypoint-COORDINATE trunk (the R1-R6 "ssm" trunk; the ssm_aux
    variant differs only by an aux head on the cond vector, which lives
    in PolicyModel). Returns the cond vector and the proprio features
    (the R6 critic encoder consumes both).

    film_dim > 0 (instr == "film"): a FiLM generator maps a film_dim
    instruction vector to per-channel (dgamma, beta) for each of the three
    conv blocks, applied after GroupNorm and before ReLU as
    x * (1 + dgamma) + beta, the same for both frames. Its last layer is
    zero-initialised, so at init the trunk equals the film_dim == 0 trunk.
    film_dim == 0 builds exactly the pre-instruction module (same params,
    same creation order, same state-dict keys)."""

    def __init__(self, num_kp: int, cond_dim: int, film_dim: int):
        super().__init__()
        c1, c2, c3 = CONV_CHANNELS
        self.conv = nn.Sequential(
            nn.Conv2d(3, c1, 3, stride=2, padding=1), nn.GroupNorm(8, c1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.GroupNorm(8, c2), nn.ReLU(),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.GroupNorm(8, c3), nn.ReLU(),
        )
        self.ssm = SpatialSoftmax(64, num_kp, 8)
        self.proprio_mlp = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32))
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * num_kp * 2 + 32, 256), nn.ReLU(),
            nn.Linear(256, cond_dim))
        self.num_kp = num_kp
        self.cond_dim = cond_dim
        self.film_dim = film_dim
        if film_dim > 0:
            self.film = nn.Sequential(
                nn.Linear(film_dim, FILM_HIDDEN), nn.ReLU(),
                nn.Linear(FILM_HIDDEN, 2 * sum(CONV_CHANNELS)))
            nn.init.zeros_(self.film[2].weight)
            nn.init.zeros_(self.film[2].bias)
        else:
            self.film = None

    def _conv_film(self, x: torch.Tensor, film_vec: torch.Tensor) -> torch.Tensor:
        """The conv stack with FiLM after each GroupNorm. film_vec [2B, d]."""
        params = self.film(film_vec)                         # [2B, 2*sumC]
        off = 0
        for blk, ch in enumerate(CONV_CHANNELS):
            conv, gn, act = self.conv[3 * blk], self.conv[3 * blk + 1], \
                self.conv[3 * blk + 2]
            dgamma = params[:, off:off + ch][:, :, None, None]
            beta = params[:, off + ch:off + 2 * ch][:, :, None, None]
            off += 2 * ch
            x = act(gn(conv(x)) * (1 + dgamma) + beta)
        return x

    def forward(self, obs_t: torch.Tensor, obs_tm1: torch.Tensor,
                proprio: torch.Tensor, film_vec) -> dict:
        """film_vec: [B, film_dim] instruction vector when film_dim > 0,
        else None (anything else raises)."""
        B = obs_t.shape[0]
        both = torch.cat([obs_t, obs_tm1], dim=0)
        if self.film is None:
            if film_vec is not None:
                raise ValueError("Trunk without FiLM was given a film_vec")
            feat = self.conv(both)
        else:
            if film_vec is None:
                raise ValueError("FiLM trunk requires a film_vec (got None)")
            if film_vec.shape != (B, self.film_dim):
                raise ValueError(f"film_vec shape {tuple(film_vec.shape)} != "
                                 f"{(B, self.film_dim)}")
            feat = self._conv_film(both, torch.cat([film_vec, film_vec], 0))
        enc = self.ssm(feat).flatten(1)                      # [2B, K*2]
        pfeat = self.proprio_mlp(proprio)
        cond = self.cond_mlp(torch.cat([enc[:B], enc[B:], pfeat], dim=-1))
        return {"cond": cond, "pfeat": pfeat}
