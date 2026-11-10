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


class Trunk(nn.Module):
    """Keypoint-COORDINATE trunk (the R1-R6 "ssm" trunk; the ssm_aux
    variant differs only by an aux head on the cond vector, which lives
    in PolicyModel). Returns the cond vector and the proprio features
    (the R6 critic encoder consumes both)."""

    def __init__(self, num_kp: int, cond_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
        )
        self.ssm = SpatialSoftmax(64, num_kp, 8)
        self.proprio_mlp = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32))
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * num_kp * 2 + 32, 256), nn.ReLU(),
            nn.Linear(256, cond_dim))
        self.num_kp = num_kp
        self.cond_dim = cond_dim

    def forward(self, obs_t: torch.Tensor, obs_tm1: torch.Tensor,
                proprio: torch.Tensor) -> dict:
        B = obs_t.shape[0]
        both = torch.cat([obs_t, obs_tm1], dim=0)
        enc = self.ssm(self.conv(both)).flatten(1)          # [2B, K*2]
        pfeat = self.proprio_mlp(proprio)
        cond = self.cond_mlp(torch.cat([enc[:B], enc[B:], pfeat], dim=-1))
        return {"cond": cond, "pfeat": pfeat}
