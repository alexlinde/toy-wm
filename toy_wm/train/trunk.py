"""Shared visual trunk (R1 design §4; fidelity diff D1).

Per-frame shared small CNN (GroupNorm) -> spatial-softmax over 32 learned
keypoints -> 64-d per frame; concat 2 frames + proprio MLP -> cond vector.
From scratch, trained end-to-end (DP verified: e2e 94% vs frozen 58%).
Also exposes the raw keypoint coordinates as tokens for act_mini's
cross-attention.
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


KP_FEAT_DIM = 8   # per-keypoint channel-descriptor width (ssm_feat, R4.5)


class Trunk(nn.Module):
    """variant "ssm": keypoint COORDINATES only (the R1-R4 trunk — a
    position extractor; the R4 binding probe showed it discards
    attribute information). variant "ssm_feat" (R4.5 B10 candidate a):
    additionally attention-pools the conv FEATURES at each keypoint and
    appends a reduced per-keypoint descriptor — attributes ride along
    with positions."""

    def __init__(self, num_kp: int, cond_dim: int, variant: str):
        super().__init__()
        if variant not in ("ssm", "ssm_feat"):
            raise ValueError(f"unknown trunk variant {variant!r}")
        self.variant = variant
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
        )
        self.ssm = SpatialSoftmax(64, num_kp, 8)
        self.proprio_mlp = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32))
        per_kp = 2 + (KP_FEAT_DIM if variant == "ssm_feat" else 0)
        self.kp_feat = nn.Linear(64, KP_FEAT_DIM) \
            if variant == "ssm_feat" else None
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * num_kp * per_kp + 32, 256), nn.ReLU(),
            nn.Linear(256, cond_dim))
        self.num_kp = num_kp
        self.cond_dim = cond_dim

    def _encode(self, frames: torch.Tensor) -> tuple:
        """[N,3,64,64] -> (flat vector [N, K*per_kp], coords [N,K,2])."""
        feat = self.conv(frames)
        kp, attn = self.ssm.forward_with_attn(feat)          # [N,K,2]
        if self.variant == "ssm":
            return kp.flatten(1), kp
        pooled = torch.einsum("nkhw,nchw->nkc", attn, feat)  # [N,K,C]
        desc = self.kp_feat(pooled)                          # [N,K,F]
        return torch.cat([kp, desc], dim=-1).flatten(1), kp

    def forward(self, obs_t: torch.Tensor, obs_tm1: torch.Tensor,
                proprio: torch.Tensor) -> dict:
        B = obs_t.shape[0]
        both = torch.cat([obs_t, obs_tm1], dim=0)
        enc, kp = self._encode(both)
        pfeat = self.proprio_mlp(proprio)
        cond = self.cond_mlp(torch.cat([enc[:B], enc[B:], pfeat], dim=-1))
        return {"cond": cond, "kp_t": kp[:B], "kp_tm1": kp[B:],
                "pfeat": pfeat}
