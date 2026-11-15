"""Shared visual trunk (R1 design §4; fidelity diff D1).

Per-frame shared small CNN (GroupNorm; three stride-2 blocks then one
stride-1 block: an OBS_PX/8 feature map, receptive field 31 px = 15.5 u at
world v4's 2 px/u) -> spatial-softmax over 32 learned keypoints -> 64-d
per frame; concat 2 frames + proprio MLP -> cond vector.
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


CONV_CHANNELS = (32, 64, 64, 64)   # the four conv blocks (FiLM targets)
CONV_STRIDES = (2, 2, 2, 1)        # 3x3 kernels, padding 1
FILM_HIDDEN = 128
# FiLM generator modes (R8 amendment #29, pilot BIND): "joint" = one MLP
# over the concatenated instruction vector (the recipe); "additive" = one
# MLP on the object half and one on the destination half, outputs summed.
FILM_MODES = ("joint", "additive")


def _film_generator(in_dim: int) -> nn.Sequential:
    """Linear(in_dim -> FILM_HIDDEN) -> ReLU -> Linear(-> 2*sum(CONV_
    CHANNELS)), last layer zero-initialised (blind to the instruction at
    init)."""
    gen = nn.Sequential(
        nn.Linear(in_dim, FILM_HIDDEN), nn.ReLU(),
        nn.Linear(FILM_HIDDEN, 2 * sum(CONV_CHANNELS)))
    nn.init.zeros_(gen[2].weight)
    nn.init.zeros_(gen[2].bias)
    return gen


class Trunk(nn.Module):
    """Keypoint-COORDINATE trunk (the R1-R6 "ssm" trunk; the ssm_aux
    variant differs only by an aux head on the cond vector, which lives
    in PolicyModel). Returns the cond vector and the proprio features.

    A FiLM generator maps the film_dim instruction vector to per-channel
    (dgamma, beta) for each of the four conv blocks, applied after
    GroupNorm and before ReLU as x * (1 + dgamma) + beta, the same for
    both frames. Its last layer is zero-initialised, so at init the trunk
    is blind to the instruction.

    film_mode (FILM_MODES): "joint" is ONE generator over the whole
    film_dim vector (Linear -> ReLU -> Linear). "additive" (R8 amendment
    #29, arm F) is two generators of the same shape, film_obj on the first
    half of the vector (the object embedding) and film_dest on the second
    (the destination embedding), each with its own zero-initialised last
    layer; their (dgamma, beta) outputs are summed and applied exactly as
    in joint mode. Joint mode builds the same modules in the same order as
    before the switch existed (parameter names, shapes and init RNG draws
    unchanged).

    ssm_grid: side of the final feature map (OBS_PX // 8), which the
    spatial softmax's coordinate buffers must match."""

    def __init__(self, num_kp: int, cond_dim: int, film_dim: int,
                 ssm_grid: int, film_mode: str):
        super().__init__()
        if film_mode not in FILM_MODES:
            raise ValueError(f"unknown film_mode {film_mode!r} "
                             f"(one of {FILM_MODES})")
        if film_mode == "additive" and film_dim % 2:
            raise ValueError(f"additive FiLM needs an even film_dim "
                             f"(object half + destination half), got "
                             f"{film_dim}")
        layers, c_in = [], 3
        for ch, stride in zip(CONV_CHANNELS, CONV_STRIDES):
            layers += [nn.Conv2d(c_in, ch, 3, stride=stride, padding=1),
                       nn.GroupNorm(8, ch), nn.ReLU()]
            c_in = ch
        self.conv = nn.Sequential(*layers)
        self.ssm = SpatialSoftmax(CONV_CHANNELS[-1], num_kp, ssm_grid)
        self.proprio_mlp = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32))
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * num_kp * 2 + 32, 256), nn.ReLU(),
            nn.Linear(256, cond_dim))
        self.num_kp = num_kp
        self.cond_dim = cond_dim
        self.film_dim = film_dim
        self.film_mode = film_mode
        if film_mode == "joint":
            self.film = _film_generator(film_dim)
        else:
            self.film_obj = _film_generator(film_dim // 2)
            self.film_dest = _film_generator(film_dim // 2)

    def film_params(self, film_vec: torch.Tensor) -> torch.Tensor:
        """[N, film_dim] instruction vector -> [N, 2*sum(CONV_CHANNELS)]
        per-block (dgamma, beta), block-major."""
        if self.film_mode == "joint":
            return self.film(film_vec)
        h = self.film_dim // 2
        return self.film_obj(film_vec[:, :h]) + self.film_dest(film_vec[:, h:])

    def _conv_film(self, x: torch.Tensor, film_vec: torch.Tensor) -> torch.Tensor:
        """The conv stack with FiLM after each GroupNorm. film_vec [2B, d]."""
        params = self.film_params(film_vec)                  # [2B, 2*sumC]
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
        """film_vec: [B, film_dim] instruction vector."""
        B = obs_t.shape[0]
        both = torch.cat([obs_t, obs_tm1], dim=0)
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
