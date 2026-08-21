"""Corpus -> chunk dataset (R1 design §2, §4).

Episodes load in collection order from index.json; success-only filter is
applied HERE, named and counted; the val split is the LAST `val_episodes`
by collection index; composition is printed by the trainer on every run
(LEARNINGS A8/A9). Samples are (2-frame obs, proprio, T_p-action chunk,
valid mask); tails pad by repeating the last action.

Obs/proprio normalization lives here and ONLY here (the deploy policy
imports these functions): pixels /255, effector coords /32 - 1.
"""

import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from toy_wm.data.schema import read_episode


def norm_pixels(frames: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 64, 64, 3] -> float32 [..., 3, 64, 64] in [0, 1]."""
    x = frames.to(torch.float32) / 255.0
    return x.permute(*range(frames.dim() - 3), -1, -3, -2).contiguous()


def norm_proprio(p: torch.Tensor) -> torch.Tensor:
    """(eff_x, eff_z, grip_prev, latched) -> coords to [-1,1], flags as-is."""
    out = p.clone().to(torch.float32)
    out[..., 0] = out[..., 0] / 32.0 - 1.0
    out[..., 1] = out[..., 1] / 32.0 - 1.0
    return out


@dataclass
class ChunkDataset:
    frames: torch.Tensor     # [F, 64, 64, 3] uint8 (device)
    frame_t: torch.Tensor    # [S] long
    frame_tm1: torch.Tensor  # [S] long
    proprio: torch.Tensor    # [S, 4] float32 raw (normalize at batch time)
    chunks: torch.Tensor     # [S, H, 3] float32
    valid: torch.Tensor      # [S, H] bool
    stage: torch.Tensor      # [S] uint8 (255 = none; v1 episodes all-255)
    n_samples: int

    def batch(self, idx: torch.Tensor) -> dict:
        return {
            "obs_t": norm_pixels(self.frames[self.frame_t[idx]]),
            "obs_tm1": norm_pixels(self.frames[self.frame_tm1[idx]]),
            "proprio": norm_proprio(self.proprio[idx]),
            "chunks": self.chunks[idx],
            "valid": self.valid[idx],
            "stage": self.stage[idx],
        }


def _episode_samples(arrays: dict, horizon: int) -> tuple:
    T = arrays["actions"].shape[0]
    obs = arrays["obs"]                      # [T+1, 64, 64, 3]
    chunks = np.zeros((T, horizon, 3), dtype=np.float32)
    valid = np.zeros((T, horizon), dtype=bool)
    for t in range(T):
        end = min(t + horizon, T)
        n = end - t
        chunks[t, :n] = arrays["actions"][t:end]
        chunks[t, n:] = arrays["actions"][end - 1]   # repeat-last padding
        valid[t, :n] = True
    frame_t = np.arange(T)
    frame_tm1 = np.maximum(frame_t - 1, 0)           # t=0 duplicates frame 0
    stage = arrays["stage"][:T] if "stage" in arrays \
        else np.full(T, 255, dtype=np.uint8)
    return (obs[: T + 1], frame_t, frame_tm1, arrays["proprio"][:T], chunks,
            valid, stage)


def load_corpus(demos_dir: str, horizon: int, val_episodes: int,
                device: str) -> tuple:
    """-> (train ChunkDataset, val ChunkDataset, report dict)."""
    with open(os.path.join(demos_dir, "index.json")) as f:
        index = json.load(f)
    rows = index["episodes"]                          # collection order
    kept, excluded = [], []
    for r in rows:
        (kept if r["success"] else excluded).append(r)
    if len(kept) <= val_episodes:
        raise ValueError("not enough successful episodes for the val split")
    split = {"train": kept[: len(kept) - val_episodes],
             "val": kept[len(kept) - val_episodes:]}

    def build(split_rows):
        frames_l, ft_l, ftm1_l, prop_l, ch_l, va_l, st_l = \
            [], [], [], [], [], [], []
        offset = 0
        for r in split_rows:
            arrays, meta = read_episode(
                os.path.join(demos_dir, f"{r['episode_id']}.npz"))
            obs, ft, ftm1, prop, ch, va, st = _episode_samples(arrays, horizon)
            frames_l.append(obs)
            ft_l.append(ft + offset)
            ftm1_l.append(ftm1 + offset)
            prop_l.append(prop)
            ch_l.append(ch)
            va_l.append(va)
            st_l.append(st)
            offset += obs.shape[0]
        return ChunkDataset(
            frames=torch.from_numpy(np.concatenate(frames_l)).to(device),
            frame_t=torch.from_numpy(np.concatenate(ft_l)).long().to(device),
            frame_tm1=torch.from_numpy(np.concatenate(ftm1_l)).long().to(device),
            proprio=torch.from_numpy(np.concatenate(prop_l)).to(device),
            chunks=torch.from_numpy(np.concatenate(ch_l)).to(device),
            valid=torch.from_numpy(np.concatenate(va_l)).to(device),
            stage=torch.from_numpy(np.concatenate(st_l)).to(device),
            n_samples=int(sum(len(x) for x in ft_l)),
        )

    def comp(split_rows):
        out = {}
        for r in split_rows:
            out[r["band"]] = out.get(r["band"], 0) + 1
        return dict(sorted(out.items()))

    report = {
        "demos_dir": demos_dir,
        "total_collected": len(rows),
        "success_only_filter": {"kept": len(kept), "excluded": len(excluded),
                                "excluded_ids": [r["episode_id"] for r in excluded]},
        "val_split_rule": f"last {val_episodes} successful episodes by collection index",
        "train_episodes": len(split["train"]),
        "val_episodes": len(split["val"]),
        "train_band_composition": comp(split["train"]),
        "val_band_composition": comp(split["val"]),
        "horizon": horizon,
    }
    return build(split["train"]), build(split["val"]), report
