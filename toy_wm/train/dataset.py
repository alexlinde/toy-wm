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


def aux_targets(sc: dict) -> np.ndarray:
    """ssm_aux reconstruction targets (8-d: 2 slots x (present, x0, goal,
    is_block)) from an episode's scene dict. Forms: F2/F4.5 (`goals`),
    F4 Task4Spec (`obj_slot`), F1 (`goal_x`+`target_idx`), F3 (`ped_x`+
    `target_idx`), teacher-free (`kind` tf1/tf2; no goal x exists -> 0).
    Anything else raises."""
    if "objects" not in sc:
        raise ValueError(f"aux_targets: scene has no objects: {sorted(sc)}")
    if "goals" in sc:
        goals = {g[0]: g[1] for g in sc["goals"]} \
            if isinstance(sc["goals"][0], list) else {}
    elif "obj_slot" in sc:
        # F4 bound instruction (Task4Spec dict): the commanded slot's goal
        # from its goal_slot; other slot goal-less
        gx = {"tile_a": sc.get("tile_xa"), "tile_b": sc.get("tile_xb"),
              "ped": sc.get("ped_x")}[sc["goal_slot"]]
        goals = {sc["obj_slot"]: gx}
    elif "goal_x" in sc and "target_idx" in sc:        # F1: push
        goals = {sc["target_idx"]: sc["goal_x"]}
    elif "ped_x" in sc and "target_idx" in sc:         # F3: pick-place
        goals = {sc["target_idx"]: sc["ped_x"]}
    elif sc.get("kind") in ("tf1", "tf2"):             # teacher-free
        goals = {}
    else:
        raise ValueError(f"aux_targets: unknown scene form {sorted(sc)}")
    aux = np.zeros(8, dtype=np.float32)
    for slot, ospec in enumerate(sc["objects"][:2]):
        base_i = slot * 4
        aux[base_i] = 1.0
        aux[base_i + 1] = ospec["x0"] / 32.0 - 1.0
        gx = goals.get(slot)
        aux[base_i + 2] = (gx / 32.0 - 1.0) if gx is not None else 0.0
        aux[base_i + 3] = 1.0 if ospec["shape"] == "block" else 0.0
    return aux


@dataclass
class ChunkDataset:
    frames: torch.Tensor     # [F, 64, 64, 3] uint8 (device)
    frame_t: torch.Tensor    # [S] long
    frame_tm1: torch.Tensor  # [S] long
    proprio: torch.Tensor    # [S, 4] float32 raw (normalize at batch time)
    chunks: torch.Tensor     # [S, H, 3] float32
    valid: torch.Tensor      # [S, H] bool
    aux: torch.Tensor        # [S, 8] float32 per-slot (present, x0n,
    # goaln, shape) — ssm_aux reconstruction targets (R4.5); zeros when
    # the scene carries no slot/goal structure
    n_samples: int

    def batch(self, idx: torch.Tensor) -> dict:
        return {
            "obs_t": norm_pixels(self.frames[self.frame_t[idx]]),
            "obs_tm1": norm_pixels(self.frames[self.frame_tm1[idx]]),
            "proprio": norm_proprio(self.proprio[idx]),
            "chunks": self.chunks[idx],
            "valid": self.valid[idx],
            "aux": self.aux[idx],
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
    return (obs[: T + 1], frame_t, frame_tm1, arrays["proprio"][:T], chunks,
            valid)


def load_corpus(demo_specs, horizon: int, val_episodes: int,
                device: str) -> tuple:
    """Plain corpus load (no train-only corpora); see load_corpus_ext."""
    return load_corpus_ext(demo_specs, [], horizon, val_episodes, device)


def load_corpus_ext(demo_specs, train_only_specs, horizon: int,
                    val_episodes: int, device: str) -> tuple:
    """train_only_specs: list of (family_id, dir) whose successful episodes
    go ENTIRELY to train and never to val (R6 self-imitation: own rollouts
    must not enter the val set; val stays the original demo rule).
    demo_specs: list of (family_id, demos_dir) — a single-family corpus
    is a 1-list; family_id is a corpus LABEL (report keys only, since the
    task token was removed). Val split = last `val_episodes` successful episodes PER
    corpus (A8: composition printed by the trainer).
    -> (train ChunkDataset, val ChunkDataset, report dict)."""
    split = {"train": [], "val": []}
    excluded_all = []
    per_family = {}
    for fam_id, demos_dir in demo_specs:
        with open(os.path.join(demos_dir, "index.json")) as f:
            index = json.load(f)
        rows = index["episodes"]                      # collection order
        kept, excluded = [], []
        for r in rows:
            rr = dict(r)
            rr["_dir"] = demos_dir
            (kept if r["success"] else excluded).append(rr)
        if len(kept) <= val_episodes:
            raise ValueError(f"{demos_dir}: not enough successes for val")
        split["train"] += kept[: len(kept) - val_episodes]
        split["val"] += kept[len(kept) - val_episodes:]
        excluded_all += excluded
        per_family[str(fam_id)] = {"dir": demos_dir, "total": len(rows),
                                   "kept": len(kept),
                                   "excluded": len(excluded)}

    train_only_report = {}
    for fam_id, d in train_only_specs:
        with open(os.path.join(d, "index.json")) as f:
            rows = json.load(f)["episodes"]
        kept, excluded = [], []
        for r in rows:
            rr = dict(r)
            rr["_dir"] = d
            (kept if r["success"] else excluded).append(rr)
        split["train"] += kept
        excluded_all += excluded
        train_only_report[d] = {"family": str(fam_id), "total": len(rows),
                                "kept": len(kept), "excluded": len(excluded)}

    def build(split_rows):
        frames_l, ft_l, ftm1_l, prop_l, ch_l, va_l, aux_l = \
            [], [], [], [], [], [], []
        offset = 0
        for r in split_rows:
            arrays, meta = read_episode(
                os.path.join(r["_dir"], f"{r['episode_id']}.npz"))
            obs, ft, ftm1, prop, ch, va = _episode_samples(arrays, horizon)
            aux = aux_targets(meta["scene"])  # fail loudly: scene required
            aux_l.append(np.tile(aux, (len(ft), 1)))
            frames_l.append(obs)
            ft_l.append(ft + offset)
            ftm1_l.append(ftm1 + offset)
            prop_l.append(prop)
            ch_l.append(ch)
            va_l.append(va)
            offset += obs.shape[0]
        return ChunkDataset(
            frames=torch.from_numpy(np.concatenate(frames_l)).to(device),
            frame_t=torch.from_numpy(np.concatenate(ft_l)).long().to(device),
            frame_tm1=torch.from_numpy(np.concatenate(ftm1_l)).long().to(device),
            proprio=torch.from_numpy(np.concatenate(prop_l)).to(device),
            chunks=torch.from_numpy(np.concatenate(ch_l)).to(device),
            valid=torch.from_numpy(np.concatenate(va_l)).to(device),
            aux=torch.from_numpy(np.concatenate(aux_l)).to(device),
            n_samples=int(sum(len(x) for x in ft_l)),
        )

    def comp(split_rows):
        out = {}
        for r in split_rows:
            out[r["band"]] = out.get(r["band"], 0) + 1
        return dict(sorted(out.items()))

    report = {
        "per_family": per_family,
        "success_only_filter": {"excluded": len(excluded_all),
                                "excluded_ids": [r["episode_id"]
                                                 for r in excluded_all]},
        "val_split_rule": f"last {val_episodes} successful episodes per "
                          "corpus by collection index",
        "train_episodes": len(split["train"]),
        "val_episodes": len(split["val"]),
        "train_band_composition": comp(split["train"]),
        "val_band_composition": comp(split["val"]),
        "horizon": horizon,
    }
    if train_only_specs:
        report["train_only"] = train_only_report
    return build(split["train"]), build(split["val"]), report
