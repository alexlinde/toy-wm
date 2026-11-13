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
from toy_wm.world.scenes4 import GOALS4

# Instruction token ids (instr != "none" models). An instruction is up to
# TWO (object, goal) pairs -> int64 [obj1, goal1, obj2, goal2]; both pairs
# share the same two embedding tables. Goal ids follow GOALS4 order.
OBJ_NULL = 2                  # object ids: slot 0, slot 1, NULL
GOAL_NULL = 3                 # goal ids: tile_a 0, tile_b 1, ped 2, NULL
N_OBJ_IDS = 3
N_GOAL_IDS = 4
INSTR_LEN = 4
NULL_INSTR = (OBJ_NULL, GOAL_NULL, OBJ_NULL, GOAL_NULL)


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
    is_block)) from an episode's scene dict. Forms: F2 (`goals`),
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


def _instr_pair(obj_slot, goal_slot) -> tuple:
    if isinstance(obj_slot, bool) or obj_slot not in (0, 1):
        raise ValueError(f"instr_ids: bad obj_slot {obj_slot!r}")
    if goal_slot not in GOALS4:
        raise ValueError(f"instr_ids: bad goal_slot {goal_slot!r}")
    return int(obj_slot), GOALS4.index(goal_slot)


def instr_ids(sc: dict) -> np.ndarray:
    """Instruction token ids int64 [4] = [obj1, goal1, obj2, goal2] from an
    episode's scene dict. A Task4Spec dict (`obj_slot` + `goal_slot`) is
    one bound pair, second pair NULL; a Task4x2Spec dict (`pairs`) is two
    pairs in instruction order; a scene with no bound instruction
    (F1-F3, teacher-free, unbound Scene4Spec) is all-NULL. Malformed
    (no objects, half an instruction, out-of-vocabulary slot) raises."""
    if not isinstance(sc, dict) or "objects" not in sc:
        raise ValueError(f"instr_ids: scene has no objects: "
                         f"{sorted(sc) if isinstance(sc, dict) else sc!r}")
    # Two-pair scenes (F4x2 Task4x2Spec dict): `pairs` = [[obj, goal],
    # [obj, goal]] in instruction order -> ids in that order.
    has_obj, has_goal = "obj_slot" in sc, "goal_slot" in sc
    if has_obj != has_goal:
        raise ValueError(f"instr_ids: half an instruction in {sorted(sc)}")
    if "pairs" in sc:
        if has_obj:
            raise ValueError(f"instr_ids: both pairs and obj_slot in "
                             f"{sorted(sc)}")
        raw = sc["pairs"]
        if not isinstance(raw, (list, tuple)) or not raw \
                or any(not isinstance(p, (list, tuple)) or len(p) != 2
                       for p in raw):
            raise ValueError(f"instr_ids: malformed pairs {raw!r}")
        pairs = [_instr_pair(o, g) for o, g in raw]
    else:
        pairs = [_instr_pair(sc["obj_slot"], sc["goal_slot"])] \
            if has_obj else []
    if len(pairs) > INSTR_LEN // 2:
        raise ValueError(f"instr_ids: {len(pairs)} pairs > 2")
    out = np.array(NULL_INSTR, dtype=np.int64)
    for i, (o, g) in enumerate(pairs):
        out[2 * i], out[2 * i + 1] = o, g
    return out


AUX_DIM_INSTR = 12


def aux_targets_instr(sc: dict) -> np.ndarray:
    """Instruction-INDEPENDENT ssm_aux targets for instr != "none" models
    (the trunk cannot see the instruction in "late" mode, so no goal_x):
    12-d = 2 slots x (present, x0n, is_block) then 3 landmarks x
    (present, xn) for tile_a, tile_b, pedestal. x normalised like x0
    (x/32 - 1); absent slots/landmarks are all-zero (present = mask)."""
    if not isinstance(sc, dict) or "objects" not in sc:
        raise ValueError(f"aux_targets_instr: scene has no objects: "
                         f"{sorted(sc) if isinstance(sc, dict) else sc!r}")
    if ("tile_xa" in sc) != ("tile_xb" in sc):
        raise ValueError(f"aux_targets_instr: half a tile pair in "
                         f"{sorted(sc)}")
    aux = np.zeros(AUX_DIM_INSTR, dtype=np.float32)
    for slot, ospec in enumerate(sc["objects"][:2]):
        aux[slot * 3] = 1.0
        aux[slot * 3 + 1] = ospec["x0"] / 32.0 - 1.0
        aux[slot * 3 + 2] = 1.0 if ospec["shape"] == "block" else 0.0
    for j, key in enumerate(("tile_xa", "tile_xb", "ped_x")):
        if key in sc:
            aux[6 + 2 * j] = 1.0
            aux[6 + 2 * j + 1] = sc[key] / 32.0 - 1.0
    return aux


AUX_DIM_GROUND = 6
_GOAL_X_KEY = ("tile_xa", "tile_xb", "ped_x")       # by goal id


def aux_targets_ground(sc: dict) -> np.ndarray:
    """Instruction-GROUNDED aux targets for instr == "filmg" models (the
    FiLM trunk sees the instruction, so its cond vector can be asked where
    the instruction points): 6-d = 2 pairs x (present, commanded object's
    x0n, commanded destination's xn), in instruction order; an absent
    pair is all-zero (present = mask)."""
    ids = instr_ids(sc)
    aux = np.zeros(AUX_DIM_GROUND, dtype=np.float32)
    for k in range(INSTR_LEN // 2):
        o, g = int(ids[2 * k]), int(ids[2 * k + 1])
        if (o, g) == (NULL_INSTR[0], NULL_INSTR[1]):
            continue
        aux[3 * k] = 1.0
        aux[3 * k + 1] = sc["objects"][o]["x0"] / 32.0 - 1.0
        aux[3 * k + 2] = sc[_GOAL_X_KEY[g]] / 32.0 - 1.0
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
    aux_instr: torch.Tensor  # [S, 12] float32 instruction-independent aux
    # targets (aux_targets_instr) for instr != "none" models
    aux_ground: torch.Tensor  # [S, 6] float32 instruction-grounded aux
    # targets (aux_targets_ground) for instr == "filmg" models
    instr: torch.Tensor      # [S, 4] int64 instruction ids (instr_ids)
    n_samples: int

    def batch(self, idx: torch.Tensor) -> dict:
        return {
            "obs_t": norm_pixels(self.frames[self.frame_t[idx]]),
            "obs_tm1": norm_pixels(self.frames[self.frame_tm1[idx]]),
            "proprio": norm_proprio(self.proprio[idx]),
            "chunks": self.chunks[idx],
            "valid": self.valid[idx],
            "aux": self.aux[idx],
            "aux_instr": self.aux_instr[idx],
            "aux_ground": self.aux_ground[idx],
            "instr": self.instr[idx],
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
        auxi_l, auxg_l, ins_l = [], [], []
        offset = 0
        for r in split_rows:
            arrays, meta = read_episode(
                os.path.join(r["_dir"], f"{r['episode_id']}.npz"))
            obs, ft, ftm1, prop, ch, va = _episode_samples(arrays, horizon)
            # the marker-era target is undefined for two-pair scenes (no
            # single commanded goal); such corpora only train instr models
            aux = np.zeros(8, dtype=np.float32) if "pairs" in meta["scene"] \
                else aux_targets(meta["scene"])  # fail loudly otherwise
            aux_l.append(np.tile(aux, (len(ft), 1)))
            auxi_l.append(np.tile(aux_targets_instr(meta["scene"]),
                                  (len(ft), 1)))
            auxg_l.append(np.tile(aux_targets_ground(meta["scene"]),
                                  (len(ft), 1)))
            ins_l.append(np.tile(instr_ids(meta["scene"]), (len(ft), 1)))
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
            aux_instr=torch.from_numpy(np.concatenate(auxi_l)).to(device),
            aux_ground=torch.from_numpy(np.concatenate(auxg_l)).to(device),
            instr=torch.from_numpy(np.concatenate(ins_l)).to(device),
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
