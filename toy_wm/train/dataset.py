"""Corpus -> chunk dataset (R1 design §2, §4).

Episodes load in collection order from index.json; success-only filter is
applied HERE, named and counted; the val split is the LAST `val_episodes`
by collection index; composition is printed by the trainer on every run
(LEARNINGS A8/A9). Samples are (2-frame obs, proprio, T_p-action chunk,
supervision mask `sup`); tails pad by repeating the last action and stay
supervised (DP-faithful); only positions after an in-chunk disturbance are
unsupervised, with their labels replaced by the last legitimate action.

Obs/proprio normalization lives here and ONLY here (the deploy policy
imports these functions): pixels /255, effector coords /32 - 1.
"""

import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from toy_wm.data.rollout import _burst_at
from toy_wm.data.schema import read_episode
from toy_wm.world.raster import OBS_PX
from toy_wm.world.scenes4 import (DEST_OBJ, DEST_PED, GOALS4, INSTRUCTIONS4,
                                  INSTRUCTIONS4_STACK, N_DESTS, N_OBJ_COLORS,
                                  N_TILE_COLORS)

# Instruction token ids (world v5, R8 amendment #5; single instruction):
# int64 [obj, dest] = (object colour id 0-3, destination id: the goal
# tile's colour id 0-3, DEST_PED 4 for the pedestal or DEST_OBJ 5 for "on
# the other object", a stack, R9 design #44). NULL ids pad the
# embedding tables (a NULL instruction is refused at deploy). The policy
# takes ONE instruction; two-instruction scenes are driven one pair at a
# time by the caller.
OBJ_NULL = N_OBJ_COLORS       # 4
DEST_NULL = N_DESTS           # 6
N_OBJ_IDS = N_OBJ_COLORS + 1  # 5
N_DEST_IDS = N_DESTS + 1      # 7
INSTR_LEN = 2
NULL_INSTR = (OBJ_NULL, DEST_NULL)


def norm_pixels(frames: torch.Tensor) -> torch.Tensor:
    """uint8 [..., OBS_PX, OBS_PX, 3] -> float32 [..., 3, OBS_PX, OBS_PX]
    in [0, 1]."""
    x = frames.to(torch.float32) / 255.0
    return x.permute(*range(frames.dim() - 3), -1, -3, -2).contiguous()


def norm_proprio(p: torch.Tensor) -> torch.Tensor:
    """(eff_x, eff_z, grip_prev, latched) -> coords to [-1,1], flags as-is."""
    out = p.clone().to(torch.float32)
    out[..., 0] = out[..., 0] / 32.0 - 1.0
    out[..., 1] = out[..., 1] / 32.0 - 1.0
    return out


def _need_scene(sc, who: str) -> None:
    if not isinstance(sc, dict) or "objects" not in sc:
        raise ValueError(f"{who}: scene has no objects: "
                         f"{sorted(sc) if isinstance(sc, dict) else sc!r}")


def _colour_ids(sc: dict, who: str) -> tuple:
    """((object colour ids), (tile colour ids)) of a v5 scene dict, each
    two distinct in range; anything else raises."""
    oc = tuple(o["color_idx"] for o in sc["objects"])
    tc = tuple(sc["tile_colors"])
    for ids, n, what in ((oc, N_OBJ_COLORS, "object"),
                         (tc, N_TILE_COLORS, "tile")):
        if len(ids) != 2 or len(set(ids)) != 2 or any(
                isinstance(c, bool) or not isinstance(c, int)
                or not 0 <= c < n for c in ids):
            raise ValueError(f"{who}: bad {what} colours {ids!r}")
    return oc, tc


def stack_legal_dict(sc: dict, obj_slot: int) -> bool:
    """scenes4.stack_legal on a scene dict: "put object obj_slot on the
    other object" is legal iff the other object is a block (a test pins
    the two to each other)."""
    return sc["objects"][1 - obj_slot]["shape"] == "block"


def instr_ids(sc: dict) -> np.ndarray:
    """Instruction token ids int64 [2] = [object colour id, destination
    id] from a bound single-instruction scene dict (Task4Spec: obj_slot +
    goal_slot). A two-instruction scene dict (`pairs`), an unbound scene
    and any malformed dict (no objects, half an instruction, bad slot or
    colours) raise."""
    _need_scene(sc, "instr_ids")
    if "pairs" in sc:
        raise ValueError("instr_ids: the policy takes one instruction; "
                         "two-instruction scenes are driven one pair at a "
                         "time")
    has_obj, has_goal = "obj_slot" in sc, "goal_slot" in sc
    if has_obj != has_goal:
        raise ValueError(f"instr_ids: half an instruction in {sorted(sc)}")
    if not has_obj:
        raise ValueError(f"instr_ids: scene has no instruction (no "
                         f"obj_slot/goal_slot): {sorted(sc)}")
    slot, goal = sc["obj_slot"], sc["goal_slot"]
    if isinstance(slot, bool) or slot not in (0, 1):
        raise ValueError(f"instr_ids: bad obj_slot {slot!r}")
    if goal not in GOALS4:
        raise ValueError(f"instr_ids: bad goal_slot {goal!r}")
    oc, tc = _colour_ids(sc, "instr_ids")
    if goal == "obj" and not stack_legal_dict(sc, slot):
        raise ValueError(f"instr_ids: illegal stack instruction "
                         f"({slot}, obj): the other object is a "
                         f"{sc['objects'][1 - slot]['shape']}, not a block")
    dest = {"tile_a": tc[0], "tile_b": tc[1], "ped": DEST_PED,
            "obj": DEST_OBJ}[goal]
    return np.array([oc[slot], dest], dtype=np.int64)


# aux_targets_instr layout (22-d): per object colour id c, [3c:3c+3] =
# (present, x0n, is_block); per tile colour id c, [AUX_OBJ_END + 2c:+2] =
# (present, xn); then the pedestal (present, xn). x0n is the START x in
# the static function; the trainer replaces it per frame (R8 #38).
AUX_OBJ_END = 3 * N_OBJ_COLORS                     # 12
AUX_PED = AUX_OBJ_END + 2 * N_TILE_COLORS          # 20
AUX_DIM_INSTR = AUX_PED + 2                        # 22


def aux_targets_instr(sc: dict) -> np.ndarray:
    """Instruction-INDEPENDENT ssm_aux targets, per colour (layout above).
    x normalised like x0 (x/32 - 1); colours absent from the scene are
    all-zero (present = mask). Static (frame-0) labels: the trainer
    replaces the object-x entries per frame (frame_object_labels, R8
    #38)."""
    _need_scene(sc, "aux_targets_instr")
    oc, tc = _colour_ids(sc, "aux_targets_instr")
    aux = np.zeros(AUX_DIM_INSTR, dtype=np.float32)
    for c, ospec in zip(oc, sc["objects"]):
        aux[3 * c] = 1.0
        aux[3 * c + 1] = ospec["x0"] / 32.0 - 1.0
        aux[3 * c + 2] = 1.0 if ospec["shape"] == "block" else 0.0
    for c, key in zip(tc, ("tile_xa", "tile_xb")):
        aux[AUX_OBJ_END + 2 * c] = 1.0
        aux[AUX_OBJ_END + 2 * c + 1] = sc[key] / 32.0 - 1.0
    aux[AUX_PED] = 1.0
    aux[AUX_PED + 1] = sc["ped_x"] / 32.0 - 1.0
    return aux


AUX_DIM_GROUND = 3
_GOAL_X_KEY = {"tile_a": "tile_xa", "tile_b": "tile_xb", "ped": "ped_x"}


def _dest_x0(sc: dict, obj_slot: int, goal: str) -> float:
    """The destination's x in the static (frame-0) function: a tile's or
    the pedestal's x, or for a stack the BASE (the other object)'s start
    x (per frame the trainer replaces it, as for the commanded object)."""
    if goal == "obj":
        return sc["objects"][1 - obj_slot]["x0"]
    return sc[_GOAL_X_KEY[goal]]


def aux_targets_ground(sc: dict) -> np.ndarray:
    """Instruction-GROUNDED aux targets for instr == "filmg" models (the
    FiLM trunk sees the instruction, so its cond vector can be asked where
    the instruction points): 3-d = (present, commanded object's x0n,
    commanded destination's xn; for a stack the base object's x). Static
    (frame-0) labels: the trainer replaces the object-x entry, and the
    destination x of a stack, per frame (R8 #38, R9 #44). Validates the scene
    through instr_ids (two-instruction scenes raise)."""
    instr_ids(sc)
    return np.array([1.0,
                     sc["objects"][sc["obj_slot"]]["x0"] / 32.0 - 1.0,
                     _dest_x0(sc, sc["obj_slot"], sc["goal_slot"]) / 32.0
                     - 1.0],
                    dtype=np.float32)


ALT_INSTRUCTIONS = INSTRUCTIONS4 + INSTRUCTIONS4_STACK
N_ALT = len(ALT_INSTRUCTIONS)                      # 8


def alt_instr_tables(sc: dict) -> tuple:
    """(ids int64 [N_ALT, 2], ground float32 [N_ALT, 3], legal bool
    [N_ALT]): instr_ids and aux_targets_ground of the scene under each of
    ALT_INSTRUCTIONS = its six placement instructions (INSTRUCTIONS4
    order) then its two stack instructions (R9 #44). A stack whose base
    is a ball is ILLEGAL: legal False, ids all-NULL, ground zeros; the
    trainer samples legal rows only. STATIC (frame-0) table: the grounded
    object x (and a stack's base x) is the START x; the trainer
    overwrites it per frame (frame_object_labels, R8 design #38). Takes any bound
    single-instruction scene dict (same validation as instr_ids). Both
    functions read only objects/colours/tile_x*/ped_x/obj_slot/goal_slot,
    so rebinding the two slot keys is exact (band, goal_x etc. unused)."""
    instr_ids(sc)
    ids, ground, legal = [], [], []
    for o, g in ALT_INSTRUCTIONS:
        if g == "obj" and not stack_legal_dict(sc, o):
            ids.append(np.array(NULL_INSTR, dtype=np.int64))
            ground.append(np.zeros(AUX_DIM_GROUND, dtype=np.float32))
            legal.append(False)
            continue
        alt = {**sc, "obj_slot": o, "goal_slot": g}
        ids.append(instr_ids(alt))
        ground.append(aux_targets_ground(alt))
        legal.append(True)
    return np.stack(ids), np.stack(ground), np.array(legal, dtype=bool)


def object_x_frames(arrays: dict, n_obj: int, T: int) -> np.ndarray:
    """float32 [T, n_obj]: object i's CURRENT x at frame t (t = 0..T-1),
    from the stored `priv_state` (layout [eff_x, eff_z] then per body
    [x, z, angle, vx, vz]; body i is scene["objects"][i]). LABEL SIDE
    ONLY: priv_state never enters a model input (SPEC A7; R8 design #38).
    The quantity is `ObsObject.x`. Raises if priv_state is missing, has
    the wrong width or fewer than T rows."""
    if "priv_state" not in arrays:
        raise ValueError("object_x_frames: episode has no priv_state")
    ps = np.asarray(arrays["priv_state"])
    if ps.ndim != 2 or ps.shape[1] != 2 + 5 * n_obj:
        raise ValueError(f"object_x_frames: priv_state shape {ps.shape}, "
                         f"expected [rows, {2 + 5 * n_obj}]")
    if ps.shape[0] < T:
        raise ValueError(f"object_x_frames: priv_state has {ps.shape[0]} "
                         f"rows, need {T}")
    return ps[:T, 2::5][:, :n_obj].astype(np.float32)


def frame_object_labels(sc: dict, obj_x: np.ndarray) -> tuple:
    """Per-frame aux labels of a bound scene: (aux_instr [T,22],
    aux_ground [T,3], alt_instr [T,N_ALT,2], alt_ground [T,N_ALT,3],
    alt_legal [N_ALT] bool). The static functions are tiled over T frames,
    then every object-x entry (the per-colour object x, the commanded
    object's x, the x of the object each alternative instruction names)
    and every stack destination x (the OTHER object's x) is replaced by
    that object's x at the frame (obj_x [T, 2], x/32 - 1). R8 design #38,
    R9 #44."""
    obj_x = np.asarray(obj_x, dtype=np.float32)
    T = obj_x.shape[0]
    if obj_x.ndim != 2 or obj_x.shape[1] != 2:
        raise ValueError(f"frame_object_labels: obj_x shape {obj_x.shape}")
    xn = obj_x / 32.0 - 1.0
    oc, _ = _colour_ids(sc, "frame_object_labels")
    auxi = np.tile(aux_targets_instr(sc), (T, 1))
    for i, c in enumerate(oc):
        auxi[:, 3 * c + 1] = xn[:, i]
    auxg = np.tile(aux_targets_ground(sc), (T, 1))
    auxg[:, 1] = xn[:, sc["obj_slot"]]
    if sc["goal_slot"] == "obj":
        auxg[:, 2] = xn[:, 1 - sc["obj_slot"]]
    alt_i, alt_g, alt_l = alt_instr_tables(sc)
    alti = np.tile(alt_i, (T, 1, 1))
    altg = np.tile(alt_g, (T, 1, 1))
    for k, (o, g) in enumerate(ALT_INSTRUCTIONS):
        if not alt_l[k]:
            continue
        altg[:, k, 1] = xn[:, o]
        if g == "obj":
            altg[:, k, 2] = xn[:, 1 - o]
    return auxi, auxg, alti, altg, alt_l


@dataclass
class ChunkDataset:
    frames: torch.Tensor     # [F, OBS_PX, OBS_PX, 3] uint8 (device)
    frame_t: torch.Tensor    # [S] long
    frame_tm1: torch.Tensor  # [S] long
    proprio: torch.Tensor    # [S, 4] float32 raw (normalize at batch time)
    chunks: torch.Tensor     # [S, H, 3] float32
    sup: torch.Tensor        # [S, H] bool supervision mask (False only after a disturbance cut)
    aux_instr: torch.Tensor  # [S, 22] float32 instruction-independent aux
    # targets (aux_targets_instr)
    aux_ground: torch.Tensor  # [S, 3] float32 instruction-grounded aux
    # targets (aux_targets_ground) for instr == "filmg" models
    instr: torch.Tensor      # [S, 2] int64 instruction ids (instr_ids)
    alt_instr: torch.Tensor  # [S, 8, 2] int64 ids of the scene's six
    # placement + two stack instructions (ALT_INSTRUCTIONS order)
    alt_ground: torch.Tensor  # [S, 8, 3] float32 grounded targets under each
    # (object and stack-base x per frame; grounding co-training)
    alt_legal: torch.Tensor  # [S, 8] bool: the row is a legal instruction
    n_samples: int

    def batch(self, idx: torch.Tensor) -> dict:
        return {
            "obs_t": norm_pixels(self.frames[self.frame_t[idx]]),
            "obs_tm1": norm_pixels(self.frames[self.frame_tm1[idx]]),
            "proprio": norm_proprio(self.proprio[idx]),
            "chunks": self.chunks[idx],
            "sup": self.sup[idx],
            "aux_instr": self.aux_instr[idx],
            "aux_ground": self.aux_ground[idx],
            "instr": self.instr[idx],
            "alt_instr": self.alt_instr[idx],
            "alt_ground": self.alt_ground[idx],
            "alt_legal": self.alt_legal[idx],
        }


def _schedule_of(meta: dict, key: str):
    """The schedule of meta[key] if it applied to the saved segment, else
    None. Driver-phase schedules (takeover) applied before the segment."""
    if key not in meta:
        return None
    blk = meta[key]
    if not isinstance(blk, dict) or "schedule" not in blk:
        raise ValueError(f"meta[{key!r}] has no 'schedule': {blk!r}")
    phase = blk.get("phase")
    if phase == "driver":
        return None
    if phase is not None:
        raise ValueError(f"meta[{key!r}] unknown phase {phase!r}")
    sched = blk["schedule"]
    if not isinstance(sched, list):
        raise ValueError(f"meta[{key!r}]['schedule'] is not a list")
    return sched


def disturbed_steps(meta: dict, T: int) -> np.ndarray:
    """bool [T]: step t's transition is disturbed (a burst is active per
    rollout._burst_at, or a shake event has t == step) by a schedule that
    applied to the saved segment. Driver-phase schedules mask nothing."""
    out = np.zeros(T, dtype=bool)
    bursts = _schedule_of(meta, "perturb")
    if bursts is not None:
        for b in bursts:
            if not all(k in b for k in ("start", "length")):
                raise ValueError(f"unrecognised burst entry: {b!r}")
        for t in range(T):
            if _burst_at(bursts, t) is not None:
                out[t] = True
    shakes = _schedule_of(meta, "shake")
    if shakes is not None:
        for ev in shakes:
            if "t" not in ev:
                raise ValueError(f"unrecognised shake entry: {ev!r}")
            if 0 <= ev["t"] < T:
                out[ev["t"]] = True
    return out


def _episode_samples(arrays: dict, horizon: int, meta: dict) -> tuple:
    T = arrays["actions"].shape[0]
    obs = arrays["obs"]                      # [T+1, OBS_PX, OBS_PX, 3]
    chunks = np.zeros((T, horizon, 3), dtype=np.float32)
    sup = np.ones((T, horizon), dtype=bool)
    dist = disturbed_steps(meta, T)
    n_masked = 0
    for t in range(T):
        end = min(t + horizon, T)
        n = end - t
        chunks[t, :n] = arrays["actions"][t:end]
        chunks[t, n:] = arrays["actions"][end - 1]   # repeat-last padding
        # label k (step t+k) is legitimate iff no step in [t, t+k-1] was
        # disturbed: cut k > d - t for the first disturbed d >= t. Cut
        # positions are unsupervised and relabelled with the last
        # legitimate action, so post-disturbance actions never enter the
        # network, even as noised input. Tail padding stays supervised.
        hit = np.flatnonzero(dist[t:end])
        if hit.size:
            cut = int(hit[0]) + 1
            n_masked += max(n - cut, 0)    # real (non-padding) positions
            sup[t, cut:] = False
            chunks[t, cut:] = chunks[t, cut - 1]
    frame_t = np.arange(T)
    frame_tm1 = np.maximum(frame_t - 1, 0)           # t=0 duplicates frame 0
    return (obs[: T + 1], frame_t, frame_tm1, arrays["proprio"][:T], chunks,
            sup, n_masked)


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

    masked = {}

    def build(split_rows):
        frames_l, ft_l, ftm1_l, prop_l, ch_l, va_l = \
            [], [], [], [], [], []
        auxi_l, auxg_l, ins_l = [], [], []
        alti_l, altg_l, altl_l = [], [], []
        offset = 0
        for r in split_rows:
            path = os.path.join(r["_dir"], f"{r['episode_id']}.npz")
            arrays, meta = read_episode(path)
            if arrays["obs"].shape[1:] != (OBS_PX, OBS_PX, 3):
                raise ValueError(
                    f"{path}: frames {arrays['obs'].shape[1:]} are not "
                    f"{OBS_PX}x{OBS_PX}x3 (world_version "
                    f"{meta['world_version']}); corpora made before world "
                    "v4 must be re-collected")
            obs, ft, ftm1, prop, ch, va, nm = _episode_samples(
                arrays, horizon, meta)
            masked[r["_dir"]] = masked.get(r["_dir"], 0) + nm
            obj_x = object_x_frames(arrays, len(meta["scene"]["objects"]),
                                    len(ft))
            ai, ag, ali, alg, all_ = frame_object_labels(meta["scene"],
                                                          obj_x)
            auxi_l.append(ai)
            auxg_l.append(ag)
            ins_l.append(np.tile(instr_ids(meta["scene"]), (len(ft), 1)))
            alti_l.append(ali)
            altg_l.append(alg)
            altl_l.append(np.tile(all_, (len(ft), 1)))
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
            sup=torch.from_numpy(np.concatenate(va_l)).to(device),
            aux_instr=torch.from_numpy(np.concatenate(auxi_l)).to(device),
            aux_ground=torch.from_numpy(np.concatenate(auxg_l)).to(device),
            instr=torch.from_numpy(np.concatenate(ins_l)).to(device),
            alt_instr=torch.from_numpy(np.concatenate(alti_l)).to(device),
            alt_ground=torch.from_numpy(np.concatenate(altg_l)).to(device),
            alt_legal=torch.from_numpy(np.concatenate(altl_l)).to(device),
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
    train_ds, val_ds = build(split["train"]), build(split["val"])
    # chunk positions un-supervised because a disturbance (burst/shake)
    # precedes them inside the chunk; per corpus dir, train + val.
    report["chunk_disturbance_masked"] = dict(sorted(masked.items()))
    return train_ds, val_ds, report
