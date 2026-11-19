"""R9 world-model data loading (design §3-§4).

Corpora are given as `DIR` (every episode) or `DIR@N` (the first N
episodes in the corpus index order; fewer than N refuses). No success
filter: a failed episode is still true dynamics, and the count is
reported. Frames stay uint8 on the training device, as in the policy
dataset (toy_wm/train/dataset.py); normalisation is the policy's
(norm_pixels, norm_proprio) at batch time.

A sample is an anchor (episode, t) with 0 <= t <= T - CHUNK whose FREE
steps L = min(HORIZON, T - t, s - t) are >= CHUNK (s: the first impulse
step s >= t of a shake applied inside the saved segment; none otherwise).
Equivalently J_valid = min(UNROLL, L // CHUNK) >= 1 later points at the
8-step spacing. The anchor set does not depend on the predictor variant
(R9 amendment #8): every variant draws the same anchors.

A batch is drawn at a supervision spacing `every` (the model's
cfg.sup_every: 8, or 4 for step_dense) and returns, for the 1 + P time
points t, t+every, ..., t+HORIZON (P = HORIZON / every):

  INPUTS (batch["inputs"], the only tensors the model reads)
    obs_t, obs_tm1  [B, 1+P, 3, H, W] normalised frames (frame t-1 of
                    an episode's frame 0 is frame 0, as in the policy);
    proprio         [B, 1+P, 4] normalised;
    actions         [B, HORIZON, 3] the EXECUTED actions of steps
                    t .. t+HORIZON-1 (`exec_actions` when the episode
                    has them, else `actions`), zero past the last valid
                    point.
  LABELS (batch["labels"], read-out loss only; never a model input)
    state, state_mask [B, 1+P, STATE_DIM] from `state_targets`: object
                    x and z of THAT frame (priv_state, label side, SPEC
                    §9) and the effector from proprioception.
    ped             [B, 1+P] the scene's pedestal x, normalised
                    (`ped_targets`; the `slots` variant's label, R9
                    amendment #28; its presence labels are the colour
                    entries of state_mask).
  valid             [B, P] float: point j = 1..P (offset every*j) is in
                    the episode AND no shake impulse step s has
                    t <= s < t + every*j (R9 amendment #5: impulses are
                    applied before the world step at s,
                    windows.shake_steps; the impulse cannot be predicted
                    from the actions), i.e. every*j <= L. Valid points
                    are a prefix; invalid points repeat the last valid
                    point and are masked out of every loss term. Since
                    L >= CHUNK, every point up to t + CHUNK is valid for
                    every anchor. Read-out labels of every frame are
                    unaffected.

priv_state is read only through `object_xz_frames` to build the labels;
nothing derived from it is placed in batch["inputs"].
"""

import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from toy_wm.data.schema import read_episode
from toy_wm.train.dataset import _schedule_of, norm_pixels, norm_proprio
from toy_wm.wm.model import ACT_DIM, HORIZON
from toy_wm.wm.state import (CHUNK, STATE_DIM, UNROLL, object_xz_frames,
                             ped_targets, state_targets)
from toy_wm.wm.windows import shake_steps
from toy_wm.world.raster import OBS_PX

FRAME_BYTES = OBS_PX * OBS_PX * 3                  # uint8 pixels per frame
# float32 per frame beside the pixels: proprio 4, action 3, state + mask,
# pedestal x
FRAME_EXTRA_BYTES = 4 * (4 + ACT_DIM + 2 * STATE_DIM + 1)
ANCHOR_BYTES = 8 * 6                               # six int64 per anchor


@dataclass
class WMDataset:
    frames: torch.Tensor         # [F, OBS_PX, OBS_PX, 3] uint8 (device)
    proprio: torch.Tensor        # [F, 4] float32 raw (input)
    actions: torch.Tensor        # [F, 3] float32 executed action of the step
    # taken FROM that frame (input); an episode's last frame row is zero
    state: torch.Tensor          # [F, STATE_DIM] LABEL (state_targets)
    state_mask: torch.Tensor     # [F, STATE_DIM] LABEL mask
    ped: torch.Tensor            # [F] LABEL pedestal x, normalised
    anchor_frame: torch.Tensor   # [A] long global frame index of t
    anchor_start: torch.Tensor   # [A] long the episode's frame-0 index
    anchor_jvalid: torch.Tensor  # [A] long J_valid in 1..UNROLL (8-step)
    anchor_free: torch.Tensor    # [A] long free steps L in CHUNK..HORIZON
    anchor_ep: torch.Tensor      # [A] long episode number (load order)
    anchor_t: torch.Tensor       # [A] long t within the episode
    n_anchors: int

    def draw(self, n: int, gen: torch.Generator) -> torch.Tensor:
        """n anchor indices uniform over all anchors (with replacement)
        from the seeded CPU generator gen, moved to the data device."""
        return torch.randint(self.n_anchors, (n,), generator=gen).to(
            self.anchor_frame.device)

    def batch(self, idx: torch.Tensor, every: int) -> dict:
        """{"inputs", "labels", "valid"} for anchors idx at supervision
        spacing `every` (a divisor of CHUNK; module doc)."""
        if every < 1 or CHUNK % every:
            raise ValueError(f"batch: every={every} must divide CHUNK "
                             f"{CHUNK}")
        npt = HORIZON // every
        dev = self.anchor_frame.device
        f0 = self.anchor_frame[idx]
        st = self.anchor_start[idx]
        jv = torch.clamp(self.anchor_free[idx] // every, max=npt)
        j = torch.arange(npt + 1, device=dev)
        f = f0[:, None] + every * torch.minimum(j[None], jv[:, None])
        fm1 = torch.maximum(f - 1, st[:, None])
        valid = (torch.arange(1, npt + 1, device=dev)[None]
                 <= jv[:, None]).to(torch.float32)
        k = torch.arange(HORIZON, device=dev)
        a_ok = k[None] < every * jv[:, None]
        a_idx = torch.where(a_ok, f0[:, None] + k[None], f0[:, None])
        actions = self.actions[a_idx] * a_ok[..., None].to(torch.float32)
        return {
            "inputs": {
                "obs_t": norm_pixels(self.frames[f]),
                "obs_tm1": norm_pixels(self.frames[fm1]),
                "proprio": norm_proprio(self.proprio[f]),
                "actions": actions,
            },
            "labels": {
                "state": self.state[f],
                "state_mask": self.state_mask[f],
                "ped": self.ped[f],
            },
            "valid": valid,
        }


def parse_corpus_spec(spec: str) -> tuple:
    """'DIR' -> (DIR, None); 'DIR@N' -> (DIR, N), N a positive integer."""
    if "@" in spec:
        d, n = spec.rsplit("@", 1)
        if not d or not n.isdigit() or int(n) < 1:
            raise ValueError(f"corpus spec {spec!r} is not DIR or DIR@N "
                             "(N a positive integer)")
        return d, int(n)
    if not spec:
        raise ValueError("empty corpus spec")
    return spec, None


def _executed_actions(arrays: dict, meta: dict, path: str) -> np.ndarray:
    """The executed actions [T, 3]: exec_actions when stored, else actions.
    A burst schedule that applied to the saved segment without stored
    exec_actions refuses. (A shake does not change the actions; its
    forecast targets are masked by segment_shake_steps.)"""
    T = arrays["actions"].shape[0]
    if "exec_actions" in arrays:
        ex = np.asarray(arrays["exec_actions"], dtype=np.float32)
        if ex.shape != (T, ACT_DIM):
            raise ValueError(f"{path}: exec_actions {ex.shape} != "
                             f"{(T, ACT_DIM)}")
        return ex
    if _schedule_of(meta, "perturb"):
        raise ValueError(f"{path}: perturbed segment without exec_actions")
    return np.asarray(arrays["actions"], dtype=np.float32)


def segment_shake_steps(meta: dict) -> list:
    """Sorted steps of the shake impulses applied INSIDE the saved segment
    (windows.shake_steps' convention: an impulse at s acts before the
    world step at s). A driver-phase schedule (takeover: the impulses
    preceded the segment) gives []."""
    if not _schedule_of(meta, "shake"):
        return []
    return shake_steps(meta)


def anchor_free_steps(T: int, shakes: list) -> np.ndarray:
    """int64 [T - CHUNK + 1]: free steps L of anchors t = 0 .. T - CHUNK:
    the largest L <= HORIZON with t + L <= T and no impulse step s with
    t <= s < t + L. A time point t + o (o >= 1) is valid iff o <= L."""
    ts = np.arange(0, T - CHUNK + 1, dtype=np.int64)
    free = np.minimum(HORIZON, T - ts)
    for s in shakes:
        hit = ts <= s
        free[hit] = np.minimum(free[hit], s - ts[hit])
    return free


def anchor_jvalid(T: int, shakes: list) -> np.ndarray:
    """int64 [T - CHUNK + 1]: J_valid of anchors t = 0 .. T - CHUNK: the
    largest j <= UNROLL with t + CHUNK*j <= T and no impulse step s with
    t <= s < t + CHUNK*j (0 = no valid later point; such anchors are
    dropped), i.e. min(UNROLL, L // CHUNK). Validity is a prefix in j by
    construction."""
    return np.minimum(UNROLL, anchor_free_steps(T, shakes) // CHUNK)


def _episode(path: str) -> dict:
    arrays, meta = read_episode(path)
    T = int(meta["T"])
    if arrays["actions"].shape != (T, ACT_DIM):
        raise ValueError(f"{path}: actions {arrays['actions'].shape} vs "
                         f"meta T {T}")
    if arrays["obs"].shape != (T + 1, OBS_PX, OBS_PX, 3):
        raise ValueError(f"{path}: obs {arrays['obs'].shape}, expected "
                         f"{(T + 1, OBS_PX, OBS_PX, 3)}")
    if arrays["proprio"].shape != (T + 1, 4):
        raise ValueError(f"{path}: proprio {arrays['proprio'].shape}")
    sc = meta["scene"]
    # LABEL SIDE: object x, z of each frame (SPEC §9); not an input.
    obj_xz = object_xz_frames(arrays, len(sc["objects"]), T + 1)
    tgt, mask = state_targets(sc, obj_xz, arrays["proprio"])
    ped = ped_targets(sc, T + 1)
    act = np.zeros((T + 1, ACT_DIM), dtype=np.float32)
    act[:T] = _executed_actions(arrays, meta, path)
    return {"T": T, "obs": arrays["obs"], "shakes": segment_shake_steps(meta),
            "proprio": np.asarray(arrays["proprio"], dtype=np.float32),
            "actions": act, "state": tgt, "state_mask": mask, "ped": ped,
            "exec": "exec_actions" in arrays, "success": bool(meta["success"])}


def load_wm_corpus(specs: list, device: str) -> tuple:
    """specs: list of 'DIR' / 'DIR@N' strings. -> (WMDataset, report)."""
    parsed = [parse_corpus_spec(s) for s in specs]
    if not parsed:
        raise ValueError("no corpora given")
    dirs = [os.path.normpath(d) for d, _ in parsed]
    if len(set(dirs)) != len(dirs):
        raise ValueError(f"a corpus is listed twice: {specs}")
    lists = {k: [] for k in ("obs", "proprio", "actions", "state",
                             "state_mask", "ped")}
    a_frame, a_start, a_jv, a_free, a_ep, a_t = [], [], [], [], [], []
    per_corpus = []
    offset, n_ep = 0, 0
    for (d, n), spec in zip(parsed, specs):
        with open(os.path.join(d, "index.json")) as f:
            rows = json.load(f)["episodes"]
        if n is not None and len(rows) < n:
            raise ValueError(f"{spec}: corpus has {len(rows)} episodes, "
                             f"fewer than {n}")
        rows = rows if n is None else rows[:n]
        c = {"spec": spec, "dir": d, "episodes": len(rows), "frames": 0,
             "anchors": 0, "with_exec_actions": 0, "unsuccessful": 0,
             "no_anchor_episodes": 0, "episodes_with_shakes": 0,
             "anchors_dropped_by_shakes": 0,
             "time_points_masked_by_shakes": 0}
        for r in rows:
            ep = _episode(os.path.join(d, f"{r['episode_id']}.npz"))
            T = ep["T"]
            for k in lists:
                lists[k].append(ep[k])
            free_all = anchor_free_steps(T, ep["shakes"])
            jv_all = anchor_jvalid(T, ep["shakes"])
            jv_free = anchor_jvalid(T, [])
            keep = jv_all >= 1
            ts = np.arange(0, T - CHUNK + 1)[keep]
            if ts.size:
                a_frame.append(offset + ts)
                a_start.append(np.full(ts.size, offset))
                a_jv.append(jv_all[keep])
                a_free.append(free_all[keep])
                a_ep.append(np.full(ts.size, n_ep))
                a_t.append(ts)
            else:
                c["no_anchor_episodes"] += 1
            c["episodes_with_shakes"] += int(bool(ep["shakes"]))
            c["anchors_dropped_by_shakes"] += int((~keep).sum())
            # later time points of KEPT anchors masked by a shake
            c["time_points_masked_by_shakes"] += int(
                (jv_free - jv_all)[keep].sum())
            c["frames"] += T + 1
            c["anchors"] += int(ts.size)
            c["with_exec_actions"] += int(ep["exec"])
            c["unsuccessful"] += int(not ep["success"])
            offset += T + 1
            n_ep += 1
        per_corpus.append(c)
    if not a_frame:
        raise ValueError(f"no anchors (every episode has T < {CHUNK} or a "
                         "shake inside every anchor's first chunk)")

    def cat(xs, dtype):
        return torch.from_numpy(np.concatenate(xs).astype(dtype)).to(device)

    jv = np.concatenate(a_jv)
    ds = WMDataset(
        frames=torch.from_numpy(np.concatenate(lists["obs"])).to(device),
        proprio=cat(lists["proprio"], np.float32),
        actions=cat(lists["actions"], np.float32),
        state=cat(lists["state"], np.float32),
        state_mask=cat(lists["state_mask"], np.float32),
        ped=cat(lists["ped"], np.float32),
        anchor_frame=cat(a_frame, np.int64),
        anchor_start=cat(a_start, np.int64),
        anchor_jvalid=torch.from_numpy(jv.astype(np.int64)).to(device),
        anchor_free=cat(a_free, np.int64),
        anchor_ep=cat(a_ep, np.int64),
        anchor_t=cat(a_t, np.int64),
        n_anchors=int(jv.size),
    )
    if ds.frames.dtype != torch.uint8:
        raise ValueError(f"frames dtype {ds.frames.dtype}, expected uint8")
    per_frame = FRAME_BYTES + FRAME_EXTRA_BYTES
    report = {
        "corpora": per_corpus,
        "episodes": n_ep,
        "frames": offset,
        "anchors": ds.n_anchors,
        "shakes": {k: sum(c[k] for c in per_corpus) for k in (
            "episodes_with_shakes", "anchors_dropped_by_shakes",
            "time_points_masked_by_shakes")},
        "j_valid_share": {str(j): float((jv == j).mean())
                          for j in range(1, UNROLL + 1)},
        "j_valid_count": {str(j): int((jv == j).sum())
                          for j in range(1, UNROLL + 1)},
        "bytes_per_frame": {"pixels_uint8": FRAME_BYTES,
                            "proprio_action_labels_f32": FRAME_EXTRA_BYTES,
                            "total": per_frame},
        "bytes_total": offset * per_frame + ds.n_anchors * ANCHOR_BYTES,
        "success_filter": "none (all episodes kept; unsuccessful counted)",
        "device": device,
    }
    return ds, report
