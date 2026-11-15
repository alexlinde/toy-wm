"""Episode corpora -> System 2 samples (R8 amendment #9, Data).

Every time step of every episode is eligible. A sample is
(frame uint8 [128,128,3], token ids, loss masks, aux labels, metadata),
a pure function of (corpus, task mixture, stream name, sample index):
sample i draws everything from the PCG32 stream
rng_for(f"lang/{stream}/{i}") (the trainer's stream is f"train/{seed}").

MEMORY PLAN. A frame is 49,152 bytes raw; 5,000 episodes x ~100 frames
would be ~25 GB, too much to hold. The renders are flat-colour, so each
frame is zlib-compressed on load (level FRAME_ZLIB_LEVEL) into ONE
contiguous uint8 buffer with int64 offsets: ~1.1 KB per frame measured on
teacher episodes (~44x), i.e. ~0.6 GB for 500k frames, decompressed per
sample in well under 0.1 ms (~4,700 whole samples/s in one process). State arrays (priv_state, proprio-derived grip and the
held track) stay in RAM uncompressed (~50 bytes per frame). The buffers
are numpy arrays, so forked DataLoader workers share them copy-on-write.
Loading reads each .npz once (parallel over episodes with `load_workers`).

DONE SAMPLING. All six (object, destination) candidates of every frame
are indexed once (frame, slot, destination, distance, label). A done
sample first draws its label (yes with probability done_pos_frac), then a
candidate of that label with weight done_near_weight if its distance is
within done_near_band of tol_success (the 5 u line), else 1.

Per-sample metadata: task kind, reference kinds / question type, done
distance and band, the episode's pairing label (band), never-trained
pairing flag (episode and asked pairing), the episode's success, policy
id, corpus dir, episode id and time step.
"""

import json
import os
import zlib
from bisect import bisect_right
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
import torch

from toy_wm.data.schema import read_episode
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import rng_for
from toy_wm.world.raster import OBS_PX
from toy_wm.lang import tasks
from toy_wm.lang.facts import (PEDESTAL, Facts, frame_facts, held_track,
                               scene_info)
from toy_wm.lang.vocab import Tokenizer, prepare_input_sequence

FRAME_ZLIB_LEVEL = 1
FRAME_SHAPE = (OBS_PX, OBS_PX, 3)
AUX_NAMES = tuple(f"obj_{c}" for c in tasks.OBJ_COLOURS) + tuple(
    f"tile_{c}" for c in tasks.TILE_COLOURS)


@dataclass(frozen=True)
class Episode:
    corpus: str
    episode_id: str
    info: object           # facts.SceneInfo
    band: str              # the episode's pairing label(s)
    heldout: bool          # the episode runs a never-trained pairing
    success: bool
    policy_id: str
    takeover: bool
    T1: int                # frames (T + 1)


def _load_one(args) -> tuple:
    """Worker: read one episode -> (meta subset, priv, grip, held, frame
    blobs)."""
    path, c = args
    arrays, meta = read_episode(path)
    obs = arrays["obs"]
    if obs.shape[1:] != FRAME_SHAPE or obs.dtype != np.uint8:
        raise ValueError(f"{path}: frames {obs.shape} {obs.dtype}, expected "
                         f"{FRAME_SHAPE} uint8")
    priv = arrays["priv_state"].astype(np.float32)
    prop = arrays["proprio"]
    if not len(obs) == len(priv) == len(prop):
        raise ValueError(f"{path}: obs/priv/proprio lengths differ")
    info = scene_info(meta["scene"])
    held = held_track(c, info, priv, prop)
    grip = prop[:, 2] > 0.5
    blobs = [zlib.compress(f.tobytes(), FRAME_ZLIB_LEVEL) for f in obs]
    m = {k: meta[k] for k in ("band", "heldout", "success", "policy_id")}
    m["takeover"] = "takeover_t" in meta
    m["scene"] = meta["scene"]
    return m, priv, grip, held, blobs


class Corpus:
    """Frames and state of every episode under `dirs` (each with an
    index.json listing episode ids)."""

    def __init__(self, dirs: list, c: PhysicsConstants, load_workers: int):
        if not dirs:
            raise ValueError("Corpus: no corpus directories")
        self.c = c
        jobs, owners = [], []
        for d in dirs:
            with open(os.path.join(d, "index.json")) as f:
                index = json.load(f)
            if not index["episodes"]:
                raise ValueError(f"{d}: empty corpus")
            for row in index["episodes"]:
                jobs.append((os.path.join(d, row["episode_id"] + ".npz"), c))
                owners.append((d, row["episode_id"]))
        if load_workers > 1:
            with Pool(load_workers) as pool:
                loaded = pool.map(_load_one, jobs, chunksize=4)
        else:
            loaded = [_load_one(j) for j in jobs]
        self.episodes, privs, grips, helds, sizes = [], [], [], [], []
        blobs_all = []
        for (d, eid), (m, priv, grip, held, blobs) in zip(owners, loaded):
            self.episodes.append(Episode(
                corpus=d, episode_id=eid, info=scene_info(m["scene"]),
                band=m["band"], heldout=bool(m["heldout"]),
                success=bool(m["success"]), policy_id=m["policy_id"],
                takeover=m["takeover"], T1=len(priv)))
            privs.append(priv)
            grips.append(grip)
            helds.append(held)
            blobs_all.extend(blobs)
            sizes.append(len(priv))
        self.ep_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.n_frames = int(self.ep_start[-1])
        self.frame_ep = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        self.priv = np.concatenate(privs)
        self.grip = np.concatenate(grips)
        self.held = np.concatenate(helds)
        lens = np.array([len(b) for b in blobs_all], dtype=np.int64)
        self.blob_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.blob = np.frombuffer(b"".join(blobs_all), dtype=np.uint8)
        self._build_done_index()

    # -- frames and facts -----------------------------------------------------

    def frame(self, g: int) -> np.ndarray:
        a, b = self.blob_off[g], self.blob_off[g + 1]
        raw = zlib.decompress(self.blob[a:b].tobytes())
        return np.frombuffer(raw, dtype=np.uint8).reshape(FRAME_SHAPE)

    def facts(self, g: int) -> Facts:
        e = self.episodes[self.frame_ep[g]]
        return frame_facts(self.c, e.info, self.priv[g], bool(self.grip[g]),
                           int(self.held[g]))

    def episode_of(self, g: int) -> Episode:
        return self.episodes[self.frame_ep[g]]

    def time_of(self, g: int) -> int:
        return int(g - self.ep_start[self.frame_ep[g]])

    def memory_bytes(self) -> dict:
        return {"frames_zlib": int(self.blob.nbytes + self.blob_off.nbytes),
                "frames_raw_equiv": self.n_frames * int(np.prod(FRAME_SHAPE)),
                "state": int(self.priv.nbytes + self.grip.nbytes
                             + self.held.nbytes + self.frame_ep.nbytes)}

    # -- done candidates ----------------------------------------------------------

    def _build_done_index(self) -> None:
        """Six candidates per frame: (frame, slot, dest code, distance,
        label); dest code 0 / 1 = tile_a / tile_b, 2 = pedestal."""
        fr, sl, dc, di, lb = [], [], [], [], []
        for g in range(self.n_frames):
            f = self.facts(g)
            dests = (f.tiles[0].colour, f.tiles[1].colour, PEDESTAL)
            for slot, dest, dist, label in tasks.done_candidates(self.c, f):
                fr.append(g)
                sl.append(slot)
                dc.append(dests.index(dest))
                di.append(dist)
                lb.append(label)
        self.done_frame = np.array(fr, dtype=np.int64)
        self.done_slot = np.array(sl, dtype=np.int8)
        self.done_dest = np.array(dc, dtype=np.int8)
        self.done_dist = np.array(di, dtype=np.float32)
        self.done_label = np.array(lb, dtype=bool)

    def done_dest_word(self, k: int) -> str:
        e = self.episode_of(int(self.done_frame[k]))
        code = int(self.done_dest[k])
        return PEDESTAL if code == 2 else e.info.tile_colours[code]


class DoneSampler:
    """Label-balanced, near-line-weighted draw over a corpus's done
    candidates (module docstring)."""

    def __init__(self, corpus: Corpus, pos_frac: float, near_weight: float,
                 near_band: float):
        if not 0.0 < pos_frac < 1.0 or near_weight <= 0.0 or near_band < 0.0:
            raise ValueError(f"DoneSampler: bad weights {pos_frac} "
                             f"{near_weight} {near_band}")
        self.pos_frac = pos_frac
        near = np.abs(corpus.done_dist - corpus.c.tol_success) <= near_band
        w = np.where(near, near_weight, 1.0)
        self.classes = []
        for lab in (True, False):
            idx = np.nonzero(corpus.done_label == lab)[0]
            if len(idx) == 0:
                raise ValueError(f"corpus has no done candidates with "
                                 f"label {lab}")
            self.classes.append((idx, np.cumsum(w[idx])))
        self.n_pos = len(self.classes[0][0])
        self.n_neg = len(self.classes[1][0])

    def draw(self, rng) -> int:
        idx, cw = self.classes[0] if rng.uniform01() < self.pos_frac \
            else self.classes[1]
        u = rng.uniform01() * float(cw[-1])
        return int(idx[min(bisect_right(cw, u), len(idx) - 1)])


def parse_mixture(spec: str) -> dict:
    """'grounding:0.4,done:0.3,question:0.3' -> {kind: weight}."""
    out = {}
    for part in spec.split(","):
        k, v = part.split(":")
        if k not in tasks.KINDS:
            raise ValueError(f"unknown task kind {k!r} (have {tasks.KINDS})")
        out[k] = float(v)
    if not out or any(v < 0 for v in out.values()) or sum(out.values()) <= 0:
        raise ValueError(f"bad mixture {spec!r}")
    return out


def aux_labels(f: Facts) -> np.ndarray:
    """int64 [8]: presence per object colour (4) then per tile colour (4)."""
    oc = {o.colour for o in f.objects}
    tc = {t.colour for t in f.tiles}
    return np.array([int(c in oc) for c in tasks.OBJ_COLOURS]
                    + [int(c in tc) for c in tasks.TILE_COLOURS],
                    dtype=np.int64)


def make_sample(corpus: Corpus, done_sampler, rng, kind: str,
                split: str) -> tuple:
    """(frame index, tasks.Sample) for one draw of `kind`."""
    if kind == "done":
        k = done_sampler.draw(rng)
        g = int(corpus.done_frame[k])
        s = tasks.done_sample(corpus.c, corpus.facts(g),
                              int(corpus.done_slot[k]),
                              corpus.done_dest_word(k))
        return g, s
    g = rng.randbelow(corpus.n_frames)
    f = corpus.facts(g)
    if kind == "grounding":
        return g, tasks.gen_grounding(f, rng, split)
    if kind == "question":
        return g, tasks.gen_question(f, rng)
    raise ValueError(f"unknown kind {kind!r}")


def sample_meta(corpus: Corpus, g: int, s) -> dict:
    e = corpus.episode_of(g)
    return {"kind": s.kind, **s.meta, "ep_band": e.band,
            "ep_heldout": e.heldout, "ep_success": e.success,
            "policy_id": e.policy_id, "takeover": e.takeover,
            "corpus": e.corpus, "episode_id": e.episode_id,
            "t": corpus.time_of(g)}


class LangDataset(torch.utils.data.Dataset):
    """Map-style dataset of n_samples; item i is deterministic in
    (corpus, mixture, stream, split, done weights, i): it draws from
    rng_for(f"lang/{stream}/{i}")."""

    def __init__(self, corpus: Corpus, tok: Tokenizer, mixture: dict,
                 split: str, stream: str, n_samples: int, done_pos_frac: float,
                 done_near_weight: float, done_near_band: float):
        self.corpus = corpus
        self.tok = tok
        self.kinds = [k for k in tasks.KINDS if mixture.get(k, 0.0) > 0.0]
        tot = sum(mixture[k] for k in self.kinds)
        self.cum = np.cumsum([mixture[k] / tot for k in self.kinds])
        self.split = split
        self.stream = stream
        self.n = n_samples
        self.done = (DoneSampler(corpus, done_pos_frac, done_near_weight,
                                 done_near_band)
                     if "done" in self.kinds else None)

    def __len__(self) -> int:
        return self.n

    def draw(self, i: int) -> tuple:
        rng = rng_for(f"lang/{self.stream}/{i}")
        u = rng.uniform01()
        kind = self.kinds[min(int(np.searchsorted(self.cum, u, side="right")),
                              len(self.kinds) - 1)]
        return make_sample(self.corpus, self.done, rng, kind, self.split)

    def __getitem__(self, i: int) -> dict:
        g, s = self.draw(i)
        inp, tgt, rat, ans = prepare_input_sequence(self.tok, s.prompt,
                                                    s.trace, s.answer)
        return {"frame": self.corpus.frame(g), "input_ids": inp,
                "target_ids": tgt, "rat_mask": rat, "ans_mask": ans,
                "aux": aux_labels(self.corpus.facts(g)),
                "meta": sample_meta(self.corpus, g, s),
                "prompt": s.prompt, "trace": s.trace, "answer": s.answer}


def collate(batch: list, pad_id: int) -> dict:
    """Pad to the batch's longest sequence (equivalent to toy-cot's
    MAX_SEQ_LEN padding under the causal-after-prefix mask; PAD targets
    are ignored by the loss)."""
    L = max(len(b["input_ids"]) for b in batch)

    def pad(key, val):
        return torch.tensor([b[key] + [val] * (L - len(b[key]))
                             for b in batch])
    return {
        "frames": torch.from_numpy(np.stack([b["frame"] for b in batch])),
        "input_ids": pad("input_ids", pad_id),
        "target_ids": pad("target_ids", pad_id),
        "rat_mask": torch.tensor([b["rat_mask"] + [0] * (
            L - len(b["rat_mask"])) for b in batch], dtype=torch.float32),
        "ans_mask": torch.tensor([b["ans_mask"] + [0] * (
            L - len(b["ans_mask"])) for b in batch], dtype=torch.float32),
        "aux": torch.from_numpy(np.stack([b["aux"] for b in batch])),
        "meta": [b["meta"] for b in batch],
        "prompt": [b["prompt"] for b in batch],
        "trace": [b["trace"] for b in batch],
        "answer": [b["answer"] for b in batch],
    }
