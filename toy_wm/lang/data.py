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

DONE SAMPLING. All eight (object, destination) candidates of every frame
are indexed once (frame, slot, destination code, distance, label =
finished, delivered); destination codes 0 / 1 = tile_a / tile_b, 2 = the
pedestal, 3 = the other object (a stack clause, amendment #44). A done
sample first draws whether it asks a stack clause (probability
done_stack_permille / 1000; no draw is spent when it is 0), then its label
(yes with probability done_pos_frac), then a candidate of that label among
the PLACE candidates (codes 0-2) or the allowed STACK candidates (code 3,
the base a block) with weight
  (done_near_weight if its distance is within done_near_band of the line:
   tol_success, the 5 u line, for a place candidate; block_half, the 4 u
   line, for a stack candidate; else 1)
  x (done_contact_weight if it is delivered but the effector is within
   CLEAR_GAP, the mid-push / not-yet-released frames, else 1).

GROUNDING. On a uniform frame (tasks.gen_grounding). With probability
grounding_stack_permille / 1000 the prompt has a stack clause
(tasks.gen_stack_grounding; of those, grounding_refusal_permille / 1000
are refused, `cannot`); else place clauses as before. Either kind has two
clauses with probability grounding_two_permille / 1000.

QUESTIONS. A type from tasks.draw_qtype (question_new_permille / 1000 of
the new types what_on / is_on); for the location types (where, what_on,
is_on), with probability question_stacked_permille / 1000 (when the corpus
has such frames) the frame is drawn among the frames where one object
rests on the other, else uniformly. With both knobs 0 the draw is the
pre-#44 one exactly.

WHAT-NOW SAMPLING (amendment #11; WhatnowSampler). With probability
stack_permille / 1000 (no draw spent when 0) a STACK draw (below); else a
place draw. Place draws: frames split into two populations: X2 = frames
of two-instruction place episodes, S1 = frames of single-instruction place
episodes (episodes whose own instructions include a stack clause are in
neither). Prompts are canonical (`<colour> on <dest>`
[`then ...`], tasks.gen_whatnow); clause status is facts.delivered. A
draw picks X2 with probability
x2_permille / 1000 when both are present (else the one present), then a
mode: X2 -> `own2` (the episode's own two instructions, in its order) with
probability x2_own_permille / 1000, else `other2` (another ordered pair of
clauses valid in the scene: distinct objects, distinct destinations);
S1 -> `mix2` (the episode's own instruction with another valid clause,
own first or second) with probability s1_two_permille / 1000, else `own1`
(the episode's own instruction alone). With probability
none_permille / 1000 one clause then names a colour absent from the frame
(frame and clauses uniform; answer `none`). Otherwise the outcome class is drawn uniformly among the
mode's classes that occur in the corpus (two clauses: clause1 / clause2 /
done; one clause: clause1 / done), then a frame uniformly among the frames
where that mode has a candidate with that outcome, then such a candidate
uniformly. Outcomes come from the per-frame done labels (the done
index), so every frame of every episode stays eligible.
STACK draws (any episode whose scene has a block): mode `stack2` (the
allowed two-clause form "A on a tile or the pedestal, then B on A", A a
block: any such cell of the scene) with probability stack_two_permille /
1000, else `stack1` (one allowed stack clause); none_permille, outcome
classes, frames and cells as above.

Every (object colour, destination) pair is asked, never-trained pairings
included (the training option that skipped those questions, variant C of
R8 #17, was not adopted and was stripped at #23).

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
                               is_stack_dest, scene_info)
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
    own: tuple             # the episode's instruction(s) as done-index
                           # candidates slot * 4 + dest code, in order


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


GOAL_CODES = {"tile_a": 0, "tile_b": 1, "ped": 2, "obj": 3}
N_DEST = 4                 # destination codes per object
N_CAND = 8                 # done candidates per frame: slot * 4 + dest code
STACK_CODE = GOAL_CODES["obj"]
# ordered two-clause PLACE cells over candidates: distinct objects and
# destinations, no stack clause
CELLS = tuple((a, b) for a in range(N_CAND) for b in range(N_CAND)
              if a % N_DEST != STACK_CODE and b % N_DEST != STACK_CODE
              and a // N_DEST != b // N_DEST and a % N_DEST != b % N_DEST)


def own_candidates(scene: dict) -> tuple:
    """The scene dict's bound instruction(s) as candidate indices, in
    order (Task4x2Spec `pairs`, or Task4Spec obj_slot / goal_slot; goal
    slot `obj` = on the other object)."""
    if "pairs" in scene:
        return tuple(int(o) * N_DEST + GOAL_CODES[g]
                     for o, g in scene["pairs"])
    return (int(scene["obj_slot"]) * N_DEST + GOAL_CODES[scene["goal_slot"]],)


def is_stack_cand(cand: int) -> bool:
    return cand % N_DEST == STACK_CODE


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
                takeover=m["takeover"], T1=len(priv),
                own=own_candidates(m["scene"])))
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
        """Eight candidates per frame: (frame, slot, dest code, distance,
        label); dest code 0 / 1 = tile_a / tile_b, 2 = pedestal, 3 = the
        other object. Also per frame: `stacked` (one object rests on the
        other) and per candidate `done_legal` (a place candidate, or a
        stack candidate whose base is a block)."""
        fr, sl, dc, di, lb, dv, lg = [], [], [], [], [], [], []
        stacked = np.zeros(self.n_frames, dtype=bool)
        for g in range(self.n_frames):
            f = self.facts(g)
            stacked[g] = any(is_stack_dest(o.resting_on) for o in f.objects)
            for slot, dest, dist, label, deliv in tasks.done_candidates(
                    self.c, f):
                code = tasks.done_dests(f, f.objects[slot]).index(dest)
                fr.append(g)
                sl.append(slot)
                dc.append(code)
                di.append(dist)
                lb.append(label)
                dv.append(deliv)
                lg.append(code != STACK_CODE
                          or f.objects[1 - slot].shape == "block")
        self.stacked = stacked
        self.stacked_frames = np.nonzero(stacked)[0]
        self.done_legal = np.array(lg, dtype=bool)
        self.done_frame = np.array(fr, dtype=np.int64)
        self.done_slot = np.array(sl, dtype=np.int8)
        self.done_dest = np.array(dc, dtype=np.int8)
        self.done_dist = np.array(di, dtype=np.float32)
        self.done_label = np.array(lb, dtype=bool)       # finished
        self.done_deliv = np.array(dv, dtype=bool)       # delivered

    def done_dest_word(self, k: int) -> str:
        e = self.episode_of(int(self.done_frame[k]))
        return self._pair(e, int(self.done_slot[k]) * N_DEST
                          + int(self.done_dest[k]))[1]

    def delivered_matrix(self) -> np.ndarray:
        """bool [n_frames, 8]: `delivered` of candidate slot * 4 + dest
        code per frame (the done index is built in exactly that order)."""
        d = self.done_deliv.reshape(self.n_frames, N_CAND)
        codes = self.done_slot.reshape(self.n_frames, N_CAND) * N_DEST \
            + self.done_dest.reshape(self.n_frames, N_CAND)
        if not (codes == np.arange(N_CAND)[None]).all():
            raise AssertionError("done index is not in candidate order")
        return d

    def cand_pair(self, g: int, cand: int) -> tuple:
        """(object colour, destination word) of candidate `cand` in frame
        g's episode."""
        return self._pair(self.episode_of(g), cand)

    @staticmethod
    def _pair(e: Episode, cand: int) -> tuple:
        slot, code = cand // N_DEST, cand % N_DEST
        if code == STACK_CODE:
            dest = e.info.colours[1 - slot]
        elif code == GOAL_CODES["ped"]:
            dest = PEDESTAL
        else:
            dest = e.info.tile_colours[code]
        return (e.info.colours[slot], dest)


class DoneSampler:
    """Label-balanced, near-line- and contact-weighted draw over a
    corpus's done candidates, place and stack candidates apart (module
    docstring)."""

    def __init__(self, corpus: Corpus, pos_frac: float, near_weight: float,
                 near_band: float, contact_weight: float,
                 stack_permille: int):
        if not 0.0 < pos_frac < 1.0 or near_weight <= 0.0 or near_band < 0.0 \
                or contact_weight <= 0.0:
            raise ValueError(f"DoneSampler: bad weights {pos_frac} "
                             f"{near_weight} {near_band} {contact_weight}")
        if isinstance(stack_permille, bool) or not isinstance(
                stack_permille, int) or not 0 <= stack_permille <= 1000:
            raise ValueError(f"DoneSampler: bad stack_permille "
                             f"{stack_permille!r}")
        self.pos_frac = pos_frac
        self.stack_permille = stack_permille
        stack = corpus.done_dest == STACK_CODE
        line = np.where(stack, corpus.c.block_half, corpus.c.tol_success)
        near = np.abs(corpus.done_dist - line) <= near_band
        contact = corpus.done_deliv & ~corpus.done_label
        self.n_total = int(len(corpus.done_label))
        w = np.where(near, near_weight, 1.0) * np.where(contact,
                                                        contact_weight, 1.0)
        self.pools = {}
        for name, mask in (("place", ~stack),
                           ("stack", stack & corpus.done_legal)):
            if name == "stack" and not stack_permille:
                continue
            classes = []
            for lab in (True, False):
                idx = np.nonzero(mask & (corpus.done_label == lab))[0]
                if len(idx) == 0:
                    raise ValueError(f"corpus has no {name} done candidates "
                                     f"with label {lab}")
                classes.append((idx, np.cumsum(w[idx])))
            self.pools[name] = classes
        self.n_pos = len(self.pools["place"][0][0])
        self.n_neg = len(self.pools["place"][1][0])
        self.n_contact = int((contact & ~stack).sum())
        self.n_stack = {k: int(v) for k, v in (
            ("candidates", (stack & corpus.done_legal).sum()),
            ("yes", (stack & corpus.done_legal & corpus.done_label).sum()),
            ("contact", (stack & corpus.done_legal & contact).sum()))}

    def composition(self) -> dict:
        return {"candidates": self.n_total,
                "candidates_yes": self.n_pos, "candidates_no": self.n_neg,
                "candidates_contact": self.n_contact,
                "stack_candidates_allowed": self.n_stack}

    def draw(self, rng) -> int:
        pool = "place"
        if self.stack_permille and \
                rng.randbelow(1000) < self.stack_permille:
            pool = "stack"
        classes = self.pools[pool]
        idx, cw = classes[0] if rng.uniform01() < self.pos_frac \
            else classes[1]
        u = rng.uniform01() * float(cw[-1])
        return int(idx[min(bisect_right(cw, u), len(idx) - 1)])


@dataclass(frozen=True)
class WhatnowCfg:
    """What-now draw proportions, per mille (module docstring)."""
    none_permille: int
    x2_permille: int
    x2_own_permille: int
    s1_two_permille: int
    stack_permille: int
    stack_two_permille: int

    def validate(self) -> None:
        for k, v in vars(self).items():
            if isinstance(v, bool) or not isinstance(v, int) \
                    or not 0 <= v <= 1000:
                raise ValueError(f"WhatnowCfg.{k} must be an int in "
                                 f"[0, 1000], got {v!r}")


@dataclass(frozen=True)
class SampleCfg:
    """Per-kind draw settings (module docstring). whatnow: a WhatnowCfg,
    required when the mixture has `whatnow` (else it may be None)."""
    done_pos_frac: float
    done_near_weight: float
    done_near_band: float
    done_contact_weight: float
    done_stack_permille: int
    grounding_two_permille: int
    grounding_stack_permille: int
    grounding_refusal_permille: int
    question_new_permille: int
    question_stacked_permille: int
    whatnow: object

    def validate(self) -> None:
        for k in ("done_stack_permille", "grounding_two_permille",
                  "grounding_stack_permille", "grounding_refusal_permille",
                  "question_new_permille", "question_stacked_permille"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) \
                    or not 0 <= v <= 1000:
                raise ValueError(f"SampleCfg.{k} must be an int in "
                                 f"[0, 1000], got {v!r}")


WHATNOW_MODES = ("own2", "other2", "own1", "mix2")
STACK_MODES = ("stack1", "stack2")


def _outcome(da: np.ndarray, db) -> np.ndarray:
    """0 clause1 / 1 clause2 / 2 done (WHATNOW_OUTCOMES order); db None =
    one clause."""
    if db is None:
        return np.where(da, 2, 0).astype(np.int8)
    return np.where(~da, 0, np.where(~db, 1, 2)).astype(np.int8)


class WhatnowSampler:
    """Stratified what-now draws over a corpus (module docstring)."""

    def __init__(self, corpus: Corpus, cfg: WhatnowCfg):
        cfg.validate()
        self.corpus = corpus
        self.cfg = cfg
        D = corpus.delivered_matrix()
        n_own = np.array([len(e.own) for e in corpus.episodes])
        if not set(np.unique(n_own)) <= {1, 2}:
            raise ValueError("episodes must carry one or two instructions")
        place_ep = np.array([not any(is_stack_cand(x) for x in e.own)
                             for e in corpus.episodes])
        has_block = np.array(["block" in e.info.shapes
                              for e in corpus.episodes])
        fr_n = n_own[corpus.frame_ep]
        fr_place = place_ep[corpus.frame_ep]
        self.pop = {"X2": np.nonzero((fr_n == 2) & fr_place)[0],
                    "S1": np.nonzero((fr_n == 1) & fr_place)[0],
                    "ST": np.nonzero(has_block[corpus.frame_ep])[0]}
        # per mode: frames [F], candidate cells [F, J, 2] (b = -1: one
        # clause; a = -1: padding), outcome [F, J] (-1 on padding)
        self.modes = {}
        for mode in WHATNOW_MODES + STACK_MODES:
            pop = ("X2" if mode in ("own2", "other2") else
                   "ST" if mode in STACK_MODES else "S1")
            g = self.pop[pop]
            if len(g) == 0:
                continue
            ep_cells = {}
            for ei, e in enumerate(corpus.episodes):
                if pop == "ST" and has_block[ei] or pop != "ST" and \
                        place_ep[ei] and len(e.own) == (2 if pop == "X2"
                                                        else 1):
                    ep_cells[ei] = self._cells(mode, e)
            J = max(len(v) for v in ep_cells.values())
            per_ep = np.full((len(corpus.episodes), J, 2), -1,
                             dtype=np.int64)
            for ei, cl in ep_cells.items():
                per_ep[ei, :len(cl)] = cl
            cells = per_ep[corpus.frame_ep[g]]
            pad = cells[:, :, 0] < 0
            da = D[g[:, None], np.maximum(cells[:, :, 0], 0)]
            one = mode in ("own1", "stack1")
            db = None if one else D[g[:, None], np.maximum(cells[:, :, 1], 0)]
            out = np.where(pad, -1, _outcome(da, db)).astype(np.int8)
            classes = (0, 2) if one else (0, 1, 2)
            by_class = {k: np.nonzero((out == k).any(1))[0]
                        for k in classes}
            self.modes[mode] = {"g": g, "cells": cells, "out": out,
                                "n_cells": (~pad).sum(1),
                                "by_class": {k: v for k, v in
                                             by_class.items() if len(v)}}

    @staticmethod
    def _cells(mode: str, e: Episode) -> np.ndarray:
        own = e.own
        if mode == "own2":
            return np.array([own], dtype=np.int64)
        if mode == "other2":
            return np.array([c for c in CELLS if c != tuple(own)],
                            dtype=np.int64)
        if mode == "own1":
            return np.array([(own[0], -1)], dtype=np.int64)
        if mode in STACK_MODES:
            # allowed stack candidates: target slot t on the other object,
            # which must be a block
            stk = [t * N_DEST + STACK_CODE for t in (0, 1)
                   if e.info.shapes[1 - t] == "block"]
            if mode == "stack1":
                return np.array([(x, -1) for x in stk], dtype=np.int64)
            # (A -> tile/pedestal, B on A): A = the base = 1 - t
            return np.array([((1 - x // N_DEST) * N_DEST + d, x)
                             for x in stk for d in range(STACK_CODE)],
                            dtype=np.int64)
        a = own[0]
        others = [b for b in range(N_CAND) if not is_stack_cand(b)
                  and b // N_DEST != a // N_DEST and b % N_DEST != a % N_DEST]
        return np.array([(a, b) for b in others] + [(b, a) for b in others],
                        dtype=np.int64)

    def composition(self) -> dict:
        names = ("clause1", "clause2", "done")
        return {"frames_X2": int(len(self.pop["X2"])),
                "frames_S1": int(len(self.pop["S1"])),
                "frames_with_a_block": int(len(self.pop["ST"])),
                "frames_by_mode_and_outcome": {
                    m: {names[k]: int(len(v))
                        for k, v in d["by_class"].items()}
                    for m, d in self.modes.items()}}

    def draw(self, rng) -> tuple:
        """(frame index, tasks.Sample) of one what-now draw."""
        cfg, c = self.cfg, self.corpus
        if cfg.stack_permille and rng.randbelow(1000) < cfg.stack_permille:
            if not len(self.pop["ST"]):
                raise ValueError("WhatnowSampler: no frames with a block "
                                 "for a stack draw")
            mode = "stack2" if rng.randbelow(1000) < \
                cfg.stack_two_permille else "stack1"
        else:
            have = [p for p in ("X2", "S1") if len(self.pop[p])]
            if not have:
                raise ValueError("WhatnowSampler: no place-episode frames")
            x2 = rng.randbelow(1000) < cfg.x2_permille
            pop = have[0] if len(have) == 1 else ("X2" if x2 else "S1")
            if pop == "X2":
                mode = "own2" if rng.randbelow(1000) < cfg.x2_own_permille \
                    else "other2"
            else:
                mode = "mix2" if rng.randbelow(1000) < cfg.s1_two_permille \
                    else "own1"
        m = self.modes[mode]
        bad = rng.randbelow(1000) < cfg.none_permille
        if bad:
            i = rng.randbelow(len(m["g"]))
            j = rng.randbelow(int(m["n_cells"][i]))
        else:
            classes = sorted(m["by_class"])
            k = classes[rng.randbelow(len(classes))]
            rows = m["by_class"][k]
            i = int(rows[rng.randbelow(len(rows))])
            js = np.nonzero(m["out"][i] == k)[0]
            j = int(js[rng.randbelow(len(js))])
        g = int(m["g"][i])
        cell = [int(x) for x in m["cells"][i, j] if x >= 0]
        targets = [c.cand_pair(g, x) for x in cell]
        bad_clause = rng.randbelow(len(cell)) if bad else -1
        s = tasks.gen_whatnow(c.c, c.facts(g), rng, targets, bad_clause)
        s.meta["mode"] = mode
        return g, s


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


def make_sample(corpus: Corpus, done_sampler, whatnow_sampler, rng,
                kind: str, split: str, cfg: SampleCfg) -> tuple:
    """(frame index, tasks.Sample) for one draw of `kind`."""
    if kind == "done":
        k = done_sampler.draw(rng)
        g = int(corpus.done_frame[k])
        s = tasks.done_sample(corpus.c, corpus.facts(g),
                              int(corpus.done_slot[k]),
                              corpus.done_dest_word(k))
        return g, s
    if kind == "whatnow":
        return whatnow_sampler.draw(rng)
    if kind == "question" and (cfg.question_new_permille
                               or cfg.question_stacked_permille):
        qtype = tasks.draw_qtype(rng, cfg.question_new_permille)
        st = corpus.stacked_frames
        if qtype in tasks.LOCATION_QTYPES and len(st) and \
                cfg.question_stacked_permille and \
                rng.randbelow(1000) < cfg.question_stacked_permille:
            g = int(st[rng.randbelow(len(st))])
        else:
            g = rng.randbelow(corpus.n_frames)
        return g, tasks.question_sample(corpus.facts(g), rng, qtype)
    g = rng.randbelow(corpus.n_frames)
    f = corpus.facts(g)
    if kind == "grounding":
        return g, tasks.gen_grounding(f, rng, split,
                                      cfg.grounding_two_permille,
                                      cfg.grounding_stack_permille,
                                      cfg.grounding_refusal_permille)
    if kind == "question":
        return g, tasks.gen_question(f, rng, 0)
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
    (corpus, mixture, stream, split, SampleCfg, i): it draws from
    rng_for(f"lang/{stream}/{i}"). The split selects grounding's
    reference combinations (what now is canonical, done and questions have
    no references)."""

    def __init__(self, corpus: Corpus, tok: Tokenizer, mixture: dict,
                 split: str, stream: str, n_samples: int, cfg: SampleCfg):
        self.corpus = corpus
        self.tok = tok
        self.kinds = [k for k in tasks.KINDS if mixture.get(k, 0.0) > 0.0]
        tot = sum(mixture[k] for k in self.kinds)
        self.cum = np.cumsum([mixture[k] / tot for k in self.kinds])
        self.split = split
        self.stream = stream
        self.n = n_samples
        self.cfg = cfg
        cfg.validate()
        self.done = (DoneSampler(corpus, cfg.done_pos_frac,
                                 cfg.done_near_weight, cfg.done_near_band,
                                 cfg.done_contact_weight,
                                 cfg.done_stack_permille)
                     if "done" in self.kinds else None)
        if "whatnow" in self.kinds and cfg.whatnow is None:
            raise ValueError("LangDataset: the mixture has whatnow but the "
                             "SampleCfg has no WhatnowCfg")
        self.whatnow = (WhatnowSampler(corpus, cfg.whatnow)
                        if "whatnow" in self.kinds else None)

    def __len__(self) -> int:
        return self.n

    def draw(self, i: int) -> tuple:
        rng = rng_for(f"lang/{self.stream}/{i}")
        u = rng.uniform01()
        kind = self.kinds[min(int(np.searchsorted(self.cum, u, side="right")),
                              len(self.kinds) - 1)]
        return make_sample(self.corpus, self.done, self.whatnow, rng, kind,
                           self.split, self.cfg)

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
