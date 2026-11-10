"""Chunk-transition replay, prior-data conversion, and the ACCRUE memory
(design §3 "Transitions"/"Prior data", §4 phase 2, §8.2).

One transition = one executed window:
  (frame_t, frame_{t-1}, proprio_t, window (continuous, clipped, PRE-
   binarization; 8x3), r, k, terminal, truncated, frame_{t+k},
   frame_{t+k-1}, proprio_{t+k},
   draws_t = the N base windows at s [N,8,3]   (actor training input),
   draws_n = the N base windows at s' [N,8,3]  (backup candidates),
   family, seed_path, replan index).
draws_t is STORED per transition (not an index into the previous
transition): online it is the very tensor the actor acted on at s (= the
previous transition's draws_n, or the episode's replan-0 draws); for demos
it is computed at seeding with the same pinned scheme. Storing costs
N*24 floats (3 KB at N=32) per transition and keeps transitions
self-contained (memory export, demo/online mixing). Terminal transitions
carry zero draws_n (never read).
Frames live in a deduplicated pool (s' of transition j is s of j+1).
No eviction: a 500k-step run is ~62.5k transitions (~1.5 GB of frames).

Prior data (R3 corpora): each episode is cut into windows at stride 8 from
t=0 (the online replan grid); k = min(8, T - t); the last window of a
successful episode carries r=1 and is terminal (the corpus episode ends on
the tracker's success step, exactly as online); a timed-out episode's last
window is a truncation. Short final windows are padded repeat-last (the
dataset.py rule). Draws are computed ONCE at seeding with the frozen base
under the pinned draw scheme (tag = run tag, seed path = the demo
episode's scene seed path, replan j at window boundary t = 8j; the end
state T gets replan n_windows when non-terminal).

ACCRUE memory (carry mode): the last N completed training episodes per
family, exported as FULL transitions (frames resolved) to
<ckpt>.memory.npz, re-imported as a Replay. In the carry run it feeds both
the critic (1:1 with current-stage transitions, same TD loss, its own
cached draws_n) and the actor anchor (cached targets on its draws_t).
"""

import json
import os

import numpy as np
import torch

from toy_wm.data.schema import read_episode
from toy_wm.rl.base import draw_prefix
from toy_wm.rl.nets import ACT_DIM, WIN
from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.world.families import FAMILIES

FRAME_SHAPE = (64, 64, 3)
MEMORY_KEYS = ("obs_t", "obs_tm1", "obs_n", "obs_nm1", "prop_t", "prop_n",
               "window", "r", "k", "terminal", "truncated", "draws_t",
               "draws_n", "family", "replan", "episode")


class _Grow:
    def __init__(self, shape: tuple, dtype):
        self.shape = shape
        self.dtype = dtype
        self.arr = np.zeros((16,) + shape, dtype=dtype)
        self.n = 0

    def append(self, row) -> int:
        if self.n == self.arr.shape[0]:
            new = np.zeros((2 * self.n,) + self.shape, dtype=self.dtype)
            new[: self.n] = self.arr
            self.arr = new
        self.arr[self.n] = row
        self.n += 1
        return self.n - 1

    def view(self) -> np.ndarray:
        return self.arr[: self.n]


class Replay:
    def __init__(self, n_draws: int, name: str):
        self.name = name
        self.n_draws = n_draws
        self.frames = _Grow(FRAME_SHAPE, np.uint8)
        self.f_t = _Grow((), np.int64)
        self.f_tm1 = _Grow((), np.int64)
        self.f_n = _Grow((), np.int64)
        self.f_nm1 = _Grow((), np.int64)
        self.prop_t = _Grow((4,), np.float32)
        self.prop_n = _Grow((4,), np.float32)
        self.window = _Grow((WIN, ACT_DIM), np.float32)
        self.r = _Grow((), np.float32)
        self.k = _Grow((), np.int64)
        self.terminal = _Grow((), np.bool_)
        self.truncated = _Grow((), np.bool_)
        self.draws_t = _Grow((n_draws, WIN, ACT_DIM), np.float32)
        self.draws_n = _Grow((n_draws, WIN, ACT_DIM), np.float32)
        self.family = _Grow((), np.int64)
        self.replan = _Grow((), np.int64)
        self.sp_id = _Grow((), np.int64)
        self.seed_paths = []
        self._sp_index = {}

    def __len__(self) -> int:
        return self.r.n

    def add_frame(self, frame: np.ndarray) -> int:
        return self.frames.append(frame)

    def add(self, f_t: int, f_tm1: int, prop_t, window, r: float, k: int,
            terminal: bool, truncated: bool, f_n: int, f_nm1: int, prop_n,
            draws_t, draws_n, family: str, replan: int, seed_path: str) -> int:
        if terminal and truncated:
            raise ValueError("a transition cannot be terminal AND truncated")
        if seed_path not in self._sp_index:
            self._sp_index[seed_path] = len(self.seed_paths)
            self.seed_paths.append(seed_path)
        self.f_t.append(f_t)
        self.f_tm1.append(f_tm1)
        self.f_n.append(f_n)
        self.f_nm1.append(f_nm1)
        self.prop_t.append(prop_t)
        self.prop_n.append(prop_n)
        self.window.append(window)
        self.r.append(r)
        self.k.append(k)
        self.terminal.append(terminal)
        self.truncated.append(truncated)
        self.draws_t.append(draws_t)
        self.draws_n.append(draws_n)
        self.family.append(FAMILIES.index(family))
        self.replan.append(replan)
        return self.sp_id.append(self._sp_index[seed_path])

    def sample_idx(self, n: int, gen: torch.Generator) -> np.ndarray:
        if len(self) == 0:
            raise RuntimeError(f"sampling from empty replay {self.name!r}")
        return torch.randint(len(self), (n,), generator=gen).numpy()

    def batch(self, idx: np.ndarray, device: str) -> dict:
        fr = self.frames.view()

        def px(fi):
            return norm_pixels(torch.from_numpy(fr[fi]).to(device))

        def t(a, dtype):
            return torch.from_numpy(np.ascontiguousarray(a)).to(
                device=device, dtype=dtype)

        return {
            "obs_t": px(self.f_t.view()[idx]),
            "obs_tm1": px(self.f_tm1.view()[idx]),
            "prop_t": norm_proprio(t(self.prop_t.view()[idx], torch.float32)),
            "window": t(self.window.view()[idx], torch.float32),
            "r": t(self.r.view()[idx], torch.float32),
            "k": t(self.k.view()[idx], torch.float32),
            "terminal": t(self.terminal.view()[idx], torch.float32),
            "obs_n": px(self.f_n.view()[idx]),
            "obs_nm1": px(self.f_nm1.view()[idx]),
            "prop_n": norm_proprio(t(self.prop_n.view()[idx], torch.float32)),
            "draws_t": t(self.draws_t.view()[idx], torch.float32),
            "draws_n": t(self.draws_n.view()[idx], torch.float32),
        }

    def composition(self) -> dict:
        fam = self.family.view()
        term = self.terminal.view()
        trunc = self.truncated.view()
        out = {}
        for i, f in enumerate(FAMILIES):
            m = fam == i
            if m.any():
                out[f] = {"transitions": int(m.sum()),
                          "terminal_success": int(term[m].sum()),
                          "truncated": int(trunc[m].sum())}
        return out

    # ---------------------------------------------------- memory export

    def export(self, idx: np.ndarray, episode: np.ndarray) -> dict:
        """Full transitions (frames resolved) for the ACCRUE memory."""
        fr = self.frames.view()
        return {
            "obs_t": fr[self.f_t.view()[idx]], "obs_tm1": fr[self.f_tm1.view()[idx]],
            "obs_n": fr[self.f_n.view()[idx]], "obs_nm1": fr[self.f_nm1.view()[idx]],
            "prop_t": self.prop_t.view()[idx], "prop_n": self.prop_n.view()[idx],
            "window": self.window.view()[idx], "r": self.r.view()[idx],
            "k": self.k.view()[idx], "terminal": self.terminal.view()[idx],
            "truncated": self.truncated.view()[idx],
            "draws_t": self.draws_t.view()[idx],
            "draws_n": self.draws_n.view()[idx],
            "family": self.family.view()[idx], "replan": self.replan.view()[idx],
            "episode": np.asarray(episode, dtype=np.int64),
        }

    @classmethod
    def from_arrays(cls, a: dict, name: str):
        """Rebuild a Replay from exported memory arrays (seed path = the
        memory episode id; frames not deduplicated)."""
        n_draws = int(a["draws_n"].shape[1])
        rep = cls(n_draws, name)
        for j in range(int(a["r"].shape[0])):
            ft = rep.add_frame(a["obs_t"][j])
            ftm1 = rep.add_frame(a["obs_tm1"][j])
            fn = rep.add_frame(a["obs_n"][j])
            fnm1 = rep.add_frame(a["obs_nm1"][j])
            rep.add(ft, ftm1, a["prop_t"][j], a["window"][j], float(a["r"][j]),
                    int(a["k"][j]), bool(a["terminal"][j]),
                    bool(a["truncated"][j]), fn, fnm1, a["prop_n"][j],
                    a["draws_t"][j], a["draws_n"][j],
                    FAMILIES[int(a["family"][j])], int(a["replan"][j]),
                    f"memory/{int(a['episode'][j])}")
        return rep


def cat_batches(a: dict, b: dict) -> dict:
    return {k: torch.cat([a[k], b[k]]) for k in a}


# ------------------------------------------------------------ ACCRUE memory

def memory_arrays(replay: Replay, episodes: list) -> dict:
    """episodes: dicts with 'episode' and 'transitions' (indices into
    `replay`), in completion order."""
    idx, ep = [], []
    for e in episodes:
        idx += e["transitions"]
        ep += [e["episode"]] * len(e["transitions"])
    return replay.export(np.array(idx, dtype=np.int64), np.array(ep, dtype=np.int64))


def save_memory(path: str, arrays: dict) -> None:
    np.savez_compressed(path, **arrays)


def load_memory(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in MEMORY_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path}: memory file lacks {missing} (pre-"
                             "draws_t format?)")
        return {k: z[k] for k in MEMORY_KEYS}


def memory_last_n_per_family(a: dict, n: int) -> dict:
    keep = np.zeros(a["r"].shape[0], dtype=bool)
    for f in np.unique(a["family"]):
        eps = np.unique(a["episode"][a["family"] == f])
        keep |= (a["family"] == f) & np.isin(a["episode"], eps[-n:])
    return {k: v[keep] for k, v in a.items()}


def memory_composition(a: dict) -> dict:
    out = {}
    for f in np.unique(a["family"]):
        m = a["family"] == f
        out[FAMILIES[int(f)]] = {"episodes": int(len(np.unique(a["episode"][m]))),
                                 "transitions": int(m.sum())}
    return out


# ------------------------------------------------------------ prior data

def demo_windows(actions: np.ndarray, T: int, success: bool) -> list:
    """Window decomposition of one corpus episode (pure; tested).
    -> [(t, k, window [8,3], r, terminal, truncated)]."""
    out = []
    for t in range(0, T, WIN):
        k = min(WIN, T - t)
        w = np.empty((WIN, ACT_DIM), dtype=np.float32)
        w[:k] = actions[t:t + k]
        w[k:] = actions[t + k - 1]
        last = t + k == T
        term = bool(last and success)
        trunc = bool(last and not success)
        out.append((t, k, w, 1.0 if term else 0.0, term, trunc))
    return out


def load_prior(replay: Replay, specs: list, max_episodes: int, base,
               tag: str) -> dict:
    """specs: [(family, corpus_dir)]; max_episodes: per corpus, first N in
    collection order (-1 = all). ALL episodes are kept (no success filter:
    the RL target handles failures; LEARNINGS A9 — named and counted)."""
    report = {}
    for family, d in specs:
        with open(os.path.join(d, "index.json")) as f:
            rows = json.load(f)["episodes"]
        if max_episodes >= 0:
            rows = rows[:max_episodes]
        n_tr = n_succ = n_ep_fail = 0
        for row in rows:
            arrays, meta = read_episode(os.path.join(d, f"{row['episode_id']}.npz"))
            T = int(meta["T"])
            obs, prop, acts = arrays["obs"], arrays["proprio"], arrays["actions"]
            if obs.shape[0] != T + 1 or acts.shape[0] != T:
                raise ValueError(f"{d}/{row['episode_id']}: bad array lengths")
            success = bool(meta["success"])
            sp = meta["seed_path"]
            wins = demo_windows(acts, T, success)
            # draw states: every window start (replan j = window j) + the
            # end state when the last window is not terminal (replan n)
            states = [t for t, *_ in wins]
            if not wins[-1][4]:
                states.append(T)
            d_all = base.draws(obs[states],
                               obs[[max(t - 1, 0) for t in states]],
                               prop[states],
                               [draw_prefix(tag, sp, j)
                                for j in range(len(states))]).cpu().numpy()
            fidx = {}

            def frame(ti):
                if ti not in fidx:
                    fidx[ti] = replay.add_frame(obs[ti])
                return fidx[ti]

            zeros = np.zeros((replay.n_draws, WIN, ACT_DIM), dtype=np.float32)
            for i, (t, k, w, r, term, trunc) in enumerate(wins):
                replay.add(frame(t), frame(max(t - 1, 0)), prop[t], w, r, k,
                           term, trunc, frame(t + k), frame(t + k - 1),
                           prop[t + k], d_all[i],
                           zeros if term else d_all[i + 1], family, i, sp)
                n_tr += 1
                n_succ += int(term)
            n_ep_fail += int(not success)
        report[family] = {"dir": d, "episodes": len(rows),
                          "failed_episodes_kept": n_ep_fail,
                          "transitions": n_tr, "success_transitions": n_succ}
    return report
