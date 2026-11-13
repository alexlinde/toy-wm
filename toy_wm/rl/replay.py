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
Host numpy arrays are the source of truth; training batches are gathered
from an append-only device mirror (see "device fetch" below).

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
        self._dev = None           # device mirror (built on first batch)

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
        """Rows `idx` as a training batch on `device` (device-resident
        gather; bit-identical to `batch_reference`)."""
        return fetch_batch([(self, idx)], device)

    # ------------------------------------------------------ device mirror

    def trans_dim(self) -> int:
        return TRANS_FIXED + 2 * self.n_draws * WIN * ACT_DIM

    def _trans_rows(self, a: int, b: int) -> np.ndarray:
        """Host transitions [a, b) packed as float32 rows (layout in the
        TRANS_* comment; k <= 8 and terminal in {0,1} are exact)."""
        m = b - a
        return np.concatenate([
            self.prop_t.arr[a:b], self.prop_n.arr[a:b],
            self.window.arr[a:b].reshape(m, WIN * ACT_DIM),
            self.r.arr[a:b, None], self.k.arr[a:b, None].astype(np.float32),
            self.terminal.arr[a:b, None].astype(np.float32),
            self.draws_t.arr[a:b].reshape(m, -1),
            self.draws_n.arr[a:b].reshape(m, -1)], axis=1)

    def _sync(self, device: str) -> dict:
        """Bring the device mirror up to the host arrays (append-only:
        uploads only rows added since the last call)."""
        if self._dev is None:
            self._dev = {"device": device,
                         "frames": DeviceStore(FRAME_SHAPE, torch.uint8,
                                               FRAME_CHUNK_ROWS, device),
                         "trans": DeviceStore((self.trans_dim(),),
                                              torch.float32,
                                              TRANS_CHUNK_ROWS, device)}
        elif torch.device(self._dev["device"]) != torch.device(device):
            raise ValueError(f"replay {self.name!r} mirrored on "
                             f"{self._dev['device']}, batch asked on {device}")
        fs, ts = self._dev["frames"], self._dev["trans"]
        if fs.n < self.frames.n:
            fs.extend(self.frames.arr[fs.n:self.frames.n])
        if ts.n < len(self):
            ts.extend(self._trans_rows(ts.n, len(self)))
        return self._dev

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


# ------------------------------------------------------------ device fetch
#
# The host arrays above stay the source of truth (export, composition,
# tests). Training batches are gathered from an append-only DEVICE mirror:
# frames uint8 [*, 64, 64, 3] and transitions packed as float32 rows
#   [prop_t 4 | prop_n 4 | window 24 | r | k | terminal | draws_t N*24 |
#    draws_n N*24]
# in fixed-size chunks (a new chunk never reallocates the old ones, so the
# GPU footprint is the data plus < 1 chunk per store; only a store's FIRST
# chunk grows, by doubling, up to the chunk size; later chunks are
# allocated full-size). Sampled indices come from the
# learner's CPU generator exactly as before; their rows are grouped by
# chunk ON THE HOST (no device sync), all index arrays of a batch go up in
# ONE pinned non-blocking copy, and the gathers + pixel normalization run on
# the device. Every value is a pure copy or the same elementwise op as the
# host path (`batch_reference`), so batches are bit-identical
# (tests/test_rl_sample_fetch.py).

FRAME_CHUNK_ROWS = 1 << 16        # 805 MB of frames per full chunk
TRANS_CHUNK_ROWS = 1 << 16        # 412 MB per full chunk at N = 32
TRANS_FIXED = 4 + 4 + WIN * ACT_DIM + 3


def h2d(t: torch.Tensor, device) -> torch.Tensor:
    """CPU tensor -> device. On CUDA via pinned staging + non_blocking: no
    stream sync (the caching host allocator holds the staging block until
    the copy has run). Values unchanged."""
    if torch.device(device).type == "cuda":
        return t.contiguous().pin_memory().to(device, non_blocking=True)
    return t.to(device)


PINNED_UPLOAD_MAX = 64 << 20      # bigger one-off uploads go pageable


class DeviceStore:
    """Append-only device rows of one shape/dtype in fixed-size chunks.
    Global row r lives in chunk r // chunk_rows at r % chunk_rows."""

    def __init__(self, row_shape: tuple, dtype, chunk_rows: int, device: str):
        self.row_shape = tuple(row_shape)
        self.dtype = dtype
        self.chunk_rows = chunk_rows
        self.device = device
        self.chunks = []
        self.n = 0

    def _fill(self, c: int) -> int:
        return self.n - c * self.chunk_rows

    def extend(self, rows: np.ndarray) -> None:
        src = torch.from_numpy(np.ascontiguousarray(rows))
        if tuple(src.shape[1:]) != self.row_shape:
            raise ValueError(f"row shape {tuple(src.shape[1:])} != "
                             f"{self.row_shape}")
        pos = 0
        while pos < src.shape[0]:
            if self.n == len(self.chunks) * self.chunk_rows:
                # chunk 0 grows from empty; once one chunk is full the store
                # is big, so later chunks are allocated full-size at once
                self.chunks.append(torch.empty(
                    (self.chunk_rows if self.chunks else 0,) + self.row_shape,
                    dtype=self.dtype, device=self.device))
            c = len(self.chunks) - 1
            fill = self._fill(c)
            take = min(self.chunk_rows - fill, src.shape[0] - pos)
            cap = self.chunks[c].shape[0]
            if fill + take > cap:
                new = torch.empty((min(self.chunk_rows,
                                       max(fill + take, 2 * cap)),)
                                  + self.row_shape, dtype=self.dtype,
                                  device=self.device)
                new[:fill].copy_(self.chunks[c][:fill])
                old_bytes = self.chunks[c].numel() * self.chunks[c].element_size()
                self.chunks[c] = new
                if torch.device(self.device).type == "cuda" and \
                        old_bytes >= PINNED_UPLOAD_MAX:
                    torch.cuda.empty_cache()   # hand the old block back
            piece = src[pos:pos + take]
            if piece.numel() * piece.element_size() <= PINNED_UPLOAD_MAX:
                piece = h2d(piece, self.device)
            self.chunks[c][fill:fill + take].copy_(piece)
            self.n += take
            pos += take

    def plan(self, rows: np.ndarray, pos: np.ndarray, pieces: list) -> None:
        """Append (chunk, offsets, output positions) pieces for global
        `rows` -> output `pos`, grouped by chunk (host only)."""
        if rows.shape[0] == 0:
            return
        if rows.max() >= self.n or rows.min() < 0:
            raise IndexError(f"row out of range for a {self.n}-row store")
        c = rows // self.chunk_rows
        if c.max() == c.min():
            cid = int(c[0])
            pieces.append((self.chunks[cid], rows - cid * self.chunk_rows, pos))
            return
        order = np.argsort(c, kind="stable")
        cs = c[order]
        for cid in np.unique(cs):
            sel = order[cs == cid]
            pieces.append((self.chunks[int(cid)],
                           rows[sel] - int(cid) * self.chunk_rows, pos[sel]))


def _run_gathers(specs: list, device: str) -> list:
    """specs: [(pieces, n_out, row_shape, dtype)] -> one tensor per spec,
    row p = the piece row planned for output position p. All index arrays
    go to the device in one copy."""
    host, plans = [], []
    at = 0
    for pieces, n_out, _shape, _dtype in specs:
        poss = np.concatenate([p[2] for p in pieces]) if pieces else \
            np.zeros(0, np.int64)
        if poss.shape[0] != n_out:
            raise ValueError("gather positions do not cover the output")
        spans = []
        for _chunk, off, _pos in pieces:
            spans.append((at, at + off.shape[0]))
            host.append(off)
            at += off.shape[0]
        inv = None
        if not np.array_equal(poss, np.arange(n_out)):
            inv = (at, at + n_out)
            host.append(np.argsort(poss, kind="stable"))
            at += n_out
        plans.append((spans, inv))
    idx = h2d(torch.from_numpy(np.concatenate(host).astype(np.int64)), device) \
        if host else None
    outs = []
    for (pieces, n_out, shape, dtype), (spans, inv) in zip(specs, plans):
        tmp = torch.empty((n_out,) + tuple(shape), dtype=dtype, device=device)
        for (chunk, _off, _pos), (a, b) in zip(pieces, spans):
            torch.index_select(chunk, 0, idx[a:b], out=tmp[a - spans[0][0]:
                                                           b - spans[0][0]])
        outs.append(tmp if inv is None else tmp.index_select(0, idx[inv[0]:inv[1]]))
    return outs


def fetch_batch(parts: list, device: str) -> dict:
    """parts: [(Replay, idx np.ndarray)] -> ONE batch dict whose rows are
    the parts in order; == cat_batches over batch_reference(part) (bit-
    identical)."""
    n_draws = {rep.n_draws for rep, _ in parts}
    if len(n_draws) != 1:
        raise ValueError(f"parts disagree on n_draws: {n_draws}")
    N = n_draws.pop()
    idxs = [np.asarray(idx, dtype=np.int64) for _rep, idx in parts]
    B = sum(i.shape[0] for i in idxs)
    devs = [rep._sync(device) for rep, _ in parts]
    f_pieces, t_pieces = [], []
    starts = np.cumsum([0] + [i.shape[0] for i in idxs])
    for j, name in enumerate(("f_t", "f_tm1", "f_n", "f_nm1")):
        for (rep, _), idx, d, s in zip(parts, idxs, devs, starts):
            d["frames"].plan(getattr(rep, name).view()[idx],
                             np.arange(j * B + s, j * B + s + idx.shape[0]),
                             f_pieces)
    for (rep, _), idx, d, s in zip(parts, idxs, devs, starts):
        d["trans"].plan(idx, np.arange(s, s + idx.shape[0]), t_pieces)
    D = TRANS_FIXED + 2 * N * WIN * ACT_DIM
    fr, tr = _run_gathers([(f_pieces, 4 * B, FRAME_SHAPE, torch.uint8),
                           (t_pieces, B, (D,), torch.float32)], device)
    px = norm_pixels(fr)
    o = TRANS_FIXED
    nd = N * WIN * ACT_DIM
    return {
        "obs_t": px[0:B],
        "obs_tm1": px[B:2 * B],
        "prop_t": norm_proprio(tr[:, 0:4]),
        "window": tr[:, 8:8 + WIN * ACT_DIM].reshape(B, WIN, ACT_DIM).contiguous(),
        "r": tr[:, o - 3].contiguous(),
        "k": tr[:, o - 2].contiguous(),
        "terminal": tr[:, o - 1].contiguous(),
        "obs_n": px[2 * B:3 * B],
        "obs_nm1": px[3 * B:4 * B],
        "prop_n": norm_proprio(tr[:, 4:8]),
        "draws_t": tr[:, o:o + nd].reshape(B, N, WIN, ACT_DIM).contiguous(),
        "draws_n": tr[:, o + nd:o + 2 * nd].reshape(B, N, WIN, ACT_DIM).contiguous(),
    }


def batch_reference(replay: Replay, idx: np.ndarray, device: str) -> dict:
    """The pre-2026-11-10 host-side batch (numpy gather -> per-field H2D ->
    normalize). Kept ONLY as the bit-identity reference for fetch_batch
    (tests/test_rl_sample_fetch.py, the GPU microbenchmark)."""
    fr = replay.frames.view()

    def px(fi):
        return norm_pixels(torch.from_numpy(fr[fi]).to(device))

    def t(a, dtype):
        return torch.from_numpy(np.ascontiguousarray(a)).to(
            device=device, dtype=dtype)

    return {
        "obs_t": px(replay.f_t.view()[idx]),
        "obs_tm1": px(replay.f_tm1.view()[idx]),
        "prop_t": norm_proprio(t(replay.prop_t.view()[idx], torch.float32)),
        "window": t(replay.window.view()[idx], torch.float32),
        "r": t(replay.r.view()[idx], torch.float32),
        "k": t(replay.k.view()[idx], torch.float32),
        "terminal": t(replay.terminal.view()[idx], torch.float32),
        "obs_n": px(replay.f_n.view()[idx]),
        "obs_nm1": px(replay.f_nm1.view()[idx]),
        "prop_n": norm_proprio(t(replay.prop_n.view()[idx], torch.float32)),
        "draws_t": t(replay.draws_t.view()[idx], torch.float32),
        "draws_n": t(replay.draws_n.view()[idx], torch.float32),
    }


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

def demo_windows(actions: np.ndarray, T: int, success: bool,
                 timeout_terminal: bool) -> list:
    """Window decomposition of one corpus episode (pure; tested).
    -> [(t, k, window [8,3], r, terminal, truncated)]. timeout_terminal:
    a FAILED episode's last window is terminal (r = 0) instead of
    truncated (bootstrapped)."""
    out = []
    for t in range(0, T, WIN):
        k = min(WIN, T - t)
        w = np.empty((WIN, ACT_DIM), dtype=np.float32)
        w[:k] = actions[t:t + k]
        w[k:] = actions[t + k - 1]
        last = t + k == T
        term = bool(last and success)
        trunc = bool(last and not success)
        if timeout_terminal and trunc:
            term, trunc = True, False
        out.append((t, k, w, 1.0 if (last and success) else 0.0, term,
                    trunc))
    return out


def load_prior(replay: Replay, specs: list, max_episodes: int, base,
               tag: str, timeout_terminal: bool) -> dict:
    """specs: [(family, corpus_dir)]; max_episodes: per corpus, first N in
    collection order (-1 = all). ALL episodes are kept (no success filter:
    the RL target handles failures; LEARNINGS A9 — named and counted).
    timeout_terminal: failed episodes' last window is stored terminal r=0.
    report: key `family` for the first corpus of a family, `family#n`
    (n = 2, 3, ...) for further corpora of the same family."""
    report = {}
    n_seen = {}
    for family, d in specs:
        n_seen[family] = n_seen.get(family, 0) + 1
        rkey = family if n_seen[family] == 1 else f"{family}#{n_seen[family]}"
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
            wins = demo_windows(acts, T, success, timeout_terminal)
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
                n_succ += int(r > 0.0)
            n_ep_fail += int(not success)
        report[rkey] = {"dir": d, "episodes": len(rows),
                          "failed_episodes_kept": n_ep_fail,
                          "transitions": n_tr, "success_transitions": n_succ}
    return report
