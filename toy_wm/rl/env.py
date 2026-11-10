"""Vectorized RL env (design §2.3, §8.1 placement). Torch-free so worker
processes stay light.

One env = World + make_tracker (THE success predicate) over a scene from
the family registry. The unit of interaction is one executed WINDOW of up
to 8 control steps:
  - reward r = 1 on the step the tracker fires, and the episode is TERMINAL
    there (the window ends early; k = steps actually taken);
  - the family's t_max is TRUNCATION (bootstrapped), never terminal;
  - otherwise r = 0.
Returned observations are frames + proprio ONLY. priv_state is read solely
to feed tracker.update (lint: tests/test_rl_core.py).

Rendering is lazy (the 64 px raster is ~200x the physics): only the frames
the learner reads are rendered — frame_{t+k} always, frame_{t+k-1} whenever
the window can end non-terminally after it (nominal k=8 end, or t_max). On
a mid-window SUCCESS whose step t+k-1 was not rendered, frame_{t+k-1} is
returned as a copy of frame_{t+k}: a terminal s' is never read (no
bootstrap), and this is the only case it happens.
"""

import multiprocessing as mp

import numpy as np

from toy_wm.eval.truth import make_tracker
from toy_wm.world import families
from toy_wm.world.world import World


class EnvSlot:
    """One env's mutable episode state."""

    def __init__(self):
        self.world = None
        self.tracker = None
        self.t = 0
        self.t_max = 0
        self.frame = None

    def reset(self, family: str, scene, c) -> dict:
        self.world = World(scene, c)
        self.tracker = make_tracker(c, scene)
        self.t = 0
        self.t_max = families.t_max(family, c)
        self.frame = self.world.render_obs()
        return {"frame": self.frame, "proprio": self.world.proprio()}

    def step_window(self, window_exec: np.ndarray) -> dict:
        """window_exec: [8,3] float32 already in executed form (dx,dz in
        [-1,1], grip in {0,1})."""
        if self.world is None or self.t >= self.t_max:
            raise RuntimeError("step_window on an env that is not running")
        rendered_prev = self.frame
        rendered_at = self.t
        acts = []
        success = truncated = False
        n = window_exec.shape[0]
        for j in range(n):
            a = np.asarray(window_exec[j], dtype=np.float32)
            self.world.step(a)
            acts.append(a.copy())
            self.t += 1
            success = bool(self.tracker.update(self.world.priv_state()))
            truncated = (not success) and self.t >= self.t_max
            if success or truncated or j == n - 1:
                break
            if j == n - 2 or self.t == self.t_max - 1:
                rendered_prev = self.world.render_obs()
                rendered_at = self.t
        frame_n = self.world.render_obs()
        if rendered_at == self.t - 1:
            frame_nm1 = rendered_prev
        else:
            if not success:
                raise RuntimeError("non-terminal window end without its "
                                   "previous frame rendered")
            frame_nm1 = frame_n.copy()
        self.frame = frame_n
        return {"frame": frame_n, "frame_prev": frame_nm1,
                "proprio": self.world.proprio(), "k": len(acts),
                "success": success, "truncated": truncated,
                "actions": np.stack(acts).astype(np.float32), "t": self.t}


def _worker(conn, c) -> None:
    slots = {}
    while True:
        msg = conn.recv()
        if msg is None:
            conn.close()
            return
        cmd, items = msg
        out = []
        try:
            for item in items:
                if cmd == "reset":
                    idx, family, scene = item
                    slots.setdefault(idx, EnvSlot())
                    out.append(slots[idx].reset(family, scene, c))
                else:
                    idx, window = item
                    out.append(slots[idx].step_window(window))
            conn.send(("ok", out))
        except Exception as e:   # surface worker failures in the parent
            conn.send(("err", f"{type(e).__name__}: {e}"))


class VecEnv:
    """n_envs envs stepped in lockstep. n_workers == 0 -> in-process
    (tests); else env i lives in worker i % n_workers (spawn context)."""

    def __init__(self, n_envs: int, n_workers: int, c):
        self.n_envs = n_envs
        self.n_workers = n_workers
        self.c = c
        if n_workers == 0:
            self.slots = [EnvSlot() for _ in range(n_envs)]
            self.conns = []
            self.procs = []
        else:
            ctx = mp.get_context("spawn")
            self.slots = None
            self.conns, self.procs = [], []
            for _ in range(n_workers):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, c), daemon=True)
                p.start()
                self.conns.append(a)
                self.procs.append(p)

    def _run(self, cmd: str, items: list) -> list:
        """items: list of tuples whose first element is the env index;
        results returned in the SAME order as items."""
        if self.n_workers == 0:
            res = []
            for item in items:
                if cmd == "reset":
                    idx, family, scene = item
                    res.append(self.slots[idx].reset(family, scene, self.c))
                else:
                    idx, window = item
                    res.append(self.slots[idx].step_window(window))
            return res
        per = [[] for _ in range(self.n_workers)]
        where = []
        for item in items:
            w = item[0] % self.n_workers
            where.append((w, len(per[w])))
            per[w].append(item)
        for w in range(self.n_workers):
            if per[w]:
                self.conns[w].send((cmd, per[w]))
        got = {}
        for w in range(self.n_workers):
            if per[w]:
                status, payload = self.conns[w].recv()
                if status != "ok":
                    raise RuntimeError(f"env worker {w}: {payload}")
                got[w] = payload
        return [got[w][j] for w, j in where]

    def reset(self, items: list) -> list:
        """items: [(env_idx, family, scene)]."""
        return self._run("reset", items)

    def step(self, items: list) -> list:
        """items: [(env_idx, window_exec [8,3] float32)]."""
        return self._run("step", items)

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.conns, self.procs = [], []
