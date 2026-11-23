"""The success predicates + truth-table aggregation (design §8).

There is exactly one implementation of each predicate in the codebase: the
rollout terminator and every evaluator share these trackers.
"""

import numpy as np

from toy_wm.world.constants import PhysicsConstants


def target_slice(target_idx: int) -> tuple:
    """Indices of (x, vx, vz) for the target object in priv_state layout
    [eff_x, eff_z, then per object (x, z, angle, vx, vz)]."""
    base = 2 + 5 * target_idx
    return base, base + 3, base + 4


def rests_on(c: PhysicsConstants, priv: np.ndarray, top_idx: int,
             base_idx: int, half_top: float, half_base: float) -> bool:
    """THE resting geometry (R9 design #44/#45), one step: the top body's
    centre over the base (|x_top - x_base| <= block_half) at the height
    of resting on it (|z_top - (z_base + half_base + half_top)| <= 0.5,
    make_tracker's slack)."""
    it, ib = 2 + 5 * top_idx, 2 + 5 * base_idx
    return abs(float(priv[it]) - float(priv[ib])) <= c.block_half \
        and abs(float(priv[it + 1]) - (float(priv[ib + 1]) + half_base
                                       + half_top)) <= 0.5


def settled(c: PhysicsConstants, priv: np.ndarray, target_idx: int,
            load) -> bool:
    """The settle test of a tile / pedestal target (R9 design #45). load:
    None, or (other_idx, half_target, half_other) when the target is a
    BLOCK. If the other object rests_on the target this step, |vx| <=
    v_settle (a loaded body reads |vz| 0.7-1.0 u/s at the instant the
    state is read); otherwise hypot(vx, vz) <= v_settle, as always."""
    _ix, ivx, ivz = target_slice(target_idx)
    if load is not None and rests_on(c, priv, load[0], target_idx,
                                     load[2], load[1]):
        return abs(float(priv[ivx])) <= c.v_settle
    return float(np.hypot(priv[ivx], priv[ivz])) <= c.v_settle


class SuccessTracker:
    """Tile goal: |x - goal_x| <= tol AND settled (see `settled`; load =
    None for a ball target), hold_steps."""

    def __init__(self, c: PhysicsConstants, target_idx: int, goal_x: float,
                 load):
        self.c = c
        self.goal_x = goal_x
        self.target_idx = target_idx
        self.load = load
        self.ix, self.ivx, self.ivz = target_slice(target_idx)
        self.hold = 0

    def dist(self, priv: np.ndarray) -> float:
        return abs(float(priv[self.ix]) - self.goal_x)

    def dists(self, priv: np.ndarray) -> list:
        return [self.dist(priv)]

    def update(self, priv: np.ndarray) -> bool:
        """Feed the post-step priv state; True once hold_steps consecutive
        settled-at-goal steps have accumulated."""
        if self.dist(priv) <= self.c.tol_success \
                and settled(self.c, priv, self.target_idx, self.load):
            self.hold += 1
        else:
            self.hold = 0
        return self.hold >= self.c.hold_steps


class PlaceTracker(SuccessTracker):
    """Pedestal goal: at ped_x AND elevated (resting ON the pedestal, not
    leaning against it on the ground) AND settled, hold_steps."""

    def __init__(self, c: PhysicsConstants, target_idx: int, goal_x: float,
                 min_z: float, load):
        SuccessTracker.__init__(self, c, target_idx, goal_x, load)
        self.min_z = min_z
        self.iz = self.ix + 1

    def update(self, priv: np.ndarray) -> bool:
        ok = self.dist(priv) <= self.c.tol_success \
            and settled(self.c, priv, self.target_idx, self.load) \
            and float(priv[self.iz]) >= self.min_z
        self.hold = self.hold + 1 if ok else 0
        return self.hold >= self.c.hold_steps


def stack_ok(c: PhysicsConstants, priv: np.ndarray, target_idx: int,
             base_idx: int, half_target: float, half_base: float) -> bool:
    """THE stack predicate (R9 design #44), one step: the target
    rests_on the base and both bodies are horizontally settled (|vx| <=
    v_settle). Vertical speed is NOT used: a body resting on another
    reads 0.7-1.0 u/s at the instant the state is read (one substep of
    gravity)."""
    it, ib = 2 + 5 * target_idx, 2 + 5 * base_idx
    return rests_on(c, priv, target_idx, base_idx, half_target, half_base) \
        and abs(float(priv[it + 3])) <= c.v_settle \
        and abs(float(priv[ib + 3])) <= c.v_settle


def stack_dist(priv: np.ndarray, target_idx: int, base_idx: int) -> float:
    """A stack's distance: |x_target - x_base| (current positions)."""
    return abs(float(priv[2 + 5 * target_idx])
               - float(priv[2 + 5 * base_idx]))


class StackTracker:
    """Stack goal ("on the other object"): stack_ok for hold_steps
    consecutive steps. Like the pedestal rule it does not ask that the
    gripper has let go."""

    def __init__(self, c: PhysicsConstants, target_idx: int, base_idx: int,
                 half_target: float, half_base: float):
        if target_idx == base_idx:
            raise ValueError("StackTracker: target and base must differ")
        self.c = c
        self.target_idx = target_idx
        self.base_idx = base_idx
        self.half_target = half_target
        self.half_base = half_base
        self.hold = 0

    def dist(self, priv: np.ndarray) -> float:
        return stack_dist(priv, self.target_idx, self.base_idx)

    def dists(self, priv: np.ndarray) -> list:
        return [self.dist(priv)]

    def update(self, priv: np.ndarray) -> bool:
        ok = stack_ok(self.c, priv, self.target_idx, self.base_idx,
                      self.half_target, self.half_base)
        self.hold = self.hold + 1 if ok else 0
        return self.hold >= self.c.hold_steps


class Commanded2Tracker:
    """F4x2 truth ("put X on Y, then Z on W"): BOTH pairs' conditions hold
    simultaneously for hold_steps. A tile pair is the SuccessTracker rule
    (|x - goal_x| <= tol, speed <= v_settle); a pedestal pair is the
    PlaceTracker rule (plus z >= min_z: resting ON the pedestal); a stack
    pair (stacks[k] = (base_idx, half_target, half_base)) is stack_ok on
    the CURRENT base and its distance |x_t - x_base|. A tile / pedestal
    pair settles by `settled` with loads[k] (None for a ball target).
    Order of
    completion is NOT enforced. stage_done_t[k]: first step pair k's own
    condition had held hold_steps, in instruction order. dist is the worst
    pair's x-distance."""

    def __init__(self, c: PhysicsConstants, goals: tuple, min_zs: tuple,
                 stacks: tuple, loads: tuple):
        self.c = c
        self.goals = tuple(goals)          # ((target_idx, goal_x), ...)
        if len(min_zs) != len(self.goals) or len(stacks) != len(self.goals) \
                or len(loads) != len(self.goals):
            raise ValueError("Commanded2Tracker: one min_z, one stack and "
                             "one load (each or None) per goal")
        self.loads = tuple(loads)         # None = ball target (or n/a)
        self.min_zs = tuple(min_zs)       # None = ground tile pair
        self.stacks = tuple(stacks)       # None = not a stack pair
        for mz, st in zip(self.min_zs, self.stacks):
            if mz is not None and st is not None:
                raise ValueError("Commanded2Tracker: a pair is a pedestal "
                                 "pair or a stack pair, not both")
        self.slices = [target_slice(t) for t, _ in self.goals]
        self.hold = 0
        self.goal_hold = [0] * len(self.goals)
        self.stage_done_t = [-1] * len(self.goals)
        self._t = 0

    def dists(self, priv: np.ndarray) -> list:
        out = []
        for (ix, _, _), (t, gx), st in zip(self.slices, self.goals,
                                          self.stacks):
            if st is not None:
                out.append(stack_dist(priv, t, st[0]))
            else:
                out.append(abs(float(priv[ix]) - gx))
        return out

    def dist(self, priv: np.ndarray) -> float:
        return max(self.dists(priv))

    def update(self, priv: np.ndarray) -> bool:
        all_ok = True
        for k, ((ix, ivx, ivz), (t, gx)) in enumerate(
                zip(self.slices, self.goals)):
            st = self.stacks[k]
            if st is not None:
                ok = stack_ok(self.c, priv, t, st[0], st[1], st[2])
            else:
                ok = abs(float(priv[ix]) - gx) <= self.c.tol_success \
                    and settled(self.c, priv, t, self.loads[k])
            if self.min_zs[k] is not None:
                ok = ok and float(priv[ix + 1]) >= self.min_zs[k]
            self.goal_hold[k] = self.goal_hold[k] + 1 if ok else 0
            if self.goal_hold[k] >= self.c.hold_steps \
                    and self.stage_done_t[k] < 0:
                self.stage_done_t[k] = self._t
            all_ok = all_ok and ok
        self.hold = self.hold + 1 if all_ok else 0
        self._t += 1
        return self.hold >= self.c.hold_steps


def make_tracker(c: PhysicsConstants, scene):
    """The one truth factory for bound instructions: a tile goal gets
    SuccessTracker, a pedestal goal PlaceTracker, a stack goal ("obj")
    StackTracker, and an F4x2 two-pair scene Commanded2Tracker (a stack
    clause's base is the other clause's object). Anything else is
    refused."""
    from toy_wm.world.scenes import object_half_width

    def load_of(tidx):
        # R9 design #45: a block target may carry the other object
        if scene.objects[tidx].shape != "block":
            return None
        oidx = 1 - tidx
        return (oidx, object_half_width(scene.objects[tidx].shape, c),
                object_half_width(scene.objects[oidx].shape, c))
    # F4x2 (two bound instructions): per-pair rule, both simultaneously.
    if hasattr(scene, "pairs"):
        min_zs = []
        stacks = []
        loads = []
        for k, (tidx, _gx) in enumerate(scene.goals):
            half = object_half_width(scene.objects[tidx].shape, c)
            kind = scene.pair_kind(k)
            if kind == "ped":
                min_zs.append(c.ground_z + c.ped_height + half - 0.5)
            else:
                min_zs.append(None)
            if kind == "obj":
                bidx = 1 - tidx
                stacks.append((bidx, half, object_half_width(
                    scene.objects[bidx].shape, c)))
                loads.append(None)
            else:
                stacks.append(None)
                loads.append(load_of(tidx))
        return Commanded2Tracker(c, scene.goals, tuple(min_zs),
                                 tuple(stacks), tuple(loads))
    # F4 scenes always have a pedestal, so dispatch follows the
    # INSTRUCTION's goal kind, not the scene.
    kind = getattr(scene, "goal_kind", None)
    if kind == "tile":
        return SuccessTracker(c, scene.target_idx, scene.goal_x,
                              load_of(scene.target_idx))
    if kind == "ped":
        half = object_half_width(scene.objects[scene.target_idx].shape, c)
        min_z = c.ground_z + c.ped_height + half - 0.5
        return PlaceTracker(c, scene.target_idx, scene.ped_x, min_z,
                            load_of(scene.target_idx))
    if kind == "obj":
        ti, bi = scene.target_idx, scene.base_idx
        return StackTracker(c, ti, bi,
                            object_half_width(scene.objects[ti].shape, c),
                            object_half_width(scene.objects[bi].shape, c))
    raise ValueError(f"make_tracker: {type(scene).__name__} has no bound "
                     "instruction")


def scene_row(scene_dict: dict, scene_hash: str, result) -> dict:
    """One per-scene truth row (binary + graded, landscape-refresh §4.5-4)."""
    return {
        "scene_id": scene_dict["scene_id"],
        "scene_hash": scene_hash,
        "band": scene_dict["band"],
        "heldout": scene_dict["heldout"],
        "success": bool(result.success),
        "termination": result.termination,
        "t_success": result.t_success,
        "T": result.T,
        "initial_dist": round(result.initial_dist, 4),
        "final_dist": round(result.final_dist, 4),
        "progress": round(result.progress, 4),
        "margin": round(result.margin, 4),
        "t_stage1": result.t_stage1,
    }


def aggregate(rows: list) -> dict:
    """Per-band, trained / never-trained and overall aggregates over
    per-scene truth rows."""
    def agg(sub):
        n = len(sub)
        s = sum(1 for r in sub if r["success"])
        return {
            "n": n,
            "successes": s,
            "rate": round(s / n, 4) if n else None,
            "mean_progress": round(float(np.mean([r["progress"] for r in sub])), 4)
            if n else None,
        }

    bands = sorted({r["band"] for r in rows})
    return {
        "overall": agg(rows),
        "trained": agg([r for r in rows if not r["heldout"]]),
        "heldout": agg([r for r in rows if r["heldout"]]),
        "per_band": {b: agg([r for r in rows if r["band"] == b]) for b in bands},
    }
