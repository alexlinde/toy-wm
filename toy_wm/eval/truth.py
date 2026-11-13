"""The one success predicate + truth-table aggregation (design §8).

There is exactly one success implementation in the codebase: the rollout
terminator and every evaluator share SuccessTracker.
"""

import numpy as np

from toy_wm.world.constants import PhysicsConstants


def target_slice(target_idx: int) -> tuple:
    """Indices of (x, vx, vz) for the target object in priv_state layout
    [eff_x, eff_z, then per object (x, z, angle, vx, vz)]."""
    base = 2 + 5 * target_idx
    return base, base + 3, base + 4


class SuccessTracker:
    def __init__(self, c: PhysicsConstants, target_idx: int, goal_x: float):
        self.c = c
        self.goal_x = goal_x
        self.ix, self.ivx, self.ivz = target_slice(target_idx)
        self.hold = 0

    def dist(self, priv: np.ndarray) -> float:
        return abs(float(priv[self.ix]) - self.goal_x)

    def dists(self, priv: np.ndarray) -> list:
        return [self.dist(priv)]

    def update(self, priv: np.ndarray) -> bool:
        """Feed the post-step priv state; True once hold_steps consecutive
        settled-at-goal steps have accumulated."""
        speed = float(np.hypot(priv[self.ivx], priv[self.ivz]))
        if self.dist(priv) <= self.c.tol_success and speed <= self.c.v_settle:
            self.hold += 1
        else:
            self.hold = 0
        return self.hold >= self.c.hold_steps


class ConjunctiveTracker:
    """R2 push_push truth: ALL targets at their goals AND settled,
    simultaneously, for hold_steps consecutive steps. Also tracks
    per-goal first-completion times (t_stage diagnostics)."""

    def __init__(self, c: PhysicsConstants, goals: tuple):
        self.c = c
        self.goals = tuple(goals)          # ((target_idx, goal_x), ...)
        self.slices = [target_slice(t) for t, _ in self.goals]
        self.hold = 0
        self.goal_hold = [0] * len(self.goals)
        self.stage_done_t = [-1] * len(self.goals)
        self._t = 0

    def dists(self, priv: np.ndarray) -> list:
        return [abs(float(priv[ix]) - gx)
                for (ix, _, _), (_, gx) in zip(self.slices, self.goals)]

    def dist(self, priv: np.ndarray) -> float:
        return max(self.dists(priv))

    def update(self, priv: np.ndarray) -> bool:
        all_ok = True
        for k, ((ix, ivx, ivz), (_, gx)) in enumerate(
                zip(self.slices, self.goals)):
            speed = float(np.hypot(priv[ivx], priv[ivz]))
            ok = abs(float(priv[ix]) - gx) <= self.c.tol_success \
                and speed <= self.c.v_settle
            self.goal_hold[k] = self.goal_hold[k] + 1 if ok else 0
            if self.goal_hold[k] >= self.c.hold_steps \
                    and self.stage_done_t[k] < 0:
                self.stage_done_t[k] = self._t
            all_ok = all_ok and ok
        self.hold = self.hold + 1 if all_ok else 0
        self._t += 1
        return self.hold >= self.c.hold_steps


class PlaceTracker(SuccessTracker):
    """F3 pick_place: at ped_x AND elevated (resting ON the pedestal, not
    leaning against it on the ground) AND settled, hold_steps."""

    def __init__(self, c: PhysicsConstants, target_idx: int, goal_x: float,
                 min_z: float):
        SuccessTracker.__init__(self, c, target_idx, goal_x)
        self.min_z = min_z
        self.iz = self.ix + 1

    def update(self, priv: np.ndarray) -> bool:
        speed = float(np.hypot(priv[self.ivx], priv[self.ivz]))
        ok = self.dist(priv) <= self.c.tol_success \
            and speed <= self.c.v_settle \
            and float(priv[self.iz]) >= self.min_z
        self.hold = self.hold + 1 if ok else 0
        return self.hold >= self.c.hold_steps


class Commanded2Tracker(ConjunctiveTracker):
    """F4x2 truth ("put X on Y, then Z on W"): BOTH pairs' conditions hold
    simultaneously for hold_steps. A tile pair is the SuccessTracker rule
    (|x - goal_x| <= tol, speed <= v_settle); a pedestal pair is the
    PlaceTracker rule (plus z >= min_z: resting ON the pedestal). Order of
    completion is NOT enforced. dists / stage_done_t follow
    ConjunctiveTracker (stage_done_t[k]: first step pair k's own
    condition had held hold_steps, in instruction order)."""

    def __init__(self, c: PhysicsConstants, goals: tuple, min_zs: tuple):
        ConjunctiveTracker.__init__(self, c, goals)
        if len(min_zs) != len(self.goals):
            raise ValueError("Commanded2Tracker: one min_z (or None) per goal")
        self.min_zs = tuple(min_zs)       # None = ground tile pair

    def update(self, priv: np.ndarray) -> bool:
        all_ok = True
        for k, ((ix, ivx, ivz), (_, gx)) in enumerate(
                zip(self.slices, self.goals)):
            speed = float(np.hypot(priv[ivx], priv[ivz]))
            ok = abs(float(priv[ix]) - gx) <= self.c.tol_success \
                and speed <= self.c.v_settle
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


class TF1Tracker:
    """R6 TF1 "compose" truth (design §5), symmetric. Success: ONE object
    resting ON the pedestal (PlaceTracker conditions: |x-ped_x| <= tol,
    speed <= v_settle, z >= ground+ped_height+half-0.5) AND THE OTHER on
    the ground at marker_x (|x-marker_x| <= tol, speed <= v_settle,
    z <= ground+half+0.5), simultaneously for hold_steps.

    dist/dists: the better of the two assignments by max-error;
    dists = [|x_i - ped_x|, |x_j - marker_x|] for that assignment
    (ped entry first). Pure x-distance diagnostics; elevation enters only
    the success predicate."""

    def __init__(self, c: PhysicsConstants, shapes: tuple, ped_x: float,
                 marker_x: float):
        from toy_wm.world.scenes import object_half_width
        self.c = c
        self.ped_x = ped_x
        self.marker_x = marker_x
        self.slices = [target_slice(i) for i in range(2)]
        halves = [object_half_width(s, c) for s in shapes]
        self.min_z = [c.ground_z + c.ped_height + h - 0.5 for h in halves]
        self.max_z = [c.ground_z + h + 0.5 for h in halves]
        self.hold = 0

    def _speed(self, priv, i):
        _, ivx, ivz = self.slices[i]
        return float(np.hypot(priv[ivx], priv[ivz]))

    def _placed(self, priv, i) -> bool:
        ix = self.slices[i][0]
        return abs(float(priv[ix]) - self.ped_x) <= self.c.tol_success \
            and self._speed(priv, i) <= self.c.v_settle \
            and float(priv[ix + 1]) >= self.min_z[i]

    def _grounded(self, priv, i) -> bool:
        ix = self.slices[i][0]
        return abs(float(priv[ix]) - self.marker_x) <= self.c.tol_success \
            and self._speed(priv, i) <= self.c.v_settle \
            and float(priv[ix + 1]) <= self.max_z[i]

    def dists(self, priv: np.ndarray) -> list:
        best = None
        for i, j in ((0, 1), (1, 0)):
            dp = abs(float(priv[self.slices[i][0]]) - self.ped_x)
            dm = abs(float(priv[self.slices[j][0]]) - self.marker_x)
            if best is None or max(dp, dm) < max(best):
                best = [dp, dm]
        return best

    def dist(self, priv: np.ndarray) -> float:
        return max(self.dists(priv))

    def update(self, priv: np.ndarray) -> bool:
        ok = (self._placed(priv, 0) and self._grounded(priv, 1)) \
            or (self._placed(priv, 1) and self._grounded(priv, 0))
        self.hold = self.hold + 1 if ok else 0
        return self.hold >= self.c.hold_steps


class TF2Tracker:
    """R6 TF2 "stack" truth (design §5), symmetric. Success: for some
    ordering (lo, hi) of the two blocks: |x_hi - x_lo| <= 2.0,
    z_hi >= z_lo + 2*block_half - 0.5, z_lo <= ground_z+block_half+0.5
    (bottom resting on the ground), both SETTLED, held hold_steps.

    "Settled" is DISPLACEMENT-based (|dx|,|dz| of each block over the last
    control step <= v_settle*control_dt), NOT the velocity norm: in the
    frozen engine a resting block stack reports vz ~ -g*dt ~ -1.0 (the
    top block's end-of-substep gravity velocity survives the pair solve),
    so |v| <= v_settle is unsatisfiable for ANY stack (measured; see
    tests/test_scenes6.py). Positions of a resting stack are fixed to
    <1e-6 per step. The first update has no previous positions and never
    counts as settled.

    dist/dists: horizontal misalignment |x_0 - x_1| (one entry); the
    rollout's initial_dist for TF2 is the same quantity at t=0."""

    TOL_X = 2.0

    def __init__(self, c: PhysicsConstants):
        self.c = c
        self.slices = [target_slice(i) for i in range(2)]
        self.hold = 0
        self._prev = None

    def dists(self, priv: np.ndarray) -> list:
        return [abs(float(priv[self.slices[0][0]])
                    - float(priv[self.slices[1][0]]))]

    def dist(self, priv: np.ndarray) -> float:
        return self.dists(priv)[0]

    def update(self, priv: np.ndarray) -> bool:
        c = self.c
        pos = [(float(priv[ix]), float(priv[ix + 1]))
               for ix, _, _ in self.slices]
        settled = False
        if self._prev is not None:
            lim = c.v_settle * c.control_dt()
            settled = all(abs(p[0] - q[0]) <= lim and abs(p[1] - q[1]) <= lim
                          for p, q in zip(pos, self._prev))
        self._prev = pos
        ok = False
        if settled:
            for lo, hi in ((0, 1), (1, 0)):
                (xl, zl), (xh, zh) = pos[lo], pos[hi]
                if abs(xh - xl) <= self.TOL_X \
                        and zh >= zl + 2.0 * c.block_half - 0.5 \
                        and zl <= c.ground_z + c.block_half + 0.5:
                    ok = True
        self.hold = self.hold + 1 if ok else 0
        return self.hold >= c.hold_steps


def make_tracker(c: PhysicsConstants, scene):
    """The one truth factory: pedestal scenes get PlaceTracker; single-goal
    get SuccessTracker; multi-goal get ConjunctiveTracker; F4x2 two-pair
    scenes get Commanded2Tracker."""
    from toy_wm.world.scenes import object_half_width
    from toy_wm.world.scenes2 import goals_of
    # R6 teacher-free families dispatch on the explicit scene kind and
    # fail loudly on an unknown one; no other scene type has tf_kind.
    tf = getattr(scene, "tf_kind", None)
    if tf is not None:
        if tf == "tf1":
            return TF1Tracker(c, tuple(o.shape for o in scene.objects),
                              scene.ped_x, scene.marker_x)
        if tf == "tf2":
            return TF2Tracker(c)
        raise ValueError(f"unknown scene kind tf_kind={tf!r}")
    goals = goals_of(scene)
    # F4x2 (two bound instructions): per-pair rule, both simultaneously.
    if hasattr(scene, "pairs"):
        min_zs = []
        for k, (tidx, _gx) in enumerate(goals):
            if scene.pair_kind(k) == "ped":
                half = object_half_width(scene.objects[tidx].shape, c)
                min_zs.append(c.ground_z + c.ped_height + half - 0.5)
            else:
                min_zs.append(None)
        return Commanded2Tracker(c, goals, tuple(min_zs))
    # World-v3 bound instructions carry goal_kind: F4 scenes always have
    # a pedestal, so dispatch must follow the INSTRUCTION, not the scene.
    kind = getattr(scene, "goal_kind", None)
    if kind == "tile":
        if len(goals) > 1:
            return ConjunctiveTracker(c, goals)
        return SuccessTracker(c, goals[0][0], goals[0][1])
    if kind == "ped":
        tidx = goals[0][0]
        half = object_half_width(scene.objects[tidx].shape, c)
        min_z = c.ground_z + c.ped_height + half - 0.5
        return PlaceTracker(c, tidx, scene.ped_x, min_z)
    ped_x = getattr(scene, "ped_x", None)
    if ped_x is not None:
        tidx = goals[0][0]
        half = object_half_width(scene.objects[tidx].shape, c)
        min_z = c.ground_z + c.ped_height + half - 0.5
        return PlaceTracker(c, tidx, ped_x, min_z)
    if len(goals) == 1:
        return SuccessTracker(c, goals[0][0], goals[0][1])
    return ConjunctiveTracker(c, goals)


def scene_row(scene_dict: dict, scene_hash: str, result) -> dict:
    """One per-scene truth row (binary + graded, landscape-refresh §4.5-4)."""
    return {
        "scene_id": scene_dict["scene_id"],
        "scene_hash": scene_hash,
        "band": scene_dict["band"],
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
    """Per-band and overall aggregates over per-scene truth rows."""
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
        "per_band": {b: agg([r for r in rows if r["band"] == b]) for b in bands},
    }
