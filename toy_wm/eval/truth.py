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

    def update(self, priv: np.ndarray) -> bool:
        """Feed the post-step priv state; True once hold_steps consecutive
        settled-at-goal steps have accumulated."""
        speed = float(np.hypot(priv[self.ivx], priv[self.ivz]))
        if self.dist(priv) <= self.c.tol_success and speed <= self.c.v_settle:
            self.hold += 1
        else:
            self.hold = 0
        return self.hold >= self.c.hold_steps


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
