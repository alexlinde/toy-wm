"""Teacher protocol (design §4, §7).

Teachers are PURE FUNCTIONS of ObservableState -> (action, phase): no
mutable state across steps, so demonstrations are Markov in
student-observable state (the anti-aliasing guarantee, LEARNINGS A7).
They may know the world's fixed public constants (the student learns
those from data); they may never see privileged per-episode state.
"""

import numpy as np

from toy_wm.world.world import ObservableState

# Phase enum (stored per step in the episode schema; R2's implicit-HL
# supervision consumes these).
PHASE_APPROACH = 0
PHASE_DESCEND = 1
PHASE_PUSH = 2
PHASE_RETREAT = 3
PHASE_NONE = 255

PHASE_NAMES = {0: "APPROACH", 1: "DESCEND", 2: "PUSH", 3: "RETREAT",
               255: "-"}


class Policy:
    """Anything that acts in the world. Teachers must be stateless."""

    def act(self, s: ObservableState) -> tuple:
        raise NotImplementedError


class PixelPolicy(Policy):
    """Learned policies: consume (current 64px frame, proprio) — NEVER
    ObservableState. The rollout engine dispatches on this type."""

    def act_pixels(self, frame, proprio, oracle_stage) -> tuple:
        raise NotImplementedError

    def act(self, s: ObservableState) -> tuple:
        raise RuntimeError("PixelPolicy must be called via act_pixels")


class RandomPolicy(Policy):
    """random_v1 — physics-stress arm for the video protocol. Stateful rng
    is fine here; the purity rule is for teachers. Uses the in-repo PCG32
    (non-contract float helper) so the whole project has one generator."""

    def __init__(self, seed_path: str):
        from toy_wm.world.rng import rng_for
        self.rng = rng_for("policy/random_v1/" + seed_path)

    def act(self, s: ObservableState) -> tuple:
        a = np.array([
            2.0 * self.rng.uniform01() - 1.0,
            2.0 * self.rng.uniform01() - 1.0,
            1.0 if self.rng.randbelow(100) < 15 else 0.0,
        ], dtype=np.float32)
        return a, PHASE_NONE
