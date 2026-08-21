"""push2_v1 — the R2 two-stage teacher (R2 design §2).

Composes push_v1 per stage. The current stage = first UNFINISHED target
in the corpus order; "unfinished" (|x - goal| > 0.8*tol) is observable.

Order modes:
- "color": lower color index first — deterministic, observable,
  memoryless (A7-clean like R1). The PRIMARY corpus.
- "seed":  order drawn from the episode seed — a DELIBERATE, documented
  episode-level latent (the stage-multimodality probe, R2 design §2).
  Unobservable at t=0 by construction; this is the intended aliasing.

When all targets are finished the teacher retreats to a hover far from
both objects (anti-idle) while the conjunctive success-hold runs.
Returns (action, phase, stage) — stage = pursued target idx, 255 once
everything is done.
"""

import dataclasses

import numpy as np

from toy_wm.teachers.base import PHASE_RETREAT, Policy
from toy_wm.teachers.push import PushTeacher
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import rng_for
from toy_wm.world.world import ObservableState

STAGE_NONE = 255


class Push2Teacher(Policy):
    version = "push2_v1"

    def __init__(self, c: PhysicsConstants, order_mode: str, seed_path: str):
        self.c = c
        self.inner = PushTeacher(c)
        if order_mode == "color":
            self.order = (0, 1)
        elif order_mode == "seed":
            rng = rng_for("order/" + seed_path)
            self.order = (0, 1) if rng.randbelow(2) == 0 else (1, 0)
        else:
            raise ValueError(f"unknown order_mode {order_mode!r}")

    def _goal_for(self, s: ObservableState, tidx: int):
        for g in s.goals:
            if g.target_color_idx == tidx:
                return g
        raise RuntimeError(f"no goal for target {tidx}")

    def _obj_for(self, s: ObservableState, tidx: int):
        for o in s.objects:
            if o.color_idx == tidx:
                return o
        raise RuntimeError(f"no object {tidx}")

    def act(self, s: ObservableState) -> tuple:
        c = self.c
        # Hysteresis band (memoryless, state-derived): the inner teacher
        # pushes a target to <= 0.8*tol; it only reopens as "unfinished"
        # past tol itself. Parks in (0.8*tol, tol] stay finished — no
        # threshold flapping from small post-park drift.
        unfinished = []
        for tidx in self.order:
            g = self._goal_for(s, tidx)
            o = self._obj_for(s, tidx)
            v_est = 0.0
            if s.prev is not None:
                for po in s.prev.objects:
                    if po.color_idx == tidx:
                        v_est = abs(o.x - po.x)
                        break
            # settle-aware finish: a target still moving (rolling ball)
            # is NOT finished — prevents stage-flip while it coasts out
            # of tolerance behind the teacher's back
            if abs(o.x - g.goal_x) > c.tol_success or v_est > 0.3:
                unfinished.append(tidx)

        if not unfinished:
            # all done: climb first, then traverse to a far hover while the
            # conjunctive hold runs (anti-idle: keep moving; never cut
            # through a parked object — the climb guard covers the path)
            hover_z = c.ground_z + 2.0 * max(c.ball_radius, c.block_half) \
                + c.effector_radius + 3.0
            mean_x = sum(o.x for o in s.objects) / len(s.objects)
            tx = c.eff_x_hi if s.effector_x >= mean_x else c.eff_x_lo
            if s.effector_z < hover_z + 1.0 and self.inner._blocked(
                    s, s.effector_x, tx):
                a = self.inner._move(s, s.effector_x, hover_z + 4.0)
            else:
                a = self.inner._move(s, tx, hover_z + 2.0)
            return a, PHASE_RETREAT, STAGE_NONE

        stage = unfinished[0]
        sub = dataclasses.replace(s, goals=(self._goal_for(s, stage),))
        action, phase = self.inner.act(sub)
        return action, phase, stage
