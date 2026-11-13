"""tile_v1 — the R4.5 composite teacher (design §2, §2b).

Per-STEP dispatch between the push servo and the top-latch pick logic,
derived memorylessly from observables:

  latched                      -> pick logic (deliver/carry in flight)
  target WALL-PINNED           -> pick logic (grab at the edge and move
                                  it — pushing out is geometrically
                                  impossible: effector cannot fit in
                                  the gap; recovery (a))
  push corridor BLOCKED        -> pick logic (carry over the obstacle,
                                  the auto4 rule made per-step)
  else                         -> push logic (incl. the re-engage
                                  behavior: recovery (b) lives in the
                                  push teacher's narrowed retreat)

Multi-goal scenes (T2 conjunctive): the sub-target is the FIRST goal
(color order = scene goals order) whose object is outside tolerance —
settle-aware by construction (a drifted-out object re-opens its goal).
Both branch teachers see a single-goal view of the state.
"""

import dataclasses

import numpy as np

from toy_wm.teachers.base import PHASE_RETREAT, Policy
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import STOP_FRAC_V1, PushTeacher
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.world import ObservableState

PIN_MARGIN = 0.75      # u beyond rest-against-wall that counts as pinned
CORR_CLEAR = 2.0       # u corridor margin for the blocked check


class TileTeacher(Policy):
    version = "tile_v1"

    def __init__(self, c: PhysicsConstants):
        self.c = c
        self.push = PushTeacher(c, STOP_FRAC_V1)
        self.pick = PickPlaceTeacher(c, c.ground_z)

    def _sub_state(self, s: ObservableState, gi: int) -> ObservableState:
        return dataclasses.replace(s, goals=(s.goals[gi],))

    def act(self, s: ObservableState) -> tuple:
        c = self.c
        objs = {o.color_idx: o for o in s.objects}

        if s.latched > 0.5:
            # A carry in flight ALWAYS finishes through the pick logic —
            # the carried object is the one at the effector. (Counting a
            # carried object "done" on x alone dropped it from altitude:
            # a measured carry-drop-regrab cycle.)
            carried = min(s.objects,
                          key=lambda o: abs(o.x - s.effector_x)
                          + abs(o.z - s.effector_z))
            for i, g in enumerate(s.goals):
                if g.target_color_idx == carried.color_idx:
                    out = self.pick.act(self._sub_state(s, i))
                    return out[0], out[1]

        def done(g):
            t = objs[g.target_color_idx]
            return abs(t.x - g.goal_x) <= c.tol_success \
                and t.z <= t.size + c.ground_z + 0.75
        gi = None
        for i, g in enumerate(s.goals):
            if not done(g):
                gi = i
                break
        if gi is None:
            # ALL goals done: retreat by a provably-clear path — rise
            # STRAIGHT UP to carry height (no lateral contact possible),
            # then drift toward the nearest wall well above every body.
            # (Retreating via the push logic grazed the just-placed
            # object and kicked it out of tolerance — a measured limit
            # cycle.)
            carry_z = c.ground_z + c.ped_height \
                + 2.0 * max(c.ball_radius, c.block_half) \
                + c.effector_radius + 6.0
            if s.effector_z < carry_z - 1.0:
                a = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                return a, PHASE_RETREAT
            away = c.eff_x_hi if s.effector_x >= 32.0 else c.eff_x_lo
            dx = float(np.clip(away - s.effector_x, -c.max_step,
                               c.max_step)) / c.max_step
            a = np.array([dx, 0.2, 0.0], dtype=np.float32)
            return a, PHASE_RETREAT
        sub = self._sub_state(s, gi)
        goal = sub.goals[0]
        target = objs[goal.target_color_idx]

        pinned_lo = target.x <= c.wall_x_lo + target.size + PIN_MARGIN \
            and goal.goal_x > target.x
        pinned_hi = target.x >= c.wall_x_hi - target.size - PIN_MARGIN \
            and goal.goal_x < target.x
        lo = min(target.x, goal.goal_x) - CORR_CLEAR
        hi = max(target.x, goal.goal_x) + CORR_CLEAR
        blocked = any(lo - o.size <= o.x <= hi + o.size
                      for o in s.objects
                      if o.color_idx != target.color_idx)
        # Descend-point clearance (T2 transit fix): the push approach
        # descends at x_a beside the target — if a PARKED object (or the
        # pedestal) fouls that column, descending wedge-launches it (a
        # measured limit cycle: finish goal 0, wedge object 0 back out
        # while approaching goal 1, repeat). Carry instead.
        sgn = 1.0 if goal.goal_x > target.x else -1.0
        x_a = target.x - sgn * (target.size + c.effector_radius + 1.0)
        x_a = min(max(x_a, c.eff_x_lo), c.eff_x_hi)
        descend_foul = any(
            abs(x_a - o.x) < o.size + c.effector_radius + 0.75
            for o in s.objects if o.color_idx != target.color_idx)
        if s.ped_x is not None and \
                abs(x_a - s.ped_x) < c.ped_half_w + c.effector_radius + 0.5:
            descend_foul = True
        if pinned_lo or pinned_hi or blocked or descend_foul:
            out = self.pick.act(sub)
            return out[0], out[1]
        return self.push.act(sub)
