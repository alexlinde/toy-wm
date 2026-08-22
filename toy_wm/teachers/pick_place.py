"""pick_place_v2 — the F3/F4 grip teacher (R3 design §2-§3; R4 build:
TOP-LATCH rework).

v1 side-latched (approach beside, advance into contact): the carried
object hung at effector height and plowed through anything parked en
route, and ground-level placements released off-center (the R3 F3
endgame class). v2 is crane-style: hover ABOVE the target, decelerating
vertical descent onto its top, grip — the object under-hangs by
(w + effector_radius), so a fixed high carry clears every static and
parked object, and PLACE descends the object straight onto the goal
surface. Memoryless stage derivation from observables as before.

goal_top: surface the object lands on — c.ground_z + c.ped_height for
pedestal goals (F3/F4 ped), c.ground_z for carry-to-tile (F4 blocked
corridors).

Stage labels (uint8): REACH=0 LIFT=1 CARRY=2 PLACE=3 RETREAT=4.
"""

import numpy as np

from toy_wm.teachers.base import (PHASE_APPROACH, PHASE_DESCEND, PHASE_PUSH,
                                  PHASE_RETREAT, Policy)
from toy_wm.teachers.push import DESCEND_SLOW, MIN_CMD
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.world import ObservableState

ST_REACH, ST_LIFT, ST_CARRY, ST_PLACE, ST_RETREAT = 0, 1, 2, 3, 4


class PickPlaceTeacher(Policy):
    version = "pick_place_v2"

    def __init__(self, c: PhysicsConstants, goal_top: float):
        self.c = c
        self.goal_top = goal_top

    def _emit(self, dx_u: float, dz_u: float, grip: float) -> np.ndarray:
        c = self.c
        a = np.array([dx_u / c.max_step, dz_u / c.max_step, grip],
                     dtype=np.float32)
        a[0] = float(np.clip(a[0], -1.0, 1.0))
        a[1] = float(np.clip(a[1], -1.0, 1.0))
        n = float(np.hypot(a[0], a[1]))
        if 0.0 < n < MIN_CMD:
            a[0] *= MIN_CMD / n
            a[1] *= MIN_CMD / n
        return a

    def _decel(self, gap: float, full: float) -> float:
        agap = gap if gap > 0.0 else -gap
        if agap > DESCEND_SLOW:
            return full if gap > 0 else -full
        cap = max(0.3, 0.2 * agap)
        return float(np.clip(gap, -cap, cap))

    def act(self, s: ObservableState) -> tuple:
        c = self.c
        goal = s.goals[0]
        goal_x = goal.goal_x
        target = None
        for o in s.objects:
            if o.color_idx == goal.target_color_idx:
                target = o
                break
        if target is None:
            raise RuntimeError("target not observed")
        w = target.size
        # Fixed high carry: clears the pedestal, any parked object, and
        # the under-hung cargo (w + effector_radius below the effector).
        carry_z = c.ground_z + c.ped_height + 2.0 * w \
            + c.effector_radius + 6.0
        x_e, z_e = s.effector_x, s.effector_z
        on_goal = abs(target.x - goal_x) <= c.tol_success \
            and target.z > self.goal_top + w - 0.5

        if s.latched < 0.5 and on_goal:
            # placed: rise and move away; keep moving during hold
            away = c.eff_x_hi if x_e >= goal_x else c.eff_x_lo
            if z_e < carry_z - 1.0:
                return self._emit(0.0, c.max_step, 0.0), PHASE_RETREAT, \
                    ST_RETREAT
            return self._emit(np.clip(away - x_e, -c.max_step, c.max_step),
                              0.5, 0.0), PHASE_RETREAT, ST_RETREAT

        if s.latched < 0.5:
            # REACH v2: get above the target's column, then decelerating
            # vertical descent onto its top; grip closes in the last 2 u
            # so the latch (gap 0.5) fires at first touch.
            z_grab = target.z + w + c.effector_radius - 0.2
            if abs(x_e - target.x) > 0.75:
                # traverse at a height that clears every parked object
                hover = c.ground_z + 2.0 * max(c.ball_radius, c.block_half) \
                    + c.effector_radius + 3.0
                blocked = any(min(x_e, target.x) - 1.0 - o.size <= o.x
                              <= max(x_e, target.x) + 1.0 + o.size
                              for o in s.objects if o.index != target.index)
                if s.ped_x is not None and \
                        min(x_e, target.x) - c.ped_half_w <= s.ped_x \
                        <= max(x_e, target.x) + c.ped_half_w:
                    blocked = True
                if z_e < hover - 1.0 and blocked:
                    return self._emit(0.0, c.max_step, 0.0), \
                        PHASE_APPROACH, ST_REACH
                tz = max(hover, min(z_e, carry_z))
                return self._emit(
                    np.clip(target.x - x_e, -c.max_step, c.max_step),
                    np.clip(tz - z_e, -c.max_step, c.max_step), 0.0), \
                    PHASE_APPROACH, ST_REACH
            gap = z_e - z_grab
            grip = 1.0 if gap < 2.0 else 0.0
            if gap > 0.3:
                dz = -self._decel(gap, c.max_step)
                dx = float(np.clip(target.x - x_e, -0.6, 0.6))
                return self._emit(dx, dz, grip), PHASE_DESCEND, ST_REACH
            # pressed onto the top: hold position, keep grip closed
            return self._emit(0.0, -0.2, 1.0), PHASE_PUSH, ST_REACH

        # latched from here on
        if abs(target.x - goal_x) > 0.8 * c.tol_success:
            if z_e < carry_z - 1.0:
                return self._emit(0.0, c.max_step, 1.0), PHASE_APPROACH, \
                    ST_LIFT
            # CARRY: track the goal column; effector offset = latch
            dx = float(np.clip((goal_x + (x_e - target.x)) - x_e,
                               -c.max_step, c.max_step))
            dz = float(np.clip(carry_z - z_e, -1.0, 1.0))
            return self._emit(dx, dz, 1.0), PHASE_APPROACH, ST_CARRY
        # PLACE: decel-descend until the object hovers just over the
        # goal surface, then release
        target_obj_z = self.goal_top + w + 0.4
        gap = target_obj_z - target.z
        if abs(gap) <= 0.6:
            return self._emit(0.0, 0.3, 0.0), PHASE_RETREAT, ST_PLACE
        dz = self._decel(gap, c.max_step)
        dx = float(np.clip(goal_x - target.x, -0.6, 0.6))
        return self._emit(dx, dz, 1.0), PHASE_DESCEND, ST_PLACE
