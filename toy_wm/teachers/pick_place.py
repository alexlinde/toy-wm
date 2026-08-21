"""pick_place_v1 — the F3 teacher (R3 design §2-§3).

Memoryless stage derivation from observables (latched is proprio):
  not latched, object off pedestal  -> REACH (approach + decel-descend
                                       beside the object, advance to
                                       contact, grip)
  latched, |x_obj - ped_x| > tol    -> LIFT (rise to carry height) then
                                       CARRY (traverse over everything)
  latched, over the pedestal        -> PLACE (decel-descend until the
                                       object rests just above the top,
                                       then release)
  not latched, object on pedestal   -> RETREAT (rise + move away; the
                                       success-hold terminator ends it)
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
    version = "pick_place_v1"

    def __init__(self, c: PhysicsConstants):
        self.c = c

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
        ped_x = goal.goal_x
        target = None
        for o in s.objects:
            if o.color_idx == goal.target_color_idx:
                target = o
                break
        if target is None:
            raise RuntimeError("target not observed")
        w = target.size
        ped_top = c.ground_z + c.ped_height
        carry_z = ped_top + 2.0 * w + c.effector_radius + 6.0
        x_e, z_e = s.effector_x, s.effector_z
        on_ped = abs(target.x - ped_x) <= c.tol_success \
            and target.z > c.ground_z + w + 1.0

        if s.latched < 0.5 and on_ped:
            # placed: rise and move away; keep moving during hold
            away = c.eff_x_hi if x_e >= ped_x else c.eff_x_lo
            if z_e < carry_z - 1.0:
                return self._emit(0.0, c.max_step, 0.0), PHASE_RETREAT, \
                    ST_RETREAT
            return self._emit(np.clip(away - x_e, -c.max_step, c.max_step),
                              0.5, 0.0), PHASE_RETREAT, ST_RETREAT

        if s.latched < 0.5:
            # REACH: approach from the side away from the pedestal
            sgn = 1.0 if ped_x > target.x else -1.0
            z_c = target.z          # contact at object center height
            x_a = target.x - sgn * (w + c.effector_radius + 1.0)
            x_a = float(np.clip(x_a, c.eff_x_lo, c.eff_x_hi))
            on_side = (x_a - x_e) * sgn >= -2.5
            hover = c.ground_z + 2.0 * max(c.ball_radius, c.block_half) \
                + c.effector_radius + 3.0
            if not on_side or (x_a - x_e) * sgn > 6.0 and z_e > hover - 1.0:
                # traverse high toward the approach point
                blocked = any(min(x_e, x_a) - 1.0 - o.size <= o.x
                              <= max(x_e, x_a) + 1.0 + o.size
                              for o in s.objects)
                if z_e < hover - 1.0 and blocked:
                    return self._emit(0.0, c.max_step, 0.0), \
                        PHASE_APPROACH, ST_REACH
                return self._emit(
                    np.clip(x_a - x_e, -c.max_step, c.max_step),
                    np.clip(hover - z_e, -c.max_step, c.max_step), 0.0), \
                    PHASE_APPROACH, ST_REACH
            if abs(z_e - z_c) > 1.0:
                dz = self._decel(z_c - z_e, c.max_step)
                dx = float(np.clip(x_a - x_e, -1.0, 1.0))
                return self._emit(dx, dz, 0.0), PHASE_DESCEND, ST_REACH
            # advance into contact with grip closing
            return self._emit(sgn * 0.6, np.clip(z_c - z_e, -0.5, 0.5),
                              1.0), PHASE_PUSH, ST_REACH

        # latched from here on
        if abs(target.x - ped_x) > 0.8 * c.tol_success:
            if z_e < carry_z - 1.0:
                return self._emit(0.0, c.max_step, 1.0), PHASE_APPROACH, \
                    ST_LIFT
            # CARRY: track the pedestal center; effector offset = latch
            dx = float(np.clip((ped_x + (x_e - target.x)) - x_e,
                               -c.max_step, c.max_step))
            dz = float(np.clip(carry_z - z_e, -1.0, 1.0))
            return self._emit(dx, dz, 1.0), PHASE_APPROACH, ST_CARRY
        # PLACE: decel-descend until the object hovers just over the top
        target_obj_z = ped_top + w + 0.4
        gap = target_obj_z - target.z
        if abs(gap) <= 0.6:
            return self._emit(0.0, 0.3, 0.0), PHASE_RETREAT, ST_PLACE
        dz = self._decel(gap, c.max_step)
        dx = float(np.clip(ped_x - target.x, -0.6, 0.6))
        return self._emit(dx, dz, 1.0), PHASE_DESCEND, ST_PLACE
