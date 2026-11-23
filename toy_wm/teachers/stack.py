"""stack_v1 — the stacking teacher (R9 design #44): "put the target on
the other object" (the base, always a block).

The crane of pick_place_v2 with the goal column and surface read from the
OBSERVED base at every step (x = base.x, top = base.z + base.size), so
the base may stand anywhere: the ground, a tile, the pedestal top. A pure
function of ObservableState plus the instruction's destination kind
(which reaches it through the constructor, as auto4_v3's does); no
memory, no new fields. The goal's goal_x (the base's start x) is never
read.

  placed   not held, the target resting on the base with its centre over
           it (|dx| <= block_half): RETREAT -- rise straight up (the
           effector sits on the target's top; vertical motion touches
           nothing) to the carry height, then move away horizontally.
  REACH    not held: traverse to the target's column at a height that
           clears every object top and the pedestal in the span (climbing
           first when below it), then the decelerating vertical descent
           onto the target's top, grip closing in the last 2 u.
  release  held, but the held body fits the BASE better than the target
           (only a disturbance does that): open the grip and rise.
  LIFT /   held, |x_target - x_base| > PLACE_DX: rise straight up to the
  CARRY    carry height (the cargo under-hangs by size + effector radius
           and must clear the pedestal and the base wherever it stands),
           then track the base's column.
  PLACE    held, |dx| <= PLACE_DX: decelerating descent until the target
           hovers 0.4 u over the base's top, servoing x onto the base;
           release only with |dx| <= RELEASE_DX (1 u: a ball rests on a
           block's top up to 4 u off centre, world v6).

Stage labels as pick_place (REACH=0 LIFT=1 CARRY=2 PLACE=3 RETREAT=4).
"""

import math

import numpy as np

from toy_wm.teachers.base import (PHASE_APPROACH, PHASE_DESCEND, PHASE_PUSH,
                                  PHASE_RETREAT, Policy)
from toy_wm.teachers.carry4 import HELD_FIT
from toy_wm.teachers.pick_place import (ST_CARRY, ST_LIFT, ST_PLACE,
                                        ST_REACH, ST_RETREAT)
from toy_wm.teachers.push import DESCEND_SLOW, MIN_CMD
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.world import ObservableState

PLACE_DX = 2.0        # u: |x_target - x_base| at or under this -> PLACE
RELEASE_DX = 1.0      # u: release only this close to the base's centre
HOVER_GAP = 3.0       # u: effector bottom over the highest top it crosses
CARRY_GAP = 4.0       # u: cargo bottom over the base's top while carrying
SPAN_PAD = 1.0        # u: margin of the traverse span test


class StackTeacher(Policy):
    version = "stack_v1"

    def __init__(self, c: PhysicsConstants):
        self.c = c

    # ---------------------------------------------------------- helpers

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

    def _bodies(self, s: ObservableState) -> tuple:
        goal = s.goals[0]
        target = base = None
        for o in s.objects:
            if o.color_idx == goal.target_color_idx:
                target = o
            else:
                base = o
        if target is None or base is None:
            raise RuntimeError("stack_v1: target or base not observed")
        return target, base

    def _radial_err(self, s: ObservableState, o) -> float:
        return abs(math.hypot(o.x - s.effector_x, o.z - s.effector_z)
                   - (o.size + self.c.effector_radius))

    def carry_z(self, target, base) -> float:
        """Effector height of the carry: the under-hung cargo (centre
        size + r below the effector) clears the pedestal (pick_place's
        fixed carry) and the base's top wherever the base stands."""
        c = self.c
        w = target.size
        r = c.effector_radius
        return min(c.eff_z_hi,
                   max(c.ground_z + c.ped_height + 2.0 * w + r + 6.0,
                       base.z + base.size + 2.0 * w + r + CARRY_GAP))

    def placed(self, target, base) -> bool:
        """The target rests on the base with its centre over it (the
        truth rule's geometry, without the settle test)."""
        return abs(target.x - base.x) <= self.c.block_half \
            and target.z > base.z + base.size + target.size - 0.5

    def _hover(self, s: ObservableState, x0: float, x1: float) -> tuple:
        """(hover height, anything in the span) for an empty-gripper
        traverse between x0 and x1: the effector bottom HOVER_GAP above
        every object top and the pedestal top within the span."""
        c = self.c
        r = c.effector_radius
        lo, hi = min(x0, x1), max(x0, x1)
        hover = c.ground_z + 2.0 * max(c.ball_radius, c.block_half) \
            + r + HOVER_GAP
        blocked = False
        for o in s.objects:
            if lo - SPAN_PAD - o.size - r <= o.x <= hi + SPAN_PAD + o.size + r:
                blocked = True
                hover = max(hover, o.z + o.size + r + HOVER_GAP)
        if s.ped_x is not None and \
                lo - c.ped_half_w - r <= s.ped_x <= hi + c.ped_half_w + r:
            blocked = True
            hover = max(hover, c.ground_z + c.ped_height + r + HOVER_GAP)
        return min(hover, c.eff_z_hi), blocked

    # ------------------------------------------------------------- act

    def act(self, s: ObservableState) -> tuple:
        c = self.c
        target, base = self._bodies(s)
        w = target.size
        r = c.effector_radius
        x_e, z_e = s.effector_x, s.effector_z
        carry_z = self.carry_z(target, base)

        if s.latched < 0.5 and self.placed(target, base):
            # RETREAT: straight up, then away above everything
            if z_e < carry_z - 1.0:
                return self._emit(0.0, c.max_step, 0.0), PHASE_RETREAT, \
                    ST_RETREAT
            away = c.eff_x_hi if x_e >= base.x else c.eff_x_lo
            return self._emit(np.clip(away - x_e, -c.max_step, c.max_step),
                              0.5, 0.0), PHASE_RETREAT, ST_RETREAT

        if s.latched < 0.5:
            z_grab = target.z + w + r - 0.2
            if abs(x_e - target.x) > 0.75:
                hover, blocked = self._hover(s, x_e, target.x)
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
            return self._emit(0.0, -0.2, 1.0), PHASE_PUSH, ST_REACH

        # latched from here on
        if self._radial_err(s, base) < self._radial_err(s, target) \
                and self._radial_err(s, base) <= HELD_FIT:
            # holding the base (a disturbance): let go and rise
            return self._emit(0.0, c.max_step, 0.0), PHASE_RETREAT, \
                ST_RETREAT
        dx_tb = base.x - target.x
        if abs(dx_tb) > PLACE_DX:
            if z_e < carry_z - 1.0:
                return self._emit(0.0, c.max_step, 1.0), PHASE_APPROACH, \
                    ST_LIFT
            # CARRY: track the base's column (effector offset = latch)
            dx = float(np.clip(dx_tb, -c.max_step, c.max_step))
            dz = float(np.clip(carry_z - z_e, -1.0, 1.0))
            return self._emit(dx, dz, 1.0), PHASE_APPROACH, ST_CARRY
        # PLACE: decel-descend to 0.4 u over the base's top; release only
        # centred within RELEASE_DX
        target_obj_z = base.z + base.size + w + 0.4
        gap = target_obj_z - target.z
        dx = float(np.clip(dx_tb, -0.6, 0.6))
        if abs(gap) <= 0.6:
            if abs(dx_tb) <= RELEASE_DX:
                return self._emit(0.0, 0.3, 0.0), PHASE_RETREAT, ST_PLACE
            return self._emit(dx, 0.0, 1.0), PHASE_DESCEND, ST_PLACE
        dz = self._decel(gap, c.max_step)
        return self._emit(dx, dz, 1.0), PHASE_DESCEND, ST_PLACE
