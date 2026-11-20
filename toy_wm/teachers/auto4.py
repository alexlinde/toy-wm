"""auto4_v3 — the F4 single-instruction teacher for follow-up starts
(R9 amendment #34).

auto4_v2 (collect._auto4_policy) picks ONE sub-teacher per episode from
the scene's generated start. That is wrong for a start that is not the
generated one (an arranged start, a second instruction, a drag), so v3
re-derives the method EVERY STEP from what is observed. A pure function
of ObservableState plus the instruction's destination kind (which the
constructor receives, as auto4_v2's dispatch does); no memory, no new
fields:

  1. Pedestal destination: carry (PickPlaceTeacher onto the pedestal
     top), exactly as auto4_v2.
  2. Tile destination:
       - the gripper holds the instructed object -> carry (finish it);
       - the gripper holds the OTHER object (only a disturbance can do
         that) -> open the grip and rise, then decide again;
       - the other object blocks the corridor between the instructed
         object's CURRENT x and the tile (seq4x2.auto4_corridor_blocked,
         the auto4 rule, on observed positions) -> carry;
       - otherwise PUSH: from the pedestal top when the instructed object
         rests there (3), else PushTeacher(push_v2) along the ground.
  3. Push from the pedestal top (new control, `_ped_push`): approach on
     the WALL's side of the object (the side away from the tiles: the
     pedestal sits on a flank and both tiles lie on its open side), at
     a hover that clears the object, descend (decelerating) to the
     object's own height, and push it horizontally toward the tiles at
     a capped speed. The object stays on the top until its centre is
     ped_half_w + w past the pedestal centre (the engine's inflated
     AABB), then drops straight down beside the open flank; from then
     on (resting test false) the ordinary ground push carries on.

Held inference (as carry4_v2): `latched` is only a flag; the held body
is the one whose centre-to-effector distance best fits size +
effector_radius.

Where a memoryless switch can flip mid-episode, and why it stays sane:
  - after a carry's release at the tile the instructed object is no
    longer held and the corridor from its x to the tile is a few units
    wide, so the push takes over: inside STOP_FRAC_V2 * tol it retreats
    (climbing first, since the released object is under the effector),
    otherwise it nudges the object to the centre. The push never closes
    the grip, so it can never re-trigger the held rule.
  - while the object falls off the pedestal (not resting on the top any
    more, not yet on the ground) the ground push is already in charge;
    it climbs before crossing over the object and descends behind it
    (clamped out of the pedestal's shadow).
  - a push that overshoots the tile into the other object's
    neighbourhood can make the corridor test fire; the carry then
    finishes the job (the seq4x2 runtime-correction precedent).
"""

import math

import numpy as np

from toy_wm.teachers.base import (PHASE_APPROACH, PHASE_DESCEND, PHASE_PUSH,
                                  PHASE_RETREAT, Policy)
from toy_wm.teachers.carry4 import HELD_FIT
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import (APPROACH_CLEAR, DESCEND_SLOW, ENGAGE_PEN,
                                  HOVER_MARGIN, MIN_CMD, PUSH_CAP,
                                  STOP_FRAC_V2, PushTeacher)
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.world import ObservableState

ON_TOP_DZ = 1.0        # u: centre within this of the resting height on the
                       # pedestal top counts as resting there
PED_ON_SIDE = -2.5     # u: same slack as PushTeacher's on_side (contact
                       # engagement must not flip the approach test)
PED_FAR = 6.0          # u: farther than this behind the approach point:
                       # come in at the hover height (PushTeacher's 6 u)
PED_Z_TOL = 1.2        # u: height error that still counts as at contact
                       # height (PushTeacher's descend threshold)


class Auto4V3Teacher(Policy):
    version = "auto4_v3"

    def __init__(self, c: PhysicsConstants, goal_top: float):
        self.c = c
        self.goal_top = goal_top
        self._carry = PickPlaceTeacher(c, goal_top)
        self._push = PushTeacher(c, STOP_FRAC_V2)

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

    def _move(self, s: ObservableState, tx: float, tz: float) -> np.ndarray:
        c = self.c
        tx = float(np.clip(tx, c.eff_x_lo, c.eff_x_hi))
        tz = float(np.clip(tz, c.eff_z_lo, c.eff_z_hi))
        return self._emit(tx - s.effector_x, tz - s.effector_z, 0.0)

    def _radial_err(self, s: ObservableState, o) -> float:
        return abs(math.hypot(o.x - s.effector_x, o.z - s.effector_z)
                   - (o.size + self.c.effector_radius))

    def on_ped_top(self, s: ObservableState, o) -> bool:
        """o rests on the pedestal top: inside the engine's inflated top
        (|dx| <= ped_half_w + size) and at the resting height."""
        c = self.c
        if s.ped_x is None:
            return False
        top = c.ground_z + c.ped_height
        return (abs(o.x - s.ped_x) <= c.ped_half_w + o.size
                and o.z > top + o.size - ON_TOP_DZ)

    def method(self, s: ObservableState) -> str:
        """'carry' | 'release' | 'ped_push' | 'push' for this state."""
        goal = s.goals[0]
        target = other = None
        for o in s.objects:
            if o.color_idx == goal.target_color_idx:
                target = o
            else:
                other = o
        if target is None:
            raise RuntimeError("target not observed")
        if self.goal_top > self.c.ground_z + 0.5:
            return "carry"
        if s.latched > 0.5:
            if other is None or self._radial_err(s, target) \
                    <= self._radial_err(s, other):
                return "carry"
            if self._radial_err(s, other) <= HELD_FIT:
                return "release"
            return "carry"
        if other is not None and auto4_corridor_blocked(
                target.x, goal.goal_x, (other.x,)):
            return "carry"
        if self.on_ped_top(s, target):
            return "ped_push"
        return "push"

    # ------------------------------------------------------------- act

    def act(self, s: ObservableState) -> tuple:
        m = self.method(s)
        if m == "carry":
            return self._carry.act(s)
        if m == "push":
            return self._push.act(s)
        if m == "release":
            return self._emit(0.0, self.c.max_step, 0.0), PHASE_RETREAT
        return self._ped_push(s)

    def _ped_push(self, s: ObservableState) -> tuple:
        """Push the instructed object off the pedestal top toward the
        tiles, from the wall's side, at the object's own height."""
        c = self.c
        goal = s.goals[0]
        target = None
        for o in s.objects:
            if o.color_idx == goal.target_color_idx:
                target = o
        w = target.size
        r = c.effector_radius
        sgn = 1.0 if goal.goal_x > s.ped_x else -1.0
        top = c.ground_z + c.ped_height
        z_c = target.z
        contact = w + r
        x_a = float(np.clip(target.x - sgn * (contact + APPROACH_CLEAR),
                            c.eff_x_lo, c.eff_x_hi))
        # hover that clears the object on the pedestal top
        hover = top + 2.0 * w + r + HOVER_MARGIN
        x_e, z_e = s.effector_x, s.effector_z
        behind = (x_a - x_e) * sgn
        if behind < PED_ON_SIDE or behind > PED_FAR:
            # wrong side, or far behind: cross over at the hover height,
            # climbing first when anything (objects, pedestal) is in the
            # traverse span below it
            lo, hi = min(x_e, x_a), max(x_e, x_a)
            blocked = any(lo - 1.0 - o.size <= o.x <= hi + 1.0 + o.size
                          for o in s.objects) \
                or lo - c.ped_half_w - r <= s.ped_x <= hi + c.ped_half_w + r
            if z_e < hover - 1.0 and blocked:
                return self._move(s, x_e, hover + 2.0), PHASE_APPROACH
            return self._move(s, x_a, hover), PHASE_APPROACH
        if abs(z_e - z_c) > PED_Z_TOL:
            # descend behind the object, decelerating in the last
            # DESCEND_SLOW u (PushTeacher's descend)
            gap = z_e - z_c
            agap = abs(gap)
            if agap > DESCEND_SLOW:
                return self._move(s, x_a, z_c), PHASE_DESCEND
            cap = max(0.3, 0.2 * agap)
            dz_u = float(np.clip(z_c - z_e, -cap, cap))
            dx_u = float(np.clip(x_a - x_e, -1.0, 1.0))
            return self._emit(dx_u, dz_u, 0.0), PHASE_DESCEND
        # PUSH: velocity-capped horizontal servo through gentle contact
        tx = float(np.clip(target.x - sgn * (contact - ENGAGE_PEN),
                           c.eff_x_lo, c.eff_x_hi))
        dx_u = float(np.clip(tx - x_e, -PUSH_CAP, PUSH_CAP))
        return self._emit(dx_u, z_c - z_e, 0.0), PHASE_PUSH
