"""carry4_v2 — the F4 carry teacher for arranged starts (R9 amendment #22).

PickPlaceTeacher (carry to the goal surface: ground for tile goals,
ground + ped_height for pedestal goals) plus ONE rule, a pure stateless
function of ObservableState (no new fields):

  If the OTHER object rests on the instructed one, or the gripper is
  holding the OTHER object (inferred from geometry: the latched body is
  the one whose centre is nearest the effector; `latched` is only a flag),
  pick the other object up, set it down on clear ground at a set-aside x,
  then carry on with the instructed object.

  The same routine clears an OCCUPIED DESTINATION: when the other object
  rests on the destination (tile goal: on the ground with its centre
  within tile_half_w of goal_x; pedestal goal: resting on the pedestal
  top; neither while the instructed object rests on the other one, which
  is then taken first, as the plain carry does) and the
  instructed object is neither in hand nor already within tol_success of
  the goal, the other object is picked up and set aside first. If the
  instructed object is ALREADY in hand when the destination is occupied
  (a shake or burst put the blocker there mid-carry), the plain carry
  behaviour is kept: press down onto the blocker and release (the
  physics then shoves it aside; this is what today's teacher does).

Set-aside x: a pure function of (instructed x, goal x, pedestal x, wall
constants), identical at every step of the episode because none of those
move while the other object is being set aside. Candidates are the 1-u
grid inside the wall margin; a candidate is clear when it is at least
the exclusion distance from the instructed object, the destination and
the pedestal, tried at a comfortable clearance first and at the physical
minimum plus placement error second (ASIDE_TIERS, see _aside_x). Among
clear candidates the one nearest the instructed object wins (ties: lower
x); if none is clear, the largest margin. The
occupied-destination rule only fires when a clear set-aside x exists (with
none, the plain carry behaviour is kept: moving the blocker to an unclear
spot could never finish).

While the other object is held the aside routine (PickPlaceTeacher with
the other object as target, goal = the set-aside x, goal surface =
ground) runs to release. After release the other object rests on clear
ground beside the instructed one: neither trigger fires and the plain
carry teacher takes over.
"""

import dataclasses
import math

from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.world import ObsGoal, ObservableState

ASIDE_GRID = 1.0
ASIDE_TOL = 2.0             # u: set-aside placement tolerance
# (gap beyond touching, u between a set-aside object's edge and a wall):
# comfortable first, the physical minimum plus placement error second
ASIDE_TIERS = ((3.0, 4.0), (1.0, 2.0))
STACK_DZ = 4.0              # "rests on": the footprints overlap (|dx| < sum
                            # of half-widths) and the centre-height gap
                            # exceeds this
TOP_DZ = 2.0               # u: centre-height gap that counts as 'resting on'
LIFT_MIN = 1.0              # u above ground rest height that counts as lifted
ASIDE_NEAR = 2.0            # u from the set-aside x that counts as over it
HELD_FIT = 2.5              # u: max radial misfit of the held-object test


class Carry4Teacher(PickPlaceTeacher):
    version = "carry4_v2"

    def __init__(self, c: PhysicsConstants, goal_top: float):
        super().__init__(c, goal_top)
        # the set-aside routine settles within ASIDE_TOL of the set-aside x
        # (tighter than tol_success: a looser stop would leave the other
        # object inside the zone it is being cleared from)
        self._aside = PickPlaceTeacher(
            dataclasses.replace(c, tol_success=ASIDE_TOL), c.ground_z)

    def _aside_x(self, t_x: float, goal_x: float, ped_x, w: float) -> tuple:
        """-> (x, clear). Tiers of clearances, each a (gap, wall margin)
        pair; the first tier with any qualifying grid point decides, and
        within it the point nearest the instructed object (ties: lower x).
        What each distance is for: from the instructed object and from the
        goal, 2w (touching) + gap so the carry can grab / rest the
        instructed object centred without the set-aside one in the way;
        from the pedestal, ped_half_w + w + gap so it does not lean on
        the flank; gap also covers the placement error of the aside
        routine, and in every tier (2w + gap) - ASIDE_TOL stays above the
        occupied trigger (tile_half_w), so an object that stopped within
        ASIDE_TOL of its set-aside x can never re-trigger the rule.
        With no qualifying point in any tier: the largest margin of the
        last tier, clear = False."""
        c = self.c
        best = None
        for gap, wall in ASIDE_TIERS:
            lo = c.wall_x_lo + w + wall
            hi = c.wall_x_hi - w - wall
            n = int((hi - lo) / ASIDE_GRID) + 1
            best = None
            for k in range(n):
                x = lo + ASIDE_GRID * k
                margin = min(abs(x - t_x) - (2.0 * w + gap),
                             abs(x - goal_x) - (2.0 * w + gap))
                if ped_x is not None:
                    margin = min(margin, abs(x - ped_x)
                                 - (c.ped_half_w + w + gap))
                key = (0 if margin >= 0.0 else 1,
                       abs(x - t_x) if margin >= 0.0 else -margin, x)
                if best is None or key < best[0]:
                    best = (key, x)
            if best[0][0] == 0:
                break
        return best[1], best[0][0] == 0

    def act(self, s: ObservableState) -> tuple:
        goal = s.goals[0]
        target = other = None
        for o in s.objects:
            if o.color_idx == goal.target_color_idx:
                target = o
            else:
                other = o
        if target is None:
            raise RuntimeError("target not observed")
        if other is None:
            return super().act(s)
        on_target = (abs(other.x - target.x) < target.size + other.size
                     and other.z - target.z > STACK_DZ)
        # the instructed object pressed down onto the other one (the carry
        # lands it on an occupied destination): then it is the one in hand
        target_on_other = (abs(other.x - target.x) < target.size + other.size
                           and target.z - other.z > TOP_DZ)
        holds_other = False
        if s.latched > 0.5 and not target_on_other:
            # the grip latches an object within latch_gap of the effector
            # surface, from any side (a burst can close it beside the
            # object), so the held one sits at centre distance about
            # size + effector_radius; it is the better radial fit
            def err(o):
                return abs(math.hypot(o.x - s.effector_x,
                                      o.z - s.effector_z)
                           - (o.size + self.c.effector_radius))
            holds_other = err(other) <= HELD_FIT and err(other) < err(target)
        # destination occupied by the other object while the instructed one
        # is not in hand (the instructed one in hand keeps the plain carry
        # behaviour: pressing down onto the blocker): clear it first
        ax, ax_clear = self._aside_x(target.x, goal.goal_x, s.ped_x,
                                     other.size)
        occupied = False
        if s.latched < 0.5 and not holds_other \
                and abs(target.x - goal.goal_x) > self.c.tol_success:
            if self.goal_top > self.c.ground_z + 0.5:
                # pedestal goal: the other one resting on the pedestal top
                occupied = (other.z > self.goal_top + other.size - 1.5
                            and abs(other.x - goal.goal_x)
                            < self.c.ped_half_w + other.size)
            else:
                # tile goal: on the ground, so near the goal x that the
                # instructed object could not rest centred there
                occupied = (other.z <= self.c.ground_z + other.size
                            + LIFT_MIN
                            and abs(other.x - goal.goal_x)
                            < self.c.tile_half_w)
        occupied = occupied and ax_clear and not target_on_other
        if holds_other:
            # being set aside means lifted off the ground, or already
            # over the set-aside x; an object resting on the ground
            # anywhere else is only fitting the geometry by accident (the
            # instructed object jammed against it)
            lifted = other.z > self.c.ground_z + other.size + LIFT_MIN
            holds_other = lifted or abs(other.x - ax) <= ASIDE_NEAR
        if not (on_target or occupied or holds_other):
            return super().act(s)
        sub = dataclasses.replace(
            s, goals=(ObsGoal(goal_x=ax, target_color_idx=other.color_idx,
                              marker_shape=other.shape),))
        return self._aside.act(sub)
