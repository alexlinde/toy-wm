"""auto4_v3 — single-instruction F4 teacher with runtime method switching.

auto4_v2 (collect._auto4_policy) picks ONE sub-teacher from the start
geometry and never switches. v3 keeps that start-geometry method
(auto4_corridor_blocked) and the same sub-teachers, but re-dispatches
every step as a pure function of ObservableState (memoryless, A7-clean;
it never assumes the start state, so it can take over mid-episode):

  pedestal goal    PickPlaceTeacher(ped top), action for action (= v2).
  tile goal, in order:
  0. on effector   an object rests ON the effector (fell onto it; a
                   grip would latch it from below, unplaceable): open the
                   grip, slide sideways toward the roomier side.
  1. held          latched on the commanded object -> the ground-carry
                   teacher finishes the carry (whatever the method).
                   Latched on the OTHER object (held = minimum surface
                   separation, the engine's latch metric on observable
                   geometry) -> park it: ground-carry it to _park_x.
  2. finish        commanded object unheld, resting on the ground,
                   settled (|d pos| from s.prev <= SETTLE_EST), within
                   tol_success, and the effector NOT push-engaged with it
                   (at pushing height, |z_e - (ground_z + w)| < ENGAGE_Z,
                   AND within w + effector_radius + ENGAGE_RANGE of it
                   horizontally, either side) -> leave it: the
                   ground-carry teacher's retreat (rise straight up, then
                   away; its own on_goal branch, which this state always
                   satisfies) under BOTH methods. Push-engaged -> normal
                   dispatch, so a push in progress (in contact, trailing
                   a coasting object, or just past a small overshoot) is
                   centred to PushTeacher's own STOP_FRAC_V2 stop as in
                   v2. After a carry set-down the effector sits on the
                   object's top (w + r above pushing height): not engaged.
  2b. stacked      the other object rests on top of the commanded one ->
                   park it (both methods; nothing grabs or pushes the
                   commanded object out from under it).
  3. hemmed in     push-method scenes only; the ground carry acts when
                   a. the push approach zone is obstructed by the other
                      object as observed now (push_approach_blocked), or
                   b. wall-pinned: the push contact x behind the object
                      is outside the effector's clamp box by so much that
                      at the clamp the effector centre is still >=
                      PIN_INSET inside the object's half-width (smaller
                      shortfalls occur at clean starts, up to 3.5 u, and
                      PushTeacher's clamped descent pushes those fine;
                      pinned-at-wall states are 4.6-6.5 u short), or
                   c. the other object is in contact AHEAD on the goal
                      side (PushTeacher's train_jam geometry) while the
                      object is outside tol AND the goal column is free
                      for a set-down (|other.x - goal| >= w + w_o +
                      SETDOWN_CLEAR) — with the other object on/next to
                      the goal a carry cannot place, the train push can;
                      or
                   d. the object is not resting on the ground (on the
                      pedestal / on the other object): a push cannot
                      reach it.
                   Otherwise the push teacher acts.
  carry method     the ground-carry teacher throughout (= v2).

No flip-flop: every switch into the carry is resolved by the carry
itself (positions do not change while it reaches over the top; once
latched rule 1 holds it until it places within 0.8 tol, which is inside
the finish rule), so a push->carry switch happens at most once per
disturbance and carry->push never happens without an external push.
"""

import dataclasses

import numpy as np

from toy_wm.teachers.base import PHASE_RETREAT, Policy
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import STOP_FRAC_V2, PushTeacher
from toy_wm.teachers.seq4x2 import (APPROACH_MARGIN, ENGAGE_RANGE, SETTLE_EST,
                                    auto4_corridor_blocked,
                                    push_approach_blocked)
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.world import ObservableState, ObsGoal

METHODS4 = ("push", "carry", "place")
SETDOWN_CLEAR = 1.0   # u: free gap the carried object needs at the goal
REST_TOL = 0.5        # u: |z - (ground_z + size)| for "resting on ground"
ENGAGE_Z = 2.0        # u: pushing-height band around ground_z + w
# (PushTeacher switches DESCEND->PUSH within 1.2 u of ground_z + w and
# servos to it while pushing; its hover is ~10 u higher)
PIN_INSET = 1.0       # u: clamp point this far inside the object = pinned
PARK_STEP = 0.25      # u: candidate grid for parking the other object


def auto4_method(scene) -> str:
    """The single-instruction start-geometry method (auto4_v2's rule)."""
    if scene.goal_kind == "ped":
        return "place"
    tgt = scene.objects[scene.target_idx]
    blocked = auto4_corridor_blocked(
        tgt.x0, scene.goal_x, tuple(o.x0 for i, o in enumerate(scene.objects)
                                    if i != scene.target_idx))
    return "carry" if blocked else "push"


class Auto4V3Teacher(Policy):
    version = "auto4_v3"

    def __init__(self, c: PhysicsConstants, method: str):
        if method not in METHODS4:
            raise ValueError(f"unknown method {method!r}")
        self.c = c
        self.method = method
        if method == "place":
            self.place = PickPlaceTeacher(c, c.ground_z + c.ped_height)
        self.carry = PickPlaceTeacher(c, c.ground_z)
        self.push = PushTeacher(c, STOP_FRAC_V2)

    # -- observable predicates --------------------------------------------

    def _speed(self, s: ObservableState, o) -> float:
        if s.prev is None:
            return 0.0
        for po in s.prev.objects:
            if po.color_idx == o.color_idx:
                return float(np.hypot(o.x - po.x, o.z - po.z))
        raise RuntimeError(f"object {o.color_idx} missing from prev")

    def _on_ground(self, o) -> bool:
        # strict: implies PickPlaceTeacher's on_goal height test
        return abs(o.z - (self.c.ground_z + o.size)) < REST_TOL

    def _sep(self, s: ObservableState, o) -> float:
        """Surface separation effector<->object from observables (the
        engine's latch metric, public geometry): the latch holds the
        object that was nearest at grip time, at a fixed offset, so the
        held object is the one at minimum separation."""
        r = self.c.effector_radius
        dx, dz = s.effector_x - o.x, s.effector_z - o.z
        if o.shape == "ball":
            return float(np.hypot(dx, dz)) - (r + o.size)
        ax, az = abs(dx) - o.size, abs(dz) - o.size
        outside = float(np.hypot(max(ax, 0.0), max(az, 0.0)))
        inside = min(max(ax, az), 0.0)
        return (outside if outside > 0.0 else inside) - r

    def push_engaged(self, s: ObservableState, o) -> bool:
        """Effector at pushing height next to the object, either side
        (in contact, trailing a coasting object, or just overshot)."""
        c = self.c
        return abs(s.effector_z - (c.ground_z + o.size)) < ENGAGE_Z \
            and abs(s.effector_x - o.x) \
            < o.size + c.effector_radius + ENGAGE_RANGE

    def _stacked(self, o, other) -> bool:
        """The other object rests on top of the commanded one (its bottom
        within 1 u of the commanded object's top, overlapping
        horizontally):
        nothing can grab or push the commanded object out cleanly."""
        return abs((other.z - other.size) - (o.z + o.size)) < 1.0 \
            and abs(other.x - o.x) < o.size + other.size

    def _park_x(self, s: ObservableState, o, other, gx: float) -> float:
        """Where to set the other object down when it is in the way: the
        grid point (effector clamp box shrunk by the largest latch offset,
        PARK_STEP) with the largest
        clearance from the commanded object, its goal (+ tol), its push
        approach column and the pedestal, never inside the commanded
        object's corridor to the goal. Pure in observables that do not
        move while the other object is carried; ties -> lowest x."""
        c = self.c
        w_t, w_o, r = o.size, other.size, c.effector_radius
        sgn = 1.0 if gx - o.x > 0 else -1.0
        x_a = o.x - sgn * (w_t + r + 1.0)
        lo, hi = min(o.x, gx), max(o.x, gx)
        best, best_x = -np.inf, None
        # reachable for the held object at any latch offset (<= w_o + r)
        for x in np.arange(c.eff_x_lo + w_o + r, c.eff_x_hi - w_o - r + 1e-9,
                           PARK_STEP):
            x = float(x)
            if lo - w_o - w_t <= x <= hi + w_o + w_t:
                continue
            terms = [abs(x - o.x) - (w_t + w_o),
                     abs(x - gx) - (w_t + w_o + c.tol_success),
                     abs(x - x_a) - (w_o + r + APPROACH_MARGIN)]
            if s.ped_x is not None:
                terms.append(abs(x - s.ped_x) - (c.ped_half_w + w_o))
            score = min(terms)
            if score > best:
                best, best_x = score, x
        if best_x is None:
            raise RuntimeError("auto4_v3: no parking spot for the other "
                               "object")
        return best_x

    def _park(self, s: ObservableState, o, other, gx: float) -> tuple:
        """Ground-carry the other object to _park_x (PickPlaceTeacher on
        a sub-state whose single goal names the other object)."""
        g = ObsGoal(goal_x=self._park_x(s, o, other, gx),
                    target_color_idx=other.color_idx,
                    marker_shape=s.goals[0].marker_shape)
        return self.carry.act(dataclasses.replace(s, goals=(g,)))

    def finished(self, s: ObservableState, o, gx: float) -> bool:
        return s.latched < 0.5 and self._on_ground(o) \
            and abs(o.x - gx) <= self.c.tol_success \
            and self._speed(s, o) <= SETTLE_EST \
            and not self.push_engaged(s, o)

    def hemmed(self, s: ObservableState, o, other, gx: float) -> bool:
        c = self.c
        if not self._on_ground(o):
            return True
        if push_approach_blocked(c, o.x, o.size, gx, other.x, other.size,
                                 s.ped_x):
            return True
        sgn = 1.0 if gx - o.x > 0 else -1.0
        x_push = o.x - sgn * (o.size + c.effector_radius)
        x_reach = float(np.clip(x_push, c.eff_x_lo, c.eff_x_hi))
        if abs(x_reach - o.x) < o.size - PIN_INSET:
            # wall-pinned: even at the clamp the effector's centre is over
            # the object's top, so PushTeacher's descent lands on it
            return True
        jam = (other.x - o.x) * sgn > 0.0 \
            and abs(other.x - o.x) < o.size + other.size + 1.0
        setdown_free = abs(other.x - gx) >= o.size + other.size \
            + SETDOWN_CLEAR
        return jam and abs(o.x - gx) > c.tol_success and setdown_free

    # -- policy ------------------------------------------------------------

    def act(self, s: ObservableState) -> tuple:
        if len(s.goals) != 1:
            raise RuntimeError(f"auto4_v3 needs 1 goal, got {len(s.goals)}")
        if self.method == "place":
            return self.place.act(s)
        goal = s.goals[0]
        gx = goal.goal_x
        o = other = None
        for ob in s.objects:
            if ob.color_idx == goal.target_color_idx:
                o = ob
            else:
                other = ob
        if o is None or other is None:
            raise RuntimeError("auto4_v3: target/other object not observed")
        for ob in (o, other):
            if self._sep(s, ob) < self.c.latch_gap \
                    and ob.z - ob.size > s.effector_z:
                # an object resting ON the effector (fell onto it; a grip
                # would latch it from below and no placement can set it
                # down): open the grip and slide out sideways toward the
                # roomier side so it drops off
                mid = 0.5 * (self.c.eff_x_lo + self.c.eff_x_hi)
                a = np.array([1.0 if s.effector_x < mid else -1.0, 0.0,
                              0.0], dtype=np.float32)
                return a, PHASE_RETREAT
        if s.latched >= 0.5:
            if self._sep(s, other) < self._sep(s, o):
                # holding the other object: set it down out of the way
                return self._park(s, o, other, gx)
            return self.carry.act(s)
        if self.finished(s, o, gx):
            return self.carry.act(s)
        if self._stacked(o, other):
            # the other object sits on the commanded one: lift it off
            return self._park(s, o, other, gx)
        if self.method == "carry" or self.hemmed(s, o, other, gx):
            return self.carry.act(s)
        return self.push.act(s)

