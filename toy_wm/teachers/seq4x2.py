"""auto4x2_v2 — the F4x2 sequential teacher ("put X on Y, then Z on W").

Composes the existing sub-teachers, one per instruction pair, executed
in the given order:
  pedestal goal -> PickPlaceTeacher(ped top)        ("place")
  stack goal    -> StackTeacher (stack_v1)           ("stack"; R9 design
                   #44: only as the second clause, "B on A", A a block)
  tile goal     -> PushTeacher(STOP_FRAC_V2)         ("push"), or a
                   PickPlaceTeacher(ground) carry    ("carry"): pair 1
                   by the single-instruction auto4 rule (other object's
                   start within the corridor +-2 u), pair 2 when the push
                   corridor or approach zone is obstructed by the other
                   object parked at pair 1's destination.
The per-pair method is fixed at construction as a pure function of the
scene geometry (as auto4 does); everything else is derived every step
from ObservableState (memoryless, A7-clean). One runtime exception: a
push pair whose (re)delivery push is obstructed by the other object AS
OBSERVED NOW — its approach zone, e.g. after an overshoot with the
other object parked behind it — is corrected by a carry instead; inside
tol it is accepted.

  held object      latched -> keep serving the pair whose object is held
                   (finish a carry before switching anything)
  pair-1 done?     its object at its destination by the sub-teacher's own
                   finish criterion (push: |dx| <= REOPEN_FRAC_V2*tol, the
                   push2 hysteresis band above STOP_FRAC_V2, or |dx| <= tol
                   when a correction push would be obstructed or the
                   object is train-jammed against the other; carry/place:
                   PickPlace's on_goal = |dx| <= tol AND resting on the
                   goal surface), not moving (> SETTLE_EST u/step), and
                   not held. A pair-1 object knocked out of place later
                   re-opens pair 1 (unless the other object is in hand).
  withdrawn?       before pair 2 starts, the effector must not be left
                   touching/over pair 1's object: for a GROUND object it
                   rises straight up to SAFE_GAP above its top; for an
                   object ON THE PEDESTAL (top 20 u = the sub-teachers'
                   hover_z, so a diagonal descent from above could clip
                   it) it rises above every object, then traverses until
                   horizontally clear by size + r + WITHDRAW_CLEAR. The
                   gate is off while the effector is engaged with pair
                   2's object (else a pair-2 move near pair 1's object
                   limit-cycles with the withdrawal). The same gate runs
                   in reverse when pair 1 re-opens after pair 2 is done.
  both done        rise straight up (anti-idle) while the conjunctive
                   truth hold runs.

Returns (action, phase, stage): stage = the pursued pair index (0 =
first instruction, 1 = second), STAGE_NONE once both are done.
"""

import dataclasses

import numpy as np

from toy_wm.teachers.base import PHASE_RETREAT, Policy
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import (APPROACH_CLEAR, MIN_CMD, STOP_FRAC_V2,
                                  PushTeacher)
from toy_wm.teachers.stack import StackTeacher
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.scenes import object_half_width
from toy_wm.world.world import ObservableState

STAGE_NONE = 255       # stage label once both instructions are done
REOPEN_FRAC_V2 = 0.6   # re-open anything parked beyond this * tol_success
CORRIDOR_CLEAR = 2.0   # u of free gap past the target's swept body
APPROACH_MARGIN = 1.0  # u around the effector's descend column
WITHDRAW_CLEAR = 2.0   # u horizontal gap effector<->pair-1 object
SETTLE_EST = 0.3       # u/ctrl: "still moving" (push2's v_est rule)
SAFE_GAP = 2.0         # u effector bottom above an object top to cross it
ENGAGE_RANGE = 3.0     # u past contact distance: effector engaged w/ pair 2

METHODS = ("push", "carry", "place", "stack")


AUTO4_CORRIDOR_PAD = 2.0   # u: the single-instruction (auto4) corridor pad


def auto4_corridor_blocked(x0: float, goal_x: float, other_xs) -> bool:
    """THE single-instruction F4 method rule (collect._auto4_policy): a
    tile goal is CARRIED when any other object's start x lies within
    [min(x0, goal) - 2, max(x0, goal) + 2], else pushed. Shared with
    plan_methods' pair 1 so identical geometry gets the identical method
    whether it is a single instruction or the first of two."""
    lo = min(x0, goal_x) - AUTO4_CORRIDOR_PAD
    hi = max(x0, goal_x) + AUTO4_CORRIDOR_PAD
    return any(lo <= x <= hi for x in other_xs)


def push_obstructed(c: PhysicsConstants, x0: float, w_t: float, gx: float,
                    other_x: float, w_o: float, ped_x: float) -> bool:
    """True when a ground push of a target (x0, half w_t) to gx is
    obstructed by another body (other_x, half w_o): it lies in the
    target's forward sweep up to contact distance + CORRIDOR_CLEAR past
    the goal, or under/beside the effector's descend column behind the
    target (PushTeacher's approach point, incl. its pedestal clamp)."""
    sgn = 1.0 if gx > x0 else -1.0
    reach = gx + sgn * (w_t + w_o + CORRIDOR_CLEAR)
    if min(x0, reach) <= other_x <= max(x0, reach):
        return True
    return push_approach_blocked(c, x0, w_t, gx, other_x, w_o, ped_x)


def push_approach_blocked(c: PhysicsConstants, x0: float, w_t: float,
                          gx: float, other_x: float, w_o: float,
                          ped_x: float) -> bool:
    """The approach-zone half of push_obstructed: another body under or
    beside the effector's descend column behind the target (PushTeacher's
    approach point, incl. its pedestal clamp)."""
    sgn = 1.0 if gx > x0 else -1.0
    r = c.effector_radius
    x_a = float(np.clip(x0 - sgn * (w_t + r + APPROACH_CLEAR),
                        c.eff_x_lo, c.eff_x_hi))
    shadow = c.ped_half_w + r + 0.5
    if abs(x_a - ped_x) < shadow:
        side = 1.0 if x0 >= ped_x else -1.0
        x_a = float(np.clip(ped_x + side * shadow, c.eff_x_lo, c.eff_x_hi))
    return abs(other_x - x_a) < w_o + r + APPROACH_MARGIN


def plan_methods(scene, c: PhysicsConstants) -> tuple:
    """Per-pair method ('push' | 'carry' | 'place'), a pure function of
    the scene geometry. Pair 1 uses EXACTLY the single-instruction rule
    (auto4_corridor_blocked, other object at its start). Pair 2 uses the
    extended rule (push_obstructed: corridor + approach zone) with the
    other object (= pair 1's object) at pair 1's destination — single-
    instruction scenes never have an object in the approach zone
    (OBJ_MUTUAL_GAP), a parked pair-1 object can be there."""
    out = []
    for k, (o, g) in enumerate(scene.pairs):
        if g == "ped":
            out.append("place")
            continue
        if g == "obj":
            # R9 design #44: "B on A" (always the second clause)
            out.append("stack")
            continue
        other = 1 - o
        if k == 0:
            blocked = auto4_corridor_blocked(
                scene.objects[o].x0, scene.pair_goal_x(0),
                (scene.objects[other].x0,))
            out.append("carry" if blocked else "push")
            continue
        other_x = scene.pair_goal_x(0)
        blocked = push_obstructed(
            c, scene.objects[o].x0,
            object_half_width(scene.objects[o].shape, c),
            scene.pair_goal_x(k), other_x,
            object_half_width(scene.objects[other].shape, c), scene.ped_x)
        out.append("carry" if blocked else "push")
    return tuple(out)


class Seq4x2Teacher(Policy):
    version = "auto4x2_v2"

    def __init__(self, c: PhysicsConstants, target_colors: tuple,
                 methods: tuple):
        """target_colors: the commanded objects' colour ids in instruction
        order (world v5: colour is not the slot); methods: per pair, from
        plan_methods."""
        if len(target_colors) != 2 or len(methods) != 2:
            raise ValueError("Seq4x2Teacher: exactly two pairs and methods")
        for m in methods:
            if m not in METHODS:
                raise ValueError(f"unknown method {m!r}")
        self.c = c
        self.target_colors = tuple(target_colors)
        self.methods = tuple(methods)
        self.subs = []
        # push pairs keep a carry teacher for OBSTRUCTED corrections
        self.carry = PickPlaceTeacher(c, c.ground_z)
        for m in methods:
            if m == "push":
                self.subs.append(PushTeacher(c, STOP_FRAC_V2))
            elif m == "carry":
                self.subs.append(PickPlaceTeacher(c, c.ground_z))
            elif m == "stack":
                self.subs.append(StackTeacher(c))
            else:
                self.subs.append(PickPlaceTeacher(c,
                                                  c.ground_z + c.ped_height))

    # -- observable predicates --------------------------------------------

    def _obj(self, s: ObservableState, color_idx: int):
        for o in s.objects:
            if o.color_idx == color_idx:
                return o
        raise RuntimeError(f"object {color_idx} not observed")

    def _speed(self, s: ObservableState, o) -> float:
        if s.prev is None:
            return 0.0
        for po in s.prev.objects:
            if po.color_idx == o.color_idx:
                return float(np.hypot(o.x - po.x, o.z - po.z))
        raise RuntimeError(f"object {o.color_idx} missing from prev")

    def _held(self, s: ObservableState, objs: list):
        """Pair index whose object is latched (the latch sits on the
        object's top: smallest |dx| + |dz - latch offset|), else None."""
        if s.latched < 0.5:
            return None
        r = self.c.effector_radius
        err = [abs(o.x - s.effector_x)
               + abs(s.effector_z - (o.z + o.size + r)) for o in objs]
        return int(np.argmin(err))

    def _push_blocked(self, s: ObservableState, k: int, o, other) -> bool:
        """The push that would (re)deliver pair k's object from where it
        IS now must APPROACH through the other object where IT is now.
        Approach zone only: the forward corridor is the planner's call
        (pair 1 = auto4's rule, which accepts pushing toward a nearby
        object); a runtime corridor check would silently turn those
        planned pushes into carries. Never true at pair 1's start
        (OBJ_MUTUAL_GAP keeps start approach zones clear)."""
        return push_approach_blocked(self.c, o.x, o.size, s.goals[k].goal_x,
                                     other.x, other.size, s.ped_x)

    def _done(self, s: ObservableState, k: int, o, other) -> bool:
        c = self.c
        adv = abs(o.x - s.goals[k].goal_x)
        if self.methods[k] == "push":
            # push2 hysteresis band; a correction push that would have to
            # approach through the other object is not attempted inside
            # tol (it knocks the other object out of place — the dev
            # census limit cycle), the object is accepted where it is
            # Also accepted inside tol: PushTeacher's own train-jam stop
            # (the other body in contact AHEAD on the goal side — auto4's
            # rule pushes toward a nearby object; the pair jams short of
            # the stop radius and PushTeacher retreats there by design).
            sgn = 1.0 if s.goals[k].goal_x - o.x > 0 else -1.0
            jam = (other.x - o.x) * sgn > 0.0 \
                and abs(other.x - o.x) < o.size + other.size + 1.0
            at = adv <= REOPEN_FRAC_V2 * c.tol_success or (
                adv <= c.tol_success
                and (jam or self._push_blocked(s, k, o, other)))
        elif self.methods[k] == "stack":
            # StackTeacher's own placed criterion (its RETREAT
            # condition); the base is the other pair's object
            at = self.subs[k].placed(o, other)
        else:
            # PickPlaceTeacher's own on_goal criterion (its RETREAT
            # condition): a stricter cut here would deadlock with a
            # sub-teacher that only ever retreats from a tol-edge place
            at = adv <= c.tol_success \
                and o.z > self.subs[k].goal_top + o.size - 0.5
        return at and self._speed(s, o) <= SETTLE_EST

    def _elevated(self, o) -> bool:
        return o.z > self.c.ground_z + o.size + 1.0

    def _needs_withdraw(self, s: ObservableState, o, nxt) -> bool:
        """Hand-over gate after pair 1 (o = its object, nxt = pair 2's).
        The effector must not be left touching/over o: within its column
        (+ WITHDRAW_CLEAR) AND, for a ground object, less than SAFE_GAP
        above its top (sub-teachers traverse at hover_z, 3 u above a
        ground object's top); an ELEVATED object (on the pedestal, top
        20 u = hover_z) needs horizontal clearance. Skipped while the
        effector is engaged with pair 2's object (descend/push/grab
        positions lie within size + r + ENGAGE_RANGE of it) — otherwise
        a pair-2 move near o would flip-flop with the withdrawal."""
        r = self.c.effector_radius
        if abs(s.effector_x - nxt.x) < nxt.size + r + ENGAGE_RANGE:
            return False
        if abs(s.effector_x - o.x) >= o.size + r + WITHDRAW_CLEAR:
            return False
        if self._elevated(o):
            return True
        return s.effector_z - r < o.z + o.size + SAFE_GAP

    # -- motion helpers ----------------------------------------------------

    def _emit(self, dx_u: float, dz_u: float) -> np.ndarray:
        c = self.c
        a = np.array([dx_u / c.max_step, dz_u / c.max_step, 0.0],
                     dtype=np.float32)
        a[0] = float(np.clip(a[0], -1.0, 1.0))
        a[1] = float(np.clip(a[1], -1.0, 1.0))
        n = float(np.hypot(a[0], a[1]))
        if 0.0 < n < MIN_CMD:
            a[0] *= MIN_CMD / n
            a[1] *= MIN_CMD / n
        return a

    def _withdraw(self, s: ObservableState, o, toward_x: float):
        """Ground object: rise straight up (vertical motion never hits
        anything) to SAFE_GAP above its top. Elevated object: rise above
        every object top, then traverse until horizontally clear —
        toward toward_x when over its column, else away on the side the
        effector is on."""
        c = self.c
        r = c.effector_radius
        x_e, z_e = s.effector_x, s.effector_z
        if not self._elevated(o):
            return self._emit(0.0, c.max_step)
        safe_z = max(p.z + p.size for p in s.objects) + r + SAFE_GAP
        if z_e < safe_z - 0.5:
            return self._emit(0.0, c.max_step)
        d = o.size + r + WITHDRAW_CLEAR + 1.0
        rel = x_e - o.x
        if abs(rel) < o.size + r:
            side = 1.0 if toward_x >= o.x else -1.0
        else:
            side = 1.0 if rel > 0.0 else -1.0
        if not (c.eff_x_lo <= o.x + side * d <= c.eff_x_hi):
            side = -side
        tx = float(np.clip(o.x + side * d, c.eff_x_lo, c.eff_x_hi))
        return self._emit(float(np.clip(tx - x_e, -c.max_step, c.max_step)),
                          0.0)

    # -- policy ------------------------------------------------------------

    def act(self, s: ObservableState) -> tuple:
        if len(s.goals) != 2:
            raise RuntimeError(f"auto4x2 needs 2 goals, got {len(s.goals)}")
        for k, g in enumerate(s.goals):
            if g.target_color_idx != self.target_colors[k]:
                raise RuntimeError("observed goals disagree with the "
                                   "teacher's instruction order")
        objs = [self._obj(s, g.target_color_idx) for g in s.goals]
        k = self._held(s, objs)
        if k is None:
            done = [self._done(s, j, objs[j], objs[1 - j]) for j in (0, 1)]
            if done[0] and done[1]:
                # both done: rise straight up (never hits anything;
                # anti-idle) while the conjunctive hold runs
                return self._emit(0.0, 1.0), PHASE_RETREAT, STAGE_NONE
            k = 0 if not done[0] else 1
            # hand-over gate, both directions: before serving pair k,
            # withdraw from the OTHER pair's object (pair 1 -> pair 2;
            # and pair 2 -> a re-opened pair 1, e.g. right after a
            # pedestal release, while that object is still settling)
            j = 1 - k
            if self._needs_withdraw(s, objs[j], objs[k]):
                return self._withdraw(s, objs[j], objs[k].x), \
                    PHASE_RETREAT, j
        sub = dataclasses.replace(s, goals=(s.goals[k],))
        teacher = self.subs[k]
        if self.methods[k] == "push" and (
                s.latched >= 0.5
                or self._push_blocked(s, k, objs[k], objs[1 - k])):
            # obstructed correction (outside tol) -> carry it instead;
            # a held push-pair object is mid-carry: finish the carry
            teacher = self.carry
        out = teacher.act(sub)
        return out[0], out[1], k
