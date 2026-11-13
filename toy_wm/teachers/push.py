"""push_v1 — the R1 demo teacher (design §7).

A pure function of ObservableState. Phases are DERIVED from current
observable geometry each step (memoryless): overshoot recovery falls out
of the side function flipping. The push is a velocity-capped servo into
gentle contact — a full-speed kinematic effector launches balls
ballistically — with a trail branch (2-frame velocity estimate, the
observable kind, design §4) that stops pumping a coasting ball.
Anti-idle by construction: every branch emits motion; RETREAT travels
14 u so it never parks before success-hold completes.

push_v2 (R7b design 2026-11-13): identical control law, but the stop
radius is STOP_FRAC_V2 * tol instead of 0.8 * tol. Finished states at
the tolerance edge are indistinguishable from near-misses at 64 px; v2
parks within 0.33 tol of the goal centre. v1 stays bit-identical.
"""

import numpy as np

from toy_wm.teachers.base import (PHASE_APPROACH, PHASE_DESCEND, PHASE_PUSH,
                                  PHASE_RETREAT, Policy)
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.world import ObservableState

STOP_FRAC_V1 = 0.8     # RETREAT radius / tol_success (push_v1)
STOP_FRAC_V2 = 0.33    # push_v2 (R7b)
APPROACH_CLEAR = 1.0   # u behind the contact line
HOVER_MARGIN = 3.0     # u above tallest object top + effector radius
SLOW_DIST = 6.0        # u: endgame slowdown radius
FAR_DIST = 12.0        # u: full push cap beyond this
PUSH_CAP_FAR = 1.5     # u/ctrl effector advance while adv > FAR_DIST
PUSH_CAP = 0.6         # u/ctrl while SLOW_DIST < adv <= FAR_DIST
TRAIL_GAP = 2.0        # u behind contact while trailing a coasting object
COAST_V = 0.45         # u/ctrl object speed toward goal that triggers trailing
ENGAGE_PEN = 0.3       # u of commanded engagement past the contact line
STALL_PEN = 1.2        # extra engagement when the object train stalls
# (world v3, F4: pushing the target into a parked second object jams —
# 0.3 u of engagement cannot creep a double-friction pair; observable
# v_est ~ 0 while mid-push triggers a deeper press until it moves)
RETREAT_DIST = 14.0    # u behind the object on retreat
DESCEND_SLOW = 6.0     # u: decelerating final descent (teacher v2)
MIN_CMD = 0.10         # normalized: anti-idle floor on emitted motion


class PushTeacher(Policy):
    def __init__(self, c: PhysicsConstants, stop_frac: float):
        self.c = c
        self.stop_frac = stop_frac
        self.version = "push_v1" if stop_frac == STOP_FRAC_V1 else "push_v2"

    def _emit(self, dx_u: float, dz_u: float) -> np.ndarray:
        c = self.c
        a = np.array([dx_u / c.max_step, dz_u / c.max_step, 0.0],
                     dtype=np.float32)
        a[0] = np.clip(a[0], -1.0, 1.0)
        a[1] = np.clip(a[1], -1.0, 1.0)
        n = float(np.hypot(a[0], a[1]))
        if 0.0 < n < MIN_CMD:
            a[0] *= MIN_CMD / n
            a[1] *= MIN_CMD / n
        return a

    def _move(self, s: ObservableState, tx: float, tz: float) -> np.ndarray:
        c = self.c
        tx = float(np.clip(tx, c.eff_x_lo, c.eff_x_hi))
        tz = float(np.clip(tz, c.eff_z_lo, c.eff_z_hi))
        return self._emit(tx - s.effector_x, tz - s.effector_z)

    def _blocked(self, s: ObservableState, x_from: float, x_to: float) -> bool:
        """Any object horizontally inside the traverse span (with clearance)."""
        lo, hi = min(x_from, x_to), max(x_from, x_to)
        return any(lo - 1.0 - o.size <= o.x <= hi + 1.0 + o.size
                   for o in s.objects)

    def act(self, s: ObservableState) -> tuple:
        c = self.c
        target = None
        goal = s.goals[0]
        for o in s.objects:
            if o.color_idx == goal.target_color_idx:
                target = o
                break
        if target is None:
            raise RuntimeError("target color not among observed objects")

        x_o, w_o = target.x, target.size
        z_contact = c.ground_z + w_o
        hover_z = c.ground_z + 2.0 * max(c.ball_radius, c.block_half) \
            + c.effector_radius + HOVER_MARGIN
        err = goal.goal_x - x_o
        adv = abs(err)
        x_e, z_e = s.effector_x, s.effector_z

        # Stalled-within-tolerance (world v3, F4): a jammed object train
        # can bottom out anywhere inside tol — pressing on forever just
        # breaks the settle-hold. Observable: in contact, object still.
        v_now = 0.0
        if s.prev is not None:
            for po in s.prev.objects:
                if po.color_idx == target.color_idx:
                    v_now = x_o - po.x
                    break
        sgn_pre = 1.0 if err > 0 else -1.0
        in_contact = abs(x_e - (x_o - sgn_pre * (w_o + c.effector_radius))) \
            < 1.5 and abs(z_e - (c.ground_z + w_o)) < 1.5
        # Narrowed to the TRUE train-jam (R4.5 §2b(b)): another body in
        # contact ahead of the target on the goal side — the spring-back
        # case where pressing on breaks settle-hold. A free near-miss
        # gets RE-ENGAGED instead (the demonstrated go-back-and-nudge).
        train_jam = any(
            (o.x - x_o) * sgn_pre > 0.0
            and abs(o.x - x_o) < w_o + o.size + 1.0
            for o in s.objects if o.color_idx != target.color_idx)
        stalled_ok = adv <= c.tol_success and in_contact and train_jam \
            and s.prev is not None and v_now * sgn_pre < 0.05

        # RETREAT: object at the goal (or jammed inside tolerance) —
        # back away and let success-hold run.
        if adv <= self.stop_frac * c.tol_success or stalled_ok:
            s_ret = 1.0 if x_e >= x_o else -1.0
            tx = x_o + s_ret * (w_o + c.effector_radius + RETREAT_DIST)
            if z_e < hover_z - 1.0 and self._blocked(s, x_e, tx):
                return self._move(s, x_e, hover_z + 2.0), PHASE_RETREAT
            return self._move(s, tx, hover_z), PHASE_RETREAT

        sgn = 1.0 if err > 0 else -1.0
        contact_dist = w_o + c.effector_radius
        x_a = float(np.clip(x_o - sgn * (contact_dist + APPROACH_CLEAR),
                            c.eff_x_lo, c.eff_x_hi))
        # Pedestal-aware descend point (world v3): a shadowed approach
        # point means the push direction faces AWAY from the pedestal,
        # so clamping to the near edge at worst nudges the object toward
        # the goal during the decelerating descent — benign.
        if s.ped_x is not None:
            shadow = c.ped_half_w + c.effector_radius + 0.5
            if abs(x_a - s.ped_x) < shadow:
                side = 1.0 if x_o >= s.ped_x else -1.0
                x_a = float(np.clip(s.ped_x + side * shadow,
                                    c.eff_x_lo, c.eff_x_hi))
        # Slack must exceed the max PUSH engagement depth past x_a
        # (APPROACH_CLEAR + ENGAGE_PEN + solver penetration), or the first
        # push step flips on_side and the teacher limit-cycles at contact.
        on_side = (x_a - x_e) * sgn >= -2.5

        if not on_side:
            # climb-first if ANY object (not just the target — a parked
            # stage-1 object counts, R2 fix) lies in the traverse span
            if z_e < hover_z - 1.0 and self._blocked(s, x_e, x_a):
                return self._move(s, x_e, hover_z + 2.0), PHASE_APPROACH
            return self._move(s, x_a, hover_z), PHASE_APPROACH

        if (x_a - x_e) * sgn > 6.0:
            # on-side but far behind the approach point: come in HIGH
            # (engaging from afar at contact height plows through anything
            # in the span — R2 fix; benign for R1 single-corridor scenes)
            if z_e < hover_z - 1.0 and self._blocked(s, x_e, x_a):
                return self._move(s, x_e, hover_z + 2.0), PHASE_APPROACH
            return self._move(s, x_a, hover_z), PHASE_APPROACH

        if abs(z_e - z_contact) > 1.2:
            # descend behind the (clamped) approach point — DECELERATING
            # in the final DESCEND_SLOW u (teacher v2, R3 design §2: the
            # R1/R2 wedge-launch class traced to full-speed descents that
            # the student imitates imprecisely; same treatment PUSH has)
            gap = z_e - z_contact
            agap = gap if gap > 0.0 else -gap
            if agap > DESCEND_SLOW:
                return self._move(s, x_a, z_contact), PHASE_DESCEND
            cap = max(0.3, 0.2 * agap)
            dz_u = float(np.clip(z_contact - z_e, -cap, cap))
            dx_u = float(np.clip(x_a - s.effector_x, -1.0, 1.0))
            return self._emit(dx_u, dz_u), PHASE_DESCEND

        # PUSH: velocity-capped servo through gentle contact.
        v_est = 0.0
        if s.prev is not None:
            for po in s.prev.objects:
                if po.color_idx == target.color_idx:
                    v_est = x_o - po.x
                    break
        if v_est * sgn > COAST_V and adv < FAR_DIST:
            # object is coasting toward the goal: trail it, add no energy
            tx = x_o - sgn * (contact_dist + TRAIL_GAP)
            cap = PUSH_CAP_FAR
        else:
            pen = ENGAGE_PEN
            if s.prev is not None \
                    and abs(x_e - (x_o - sgn * contact_dist)) < 1.5:
                # CONTINUOUS stall press (a binary press flaps: deep ->
                # creep -> shallow -> stall): full STALL_PEN at zero
                # creep, fading out by 0.4 u/step of observed motion.
                creep = max(0.0, v_est * sgn)
                pen += STALL_PEN * max(0.0, 1.0 - creep / 0.4)
            tx = x_o - sgn * (contact_dist - pen)
            if adv > FAR_DIST:
                cap = PUSH_CAP_FAR
            elif adv > SLOW_DIST:
                cap = PUSH_CAP
            else:
                cap = min(PUSH_CAP, max(0.15, 0.15 * adv))
        tx = float(np.clip(tx, c.eff_x_lo, c.eff_x_hi))
        dx_u = float(np.clip(tx - x_e, -cap, cap))
        dz_u = z_contact - z_e
        return self._emit(dx_u, dz_u), PHASE_PUSH
