"""R6 FEASIBILITY WITNESSES (design §5) — TEST FIXTURE ONLY.

Scripted crane-style waypoint controllers for TF1/TF2. They exist to
prove the success predicates are satisfiable in the real engine under the
real tracker. They are NOT teachers, produce no data, and must never be
imported by any module under toy_wm/ or scripts/ (AST-enforced by
tests/test_scenes6.py). Written as act(ObservableState) so they run in
the real rollout() path.

Method: top-latch carry. Hover above the object at CARRY_Z, descend onto
its top (sep ~0.1 <= latch_gap), grip, rise, translate, descend until the
object is 0.3 above the goal surface, release, retreat.
"""

import numpy as np

CARRY_Z = 36.0      # carried-object bottom clears pedestal+stacked block
ALIGN = 0.05


class CraneWitness:
    def __init__(self, c, kind: str):
        self.c = c
        self.kind = kind

    def _go(self, s, tx, tz, grip):
        c = self.c
        dx = float(np.clip((tx - s.effector_x) / c.max_step, -1.0, 1.0))
        dz = float(np.clip((tz - s.effector_z) / c.max_step, -1.0, 1.0))
        return np.array([dx, dz, grip], dtype=np.float32)

    def _goal_list(self, s):
        """[(obj_idx, goal_x, surface_top)] in the order to serve them."""
        c = self.c
        if self.kind == "tf1":
            out = []
            for g in s.goals:
                top = c.ground_z + (c.ped_height if g.goal_x == s.ped_x
                                    else 0.0)
                out.append((g.target_color_idx, g.goal_x, top))
            return out
        # tf2: move block 0 onto block 1
        b = s.objects[1]
        return [(0, b.x, b.z + b.size)]

    def _done(self, s, idx, gx, top):
        o = s.objects[idx]
        return abs(o.x - gx) <= 1.0 and o.z - (top + o.size) <= 0.6 \
            and not self._held(s, o)

    def _held(self, s, o):
        """Is `o` the object in the gripper? (latched and riding on the
        effector at the latch offset)"""
        return s.latched > 0.5 and abs(o.x - s.effector_x) <= 0.5 \
            and abs((s.effector_z - o.z) - (o.size + self.c.effector_radius)) \
            <= 0.5

    def act(self, s):
        c = self.c
        goals = self._goal_list(s)
        todo = [g for g in goals if not self._done(s, *g)]
        if not todo:
            return self._go(s, s.effector_x, CARRY_Z, 0.0), 0
        idx, gx, top = todo[0]
        o = s.objects[idx]
        ex, ez = s.effector_x, s.effector_z
        hang = o.size + c.effector_radius          # effector-object offset
        if not self._held(s, o):
            # pick: hover, align, descend onto the top, grip
            if abs(ex - o.x) > ALIGN:
                if ez < CARRY_Z - 0.5:
                    return self._go(s, ex, CARRY_Z, 0.0), 0
                return self._go(s, o.x, CARRY_Z, 0.0), 0
            land_z = o.z + hang + 0.1
            if ez - land_z <= 0.05:
                return self._go(s, ex, land_z, 1.0), 1
            return self._go(s, o.x, land_z, 0.0), 1
        # carry
        if abs(o.x - gx) > ALIGN:
            if ez < CARRY_Z - 0.5 and abs(o.x - gx) > 0.5:
                return self._go(s, ex, CARRY_Z, 1.0), 2
            return self._go(s, ex + (gx - o.x), CARRY_Z if
                            abs(o.x - gx) > 0.5 else ez, 1.0), 2
        want_z = top + o.size + 0.3
        if o.z - want_z > 0.05:
            return self._go(s, ex, ez - (o.z - want_z), 1.0), 3
        return self._go(s, ex, ez, 0.0), 3         # release
