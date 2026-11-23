"""World v2 engine — the owned, bit-exact physics (R3 design §1).

THE CROSS-LANGUAGE CONTRACT: this file is the reference; web/lib/
engine.ts is its line-for-line twin. Rules that make bit-exactness
hold (do not break them without an amendment):
  - doubles only; operations restricted to + - * / sqrt and comparisons
    (all IEEE-754-exact in both Python and JS);
  - NO transcendentals anywhere (derived constants like air_damp_sub
    are pinned as exact decimal literals in constants.py and mirrored
    verbatim in the TS twin);
  - scalar code, fixed iteration order (objects by index; pairs i<j
    ascending; statics before effector before pairs);
  - block rotation is FROZEN (design decision — removes trig and poly
    contacts; blocks are axis-aligned forever).
Golden trajectory fixtures are asserted BIT-EXACT (hex-float compare)
by both test suites.

Model notes:
  - effector: kinematic circle, moves linearly across the control step;
    infinite mass; also clamped against the pedestal (it must not phase
    through visible statics).
  - contacts: positional projection + velocity resolution with
    restitution and Coulomb-style tangential damping; a GLOBAL object
    speed clamp v_max_object is the anti-launch cap (design decision:
    a mistimed descent becomes a shove, never a ballistic launch).
  - ball 'rolling' is modeled as vx retain per ground-contact substep;
    block sliding is Coulomb decel mu_block_ground * g.
"""

from toy_wm.world.constants import PhysicsConstants


class Body:
    def __init__(self, shape: str, half: float, mass: float, x: float,
                 z: float):
        self.shape = shape      # "ball" | "block"
        self.half = half        # radius / half-extent
        self.mass = mass
        self.x = x
        self.z = z
        self.vx = 0.0
        self.vz = 0.0


class Engine:
    """objects: list of (shape, half, mass, x0, z0); ped_x: pedestal
    center x or None."""

    def __init__(self, c: PhysicsConstants, objects: list, eff_x0: float,
                 eff_z0: float, ped_x):
        self.c = c
        self.bodies = [Body(s, h, m, x, z) for (s, h, m, x, z) in objects]
        self.eff_x = eff_x0
        self.eff_z = eff_z0
        self.ped_x = ped_x
        self.latched_idx = None
        self.latch_dx = 0.0
        self.latch_dz = 0.0

    # ---------------------------------------------------------- helpers

    def separation(self, i: int) -> float:
        """Surface separation effector<->body i (negative = overlap)."""
        c = self.c
        b = self.bodies[i]
        if b.shape == "ball":
            dx = self.eff_x - b.x
            dz = self.eff_z - b.z
            d = (dx * dx + dz * dz) ** 0.5
            return d - (c.effector_radius + b.half)
        ax = abs(self.eff_x - b.x) - b.half
        az = abs(self.eff_z - b.z) - b.half
        qx = ax if ax > 0.0 else 0.0
        qz = az if az > 0.0 else 0.0
        outside = (qx * qx + qz * qz) ** 0.5
        inside = ax if ax > az else az
        if inside > 0.0:
            inside = 0.0
        return (outside if outside > 0.0 else inside) - c.effector_radius

    def _ped_top(self) -> float:
        return self.c.ground_z + self.c.ped_height

    # ------------------------------------------------------ control API

    def latch_update(self, grip: bool) -> None:
        if grip and self.latched_idx is None:
            best = -1
            best_sep = self.c.latch_gap
            for i in range(len(self.bodies)):
                sep = self.separation(i)
                if sep <= best_sep:
                    best = i
                    best_sep = sep
            if best >= 0:
                self.latched_idx = best
                self.latch_dx = self.bodies[best].x - self.eff_x
                self.latch_dz = self.bodies[best].z - self.eff_z
        elif not grip and self.latched_idx is not None:
            self.latched_idx = None

    def control_step(self, dx_u: float, dz_u: float, grip: bool) -> None:
        c = self.c
        self.latch_update(grip)
        tx = self.eff_x + dx_u
        if tx < c.eff_x_lo:
            tx = c.eff_x_lo
        if tx > c.eff_x_hi:
            tx = c.eff_x_hi
        tz = self.eff_z + dz_u
        if tz < c.eff_z_lo:
            tz = c.eff_z_lo
        if tz > c.eff_z_hi:
            tz = c.eff_z_hi
        n = c.substeps
        ex_step = (tx - self.eff_x) / n
        ez_step = (tz - self.eff_z) / n
        evx = ex_step / c.dt
        evz = ez_step / c.dt
        for _ in range(n):
            self._substep(ex_step, ez_step, evx, evz)

    # -------------------------------------------------------- internals

    def _substep(self, ex_step: float, ez_step: float, evx: float,
                 evz: float) -> None:
        c = self.c
        self.eff_x = self.eff_x + ex_step
        self.eff_z = self.eff_z + ez_step
        self._effector_vs_pedestal()

        li = self.latched_idx
        for i in range(len(self.bodies)):
            b = self.bodies[i]
            if i == li:
                b.x = self.eff_x + self.latch_dx
                b.z = self.eff_z + self.latch_dz
                b.vx = evx
                b.vz = evz
                continue
            # gravity, damping, integrate
            b.vz = b.vz - c.gravity * c.dt
            b.vx = b.vx * c.air_damp_sub
            b.vz = b.vz * c.air_damp_sub
            b.x = b.x + b.vx * c.dt
            b.z = b.z + b.vz * c.dt
            # statics (fixed order): ground, walls, pedestal
            self._body_vs_ground(b)
            self._body_vs_walls(b)
            if self.ped_x is not None:
                self._body_vs_pedestal(b)
            # effector contact
            self._body_vs_effector(i, evx, evz)
        # object-object pairs, i<j ascending
        nb = len(self.bodies)
        for i in range(nb):
            for j in range(i + 1, nb):
                self._pair(i, j)
        # global anti-launch clamp — HORIZONTAL only (launch damage is
        # horizontal traversal; gravity-driven fall must stay unclamped)
        for i in range(nb):
            b = self.bodies[i]
            vmax = c.v_max_object
            if b.vx > vmax:
                b.vx = vmax
            elif b.vx < -vmax:
                b.vx = -vmax

    def _body_vs_ground(self, b: Body) -> None:
        c = self.c
        rest = c.ground_z + b.half
        if b.z <= rest:
            b.z = rest
            if b.vz < 0.0:
                b.vz = -b.vz * c.restitution
            if b.shape == "ball":
                b.vx = b.vx * c.ball_roll_decay_sub
            else:
                dec = c.mu_block_ground * c.gravity * c.dt
                if b.vx > dec:
                    b.vx = b.vx - dec
                elif b.vx < -dec:
                    b.vx = b.vx + dec
                else:
                    b.vx = 0.0

    def _body_vs_walls(self, b: Body) -> None:
        c = self.c
        lo = c.wall_x_lo + b.half
        hi = c.wall_x_hi - b.half
        if b.x < lo:
            b.x = lo
            if b.vx < 0.0:
                b.vx = -b.vx * c.restitution
        elif b.x > hi:
            b.x = hi
            if b.vx > 0.0:
                b.vx = -b.vx * c.restitution

    def _body_vs_pedestal(self, b: Body) -> None:
        """Pedestal = static AABB. Minimal-axis projection."""
        c = self.c
        px = self.ped_x
        hw = c.ped_half_w + b.half
        top = self._ped_top() + b.half
        dx = b.x - px
        if dx < -hw or dx > hw:
            return
        if b.z >= top:
            # possible landing: only when at/below the inflated top
            if b.z - top < 0.0:
                pass
            return
        if b.z <= c.ground_z + b.half + 0.0:
            # standing on ground beside/inside x-range handled by sides below
            pass
        # penetration depths (positive = overlapping)
        pen_x = hw - (dx if dx > 0.0 else -dx)
        pen_top = top - b.z
        if pen_top <= 0.0 or pen_x <= 0.0:
            return
        # top-resolve ONLY when the body arrived from above (its bottom is
        # near/above the surface) — otherwise a side-jammed body pops up
        # onto the pedestal (min-axis artifact)
        from_above = (b.z - b.half) >= (self._ped_top() - 1.0)
        if from_above and pen_top < pen_x:
            # resolve upward onto the top surface
            b.z = top
            if b.vz < 0.0:
                b.vz = -b.vz * c.restitution
            if b.shape == "ball":
                b.vx = b.vx * c.ball_roll_decay_sub
            else:
                dec = c.mu_block_ground * c.gravity * c.dt
                if b.vx > dec:
                    b.vx = b.vx - dec
                elif b.vx < -dec:
                    b.vx = b.vx + dec
                else:
                    b.vx = 0.0
        else:
            # resolve sideways off the pedestal wall
            if dx > 0.0:
                b.x = px + hw
                if b.vx < 0.0:
                    b.vx = -b.vx * c.restitution
            else:
                b.x = px - hw
                if b.vx > 0.0:
                    b.vx = -b.vx * c.restitution

    def _effector_vs_pedestal(self) -> None:
        """Kinematic effector must not phase through the pedestal:
        minimal-axis push-out of the effector position."""
        c = self.c
        if self.ped_x is None:
            return
        hw = c.ped_half_w + c.effector_radius
        top = self._ped_top() + c.effector_radius
        dx = self.eff_x - self.ped_x
        adx = dx if dx > 0.0 else -dx
        if adx >= hw or self.eff_z >= top:
            return
        pen_x = hw - adx
        pen_top = top - self.eff_z
        from_above = (self.eff_z - c.effector_radius) >= (self._ped_top() - 1.0)
        if from_above and pen_top < pen_x:
            self.eff_z = top
        elif dx > 0.0:
            self.eff_x = self.ped_x + hw
        else:
            self.eff_x = self.ped_x - hw

    def _body_vs_effector(self, i: int, evx: float, evz: float) -> None:
        """Effector = infinite-mass kinematic: full positional push-out of
        the body; body velocity matched to effector along the normal."""
        c = self.c
        b = self.bodies[i]
        sep = self.separation(i)
        if sep >= 0.0:
            return
        # contact normal from effector toward body
        if b.shape == "ball":
            nx = b.x - self.eff_x
            nz = b.z - self.eff_z
        else:
            # nearest-feature normal for AABB: use clamped-point direction
            cx = self.eff_x
            if cx < b.x - b.half:
                cx = b.x - b.half
            if cx > b.x + b.half:
                cx = b.x + b.half
            cz = self.eff_z
            if cz < b.z - b.half:
                cz = b.z - b.half
            if cz > b.z + b.half:
                cz = b.z + b.half
            nx = b.x - cx
            nz = b.z - cz
            if nx == 0.0 and nz == 0.0:
                nx = b.x - self.eff_x
                nz = b.z - self.eff_z
        nlen = (nx * nx + nz * nz) ** 0.5
        if nlen == 0.0:
            nx = 1.0
            nz = 0.0
            nlen = 1.0
        nx = nx / nlen
        nz = nz / nlen
        # positional push-out
        b.x = b.x - nx * sep
        b.z = b.z - nz * sep
        if b.z < c.ground_z + b.half:
            b.z = c.ground_z + b.half
        # velocity: match effector along the normal when approaching
        evn = evx * nx + evz * nz
        bvn = b.vx * nx + b.vz * nz
        if evn > bvn:
            dvn = evn - bvn
            b.vx = b.vx + dvn * nx
            b.vz = b.vz + dvn * nz

    @staticmethod
    def _ball_over_block(a: Body, b: Body) -> bool:
        """Mixed pair with the ball's centre at or above the block's top
        face (world v6)."""
        ball, blk = (a, b) if a.shape == "ball" else (b, a)
        return ball.z >= blk.z + blk.half

    def _pair(self, i: int, j: int) -> None:
        """Dynamic-dynamic contact: mass-weighted positional split +
        inelastic normal impulse + tangential damping."""
        c = self.c
        a = self.bodies[i]
        b = self.bodies[j]
        # AABB-AABB via axis overlap; a ball over a block's top face meets
        # the face (v6); every other mixed or ball-ball pair as two circles
        if a.shape == "block" and b.shape == "block":
            ox = (a.half + b.half) - abs(b.x - a.x)
            oz = (a.half + b.half) - abs(b.z - a.z)
            if ox <= 0.0 or oz <= 0.0:
                return
            if ox < oz:
                nx = 1.0 if b.x > a.x else -1.0
                nz = 0.0
                pen = ox
            else:
                nx = 0.0
                nz = 1.0 if b.z > a.z else -1.0
                pen = oz
        elif a.shape != b.shape and self._ball_over_block(a, b):
            # world v6 (R9 design #44): a ball whose centre is at or above
            # a block's top face meets that face (and its corners), so a
            # block has a flat top. Closest point of the face to the
            # ball's centre; normal from it to the centre.
            ball, blk = (a, b) if a.shape == "ball" else (b, a)
            lo = blk.x - blk.half
            hi = blk.x + blk.half
            cx = ball.x
            if cx < lo:
                cx = lo
            elif cx > hi:
                cx = hi
            fx = ball.x - cx
            fz = ball.z - (blk.z + blk.half)
            d = (fx * fx + fz * fz) ** 0.5
            if d >= ball.half:
                return
            if d == 0.0:
                fx = 0.0
                fz = 1.0
            else:
                fx = fx / d
                fz = fz / d
            pen = ball.half - d
            # (fx, fz) points block -> ball; the pair normal points a -> b
            if a is blk:
                nx = fx
                nz = fz
            else:
                nx = -fx
                nz = -fz
        else:
            dx = b.x - a.x
            dz = b.z - a.z
            d = (dx * dx + dz * dz) ** 0.5
            rr = a.half + b.half
            if d >= rr:
                return
            if d == 0.0:
                nx = 1.0
                nz = 0.0
            else:
                nx = dx / d
                nz = dz / d
            pen = rr - d
        # mass-weighted positional split
        wa = b.mass / (a.mass + b.mass)
        wb = a.mass / (a.mass + b.mass)
        a.x = a.x - nx * pen * wa
        a.z = a.z - nz * pen * wa
        b.x = b.x + nx * pen * wb
        b.z = b.z + nz * pen * wb
        if a.z < c.ground_z + a.half:
            a.z = c.ground_z + a.half
        if b.z < c.ground_z + b.half:
            b.z = c.ground_z + b.half
        # normal impulse (approaching only)
        rvn = (b.vx - a.vx) * nx + (b.vz - a.vz) * nz
        if rvn < 0.0:
            jn = -(1.0 + c.restitution) * rvn / (1.0 / a.mass + 1.0 / b.mass)
            a.vx = a.vx - jn * nx / a.mass
            a.vz = a.vz - jn * nz / a.mass
            b.vx = b.vx + jn * nx / b.mass
            b.vz = b.vz + jn * nz / b.mass
            # tangential damping (Coulomb-capped by mu_obj_obj * jn)
            tx = -nz
            tz = nx
            rvt = (b.vx - a.vx) * tx + (b.vz - a.vz) * tz
            jt = -rvt / (1.0 / a.mass + 1.0 / b.mass)
            cap = c.mu_obj_obj * jn
            if jt > cap:
                jt = cap
            if jt < -cap:
                jt = -cap
            a.vx = a.vx - jt * tx / a.mass
            a.vz = a.vz - jt * tz / a.mass
            b.vx = b.vx + jt * tx / b.mass
            b.vz = b.vz + jt * tz / b.mass
