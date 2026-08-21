"""The w-mini v1 world: pymunk sim, observability contract, rendering (design §1, §4)."""

from dataclasses import dataclass

import numpy as np
import pymunk

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.raster import downsample_to_obs, draw_scene_256
from toy_wm.world.scenes import SceneSpec, object_half_width, rest_z


# ---------------------------------------------------------------- observability

@dataclass(frozen=True)
class ObsObject:
    index: int
    shape: str
    color_idx: int
    x: float
    z: float
    size: float           # half-width (radius / half-extent)
    angle_obs: float      # angle mod visual symmetry; 0.0 for ball (no angle readable)


@dataclass(frozen=True)
class ObsGoal:
    goal_x: float
    target_color_idx: int
    marker_shape: str


@dataclass(frozen=True)
class ObservableState:
    """The ONLY input a teacher may receive (design §4).

    Every field must be recoverable from (obs_{t-1}, obs_t, proprio_t) by an
    ideal reader. `prev` is the previous control step's snapshot (None at t=0)
    — parity with the student's 2-frame observation cap. Field additions
    require a design amendment arguing pixel-recoverability.
    `goals`: one ObsGoal per rendered marker (R2 amendment — every marker
    is visible in pixels; single-goal scenes carry a 1-tuple).
    """
    effector_x: float
    effector_z: float
    grip_cmd_prev: float
    latched: float
    objects: tuple        # tuple[ObsObject, ...]
    goals: tuple          # tuple[ObsGoal, ...]
    prev: object          # ObservableState | None


# Pinned allowlist for the §4 test.
OBSERVABLE_STATE_FIELDS = (
    "effector_x", "effector_z", "grip_cmd_prev", "latched", "objects",
    "goals", "prev",
)
OBS_OBJECT_FIELDS = ("index", "shape", "color_idx", "x", "z", "size", "angle_obs")


def _angle_obs(shape: str, angle: float) -> float:
    if shape == "ball":
        return 0.0
    return float(angle % (np.pi / 2.0))


# ------------------------------------------------------------------------ world

class World:
    def __init__(self, scene: SceneSpec, c: PhysicsConstants):
        self.c = c
        self.scene = scene
        self.grip_cmd_prev = 0.0
        self.latched_idx = None
        self._latch_joints = []
        self._prev_snapshot = None

        space = pymunk.Space()
        space.gravity = (0.0, -c.gravity)
        space.damping = c.space_damping
        space.iterations = c.solver_iterations
        self.space = space

        static = space.static_body
        rad = 3.0
        statics = [
            # ground: top surface at ground_z
            pymunk.Segment(static, (-20.0, c.ground_z - rad), (84.0, c.ground_z - rad), rad),
            # walls: inner faces at wall_x_lo / wall_x_hi
            pymunk.Segment(static, (c.wall_x_lo - rad, 0.0), (c.wall_x_lo - rad, 90.0), rad),
            pymunk.Segment(static, (c.wall_x_hi + rad, 0.0), (c.wall_x_hi + rad, 90.0), rad),
            # off-screen ceiling
            pymunk.Segment(static, (-20.0, 78.0), (84.0, 78.0), rad),
        ]
        for s in statics:
            s.friction = c.friction_ground
            s.elasticity = c.elasticity
        space.add(*statics)

        self.obj_bodies = []
        self.obj_shapes = []
        for spec in scene.objects:
            if spec.shape == "ball":
                moment = pymunk.moment_for_circle(c.ball_mass, 0.0, c.ball_radius)
                body = pymunk.Body(c.ball_mass, moment)
                shape = pymunk.Circle(body, c.ball_radius)
            else:
                side = 2.0 * c.block_half
                moment = pymunk.moment_for_box(c.block_mass, (side, side))
                body = pymunk.Body(c.block_mass, moment)
                shape = pymunk.Poly.create_box(body, (side, side))
            body.position = (spec.x0, rest_z(spec.shape, c))
            shape.friction = c.friction_object
            shape.elasticity = c.elasticity
            space.add(body, shape)
            self.obj_bodies.append(body)
            self.obj_shapes.append(shape)

        eff = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        eff.position = (scene.eff_x0, scene.eff_z0)
        eff_shape = pymunk.Circle(eff, c.effector_radius)
        eff_shape.friction = c.friction_effector
        eff_shape.elasticity = c.elasticity
        space.add(eff, eff_shape)
        self.eff_body = eff

    # -- geometry helpers ----------------------------------------------------

    def _separation(self, i: int) -> float:
        """Analytic surface separation effector<->object i (negative = overlap)."""
        c = self.c
        ex, ez = self.eff_body.position
        body = self.obj_bodies[i]
        spec = self.scene.objects[i]
        ox, oz = body.position
        if spec.shape == "ball":
            return float(np.hypot(ex - ox, ez - oz)) - (c.effector_radius + c.ball_radius)
        # point-to-rotated-box distance
        a = body.angle
        ca, sa = np.cos(a), np.sin(a)
        dx, dz = ex - ox, ez - oz
        u = dx * ca + dz * sa
        v = -dx * sa + dz * ca
        qu = max(abs(u) - c.block_half, 0.0)
        qv = max(abs(v) - c.block_half, 0.0)
        outside = float(np.hypot(qu, qv))
        inside = min(max(abs(u), abs(v)) - c.block_half, 0.0)
        return (outside if outside > 0.0 else inside) - c.effector_radius

    # -- latch ---------------------------------------------------------------

    def _update_latch(self, grip: bool) -> None:
        if grip and self.latched_idx is None:
            best, best_sep = None, self.c.latch_gap
            for i in range(len(self.obj_bodies)):
                sep = self._separation(i)
                if sep <= best_sep:
                    best, best_sep = i, sep
            if best is not None:
                body = self.obj_bodies[best]
                pj = pymunk.PivotJoint(self.eff_body, body, body.position)
                gj = pymunk.GearJoint(self.eff_body, body, 0.0, 1.0)
                self.space.add(pj, gj)
                self._latch_joints = [pj, gj]
                self.latched_idx = best
        elif not grip and self.latched_idx is not None:
            for j in self._latch_joints:
                self.space.remove(j)
            self._latch_joints = []
            self.latched_idx = None

    # -- stepping ------------------------------------------------------------

    def step(self, action: np.ndarray) -> None:
        """One control step: action = (dx, dz, grip) with dx,dz in [-1,1]."""
        c = self.c
        self._prev_snapshot = self._snapshot(None)
        dx = float(np.clip(action[0], -1.0, 1.0)) * c.max_step
        dz = float(np.clip(action[1], -1.0, 1.0)) * c.max_step
        grip = bool(action[2] > 0.5)

        self._update_latch(grip)

        px, pz = self.eff_body.position
        tx = float(np.clip(px + dx, c.eff_x_lo, c.eff_x_hi))
        tz = float(np.clip(pz + dz, c.eff_z_lo, c.eff_z_hi))
        ctrl_dt = c.control_dt()
        self.eff_body.velocity = ((tx - px) / ctrl_dt, (tz - pz) / ctrl_dt)
        for _ in range(c.substeps):
            self.space.step(c.dt)
            for i, spec in enumerate(self.scene.objects):
                if spec.shape == "ball":
                    self.obj_bodies[i].angular_velocity *= c.ball_angular_damping
        self.eff_body.velocity = (0.0, 0.0)
        self.grip_cmd_prev = 1.0 if grip else 0.0

    # -- observation ---------------------------------------------------------

    def _snapshot(self, prev) -> ObservableState:
        objs = []
        for i, spec in enumerate(self.scene.objects):
            body = self.obj_bodies[i]
            objs.append(ObsObject(
                index=i, shape=spec.shape, color_idx=spec.color_idx,
                x=float(body.position.x), z=float(body.position.y),
                size=object_half_width(spec.shape, self.c),
                angle_obs=_angle_obs(spec.shape, float(body.angle)),
            ))
        from toy_wm.world.scenes2 import goals_of
        goals = []
        for tidx, gx in goals_of(self.scene):
            t = self.scene.objects[tidx]
            goals.append(ObsGoal(goal_x=gx, target_color_idx=t.color_idx,
                                 marker_shape=t.shape))
        return ObservableState(
            effector_x=float(self.eff_body.position.x),
            effector_z=float(self.eff_body.position.y),
            grip_cmd_prev=self.grip_cmd_prev,
            latched=1.0 if self.latched_idx is not None else 0.0,
            objects=tuple(objs),
            goals=tuple(goals),
            prev=prev,
        )

    def observable_state(self) -> ObservableState:
        return self._snapshot(self._prev_snapshot)

    def proprio(self) -> np.ndarray:
        return np.array([
            float(self.eff_body.position.x), float(self.eff_body.position.y),
            self.grip_cmd_prev, 1.0 if self.latched_idx is not None else 0.0,
        ], dtype=np.float32)

    def priv_state(self) -> np.ndarray:
        """EVAL-ONLY privileged state: never a policy input on any rung."""
        out = [float(self.eff_body.position.x), float(self.eff_body.position.y)]
        for body in self.obj_bodies:
            out.extend([float(body.position.x), float(body.position.y),
                        float(body.angle),
                        float(body.velocity.x), float(body.velocity.y)])
        return np.array(out, dtype=np.float32)

    def render256(self) -> np.ndarray:
        from toy_wm.world.scenes2 import goals_of
        markers = []
        for tidx, gx in goals_of(self.scene):
            t = self.scene.objects[tidx]
            markers.append({"shape": t.shape, "color_idx": t.color_idx,
                            "x": gx, "z": rest_z(t.shape, self.c)})
        objects = []
        for i, spec in enumerate(self.scene.objects):
            body = self.obj_bodies[i]
            objects.append({"shape": spec.shape, "color_idx": spec.color_idx,
                            "x": float(body.position.x), "z": float(body.position.y),
                            "angle": float(body.angle)})
        return draw_scene_256(self.c, tuple(self.eff_body.position),
                              self.grip_cmd_prev > 0.5, objects, markers)

    def render_obs(self) -> np.ndarray:
        return downsample_to_obs(self.render256())
