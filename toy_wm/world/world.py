"""The w-mini v2 world: owned bit-exact engine + observability contract
(R0 design §1/§4; engine swap per R3 design §1 — pymunk removed)."""

from dataclasses import dataclass

import numpy as np

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.engine import Engine
from toy_wm.world.raster import downsample_to_obs, draw_scene_256
from toy_wm.world.scenes import object_half_width, rest_z


# ---------------------------------------------------------------- observability

@dataclass(frozen=True)
class ObsObject:
    index: int
    shape: str
    color_idx: int
    x: float
    z: float
    size: float           # half-width (radius / half-extent)
    angle_obs: float      # v2: block rotation frozen -> always 0.0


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
    `goals`: one ObsGoal per rendered marker; single-goal scenes carry a
    1-tuple.
    """
    effector_x: float
    effector_z: float
    grip_cmd_prev: float
    latched: float
    objects: tuple        # tuple[ObsObject, ...]
    goals: tuple          # tuple[ObsGoal, ...]
    ped_x: object         # float | None — pedestal center (world v3
    # amendment: a 12x12 u gray static is trivially pixel-recoverable;
    # teachers need it to clamp descend points out of its shadow)
    prev: object          # ObservableState | None


# Pinned allowlist for the §4 test.
OBSERVABLE_STATE_FIELDS = (
    "effector_x", "effector_z", "grip_cmd_prev", "latched", "objects",
    "goals", "ped_x", "prev",
)
OBS_OBJECT_FIELDS = ("index", "shape", "color_idx", "x", "z", "size",
                     "angle_obs")


# ------------------------------------------------------------------------ world

class World:
    def __init__(self, scene, c: PhysicsConstants):
        self.c = c
        self.scene = scene
        self.grip_cmd_prev = 0.0
        self._prev_snapshot = None
        specs = []
        for spec in scene.objects:
            half = object_half_width(spec.shape, c)
            mass = c.ball_mass if spec.shape == "ball" else c.block_mass
            z0 = rest_z(spec.shape, c)
            # R7 amendment #12 near-miss spawn rule: a body whose x0 lies
            # over the pedestal footprint starts on its top. No-op for every
            # committed suite (pinned by tests/test_scenes4_recovery.py).
            ped_x = getattr(scene, "ped_x", None)
            if ped_x is not None and abs(spec.x0 - ped_x) < c.ped_half_w + half:
                z0 += c.ped_height
            specs.append((spec.shape, half, mass, spec.x0, z0))
        self.engine = Engine(c, specs, scene.eff_x0, scene.eff_z0,
                             getattr(scene, "ped_x", None))

    @property
    def latched_idx(self):
        return self.engine.latched_idx

    def _separation(self, i: int) -> float:
        return self.engine.separation(i)

    # -- stepping ------------------------------------------------------------

    def step(self, action: np.ndarray) -> None:
        """One control step: action = (dx, dz, grip) with dx,dz in [-1,1]."""
        c = self.c
        self._prev_snapshot = self._snapshot(None)
        dx = float(np.clip(action[0], -1.0, 1.0)) * c.max_step
        dz = float(np.clip(action[1], -1.0, 1.0)) * c.max_step
        grip = bool(action[2] > 0.5)
        self.engine.control_step(dx, dz, grip)
        self.grip_cmd_prev = 1.0 if grip else 0.0

    # -- observation ---------------------------------------------------------

    def _snapshot(self, prev) -> ObservableState:
        from toy_wm.world.scenes2 import goals_of
        objs = []
        for i, spec in enumerate(self.scene.objects):
            b = self.engine.bodies[i]
            objs.append(ObsObject(
                index=i, shape=spec.shape, color_idx=spec.color_idx,
                x=b.x, z=b.z, size=object_half_width(spec.shape, self.c),
                angle_obs=0.0,
            ))
        goals = []
        # R6 TF2 has no goal cue: its pseudo-goal is rollout-diagnostic only.
        for tidx, gx in (goals_of(self.scene)
                         if getattr(self.scene, "obs_goals", True) else ()):
            t = self.scene.objects[tidx]
            goals.append(ObsGoal(goal_x=gx, target_color_idx=t.color_idx,
                                 marker_shape=t.shape))
        return ObservableState(
            effector_x=self.engine.eff_x,
            effector_z=self.engine.eff_z,
            grip_cmd_prev=self.grip_cmd_prev,
            latched=1.0 if self.engine.latched_idx is not None else 0.0,
            objects=tuple(objs),
            goals=tuple(goals),
            ped_x=getattr(self.scene, "ped_x", None),
            prev=prev,
        )

    def observable_state(self) -> ObservableState:
        return self._snapshot(self._prev_snapshot)

    def proprio(self) -> np.ndarray:
        return np.array([
            self.engine.eff_x, self.engine.eff_z, self.grip_cmd_prev,
            1.0 if self.engine.latched_idx is not None else 0.0,
        ], dtype=np.float32)

    def priv_state(self) -> np.ndarray:
        """EVAL-ONLY privileged state: never a policy input on any rung.
        Layout unchanged from v1 (angle slot is 0.0 — rotation frozen)."""
        out = [self.engine.eff_x, self.engine.eff_z]
        for b in self.engine.bodies:
            out.extend([b.x, b.z, 0.0, b.vx, b.vz])
        return np.array(out, dtype=np.float32)

    def render256(self) -> np.ndarray:
        from toy_wm.world.scenes2 import goals_of
        ped_x = getattr(self.scene, "ped_x", None)
        markers = []
        # Channel-arm scenes (world v3, marker=False) carry NO goal
        # marker — the task is specified only by the channel.
        if getattr(self.scene, "marker", True):
            for tidx, gx in goals_of(self.scene):
                t = self.scene.objects[tidx]
                mz = rest_z(t.shape, self.c)
                if ped_x is not None and gx == ped_x:
                    mz = self.c.ground_z + self.c.ped_height \
                        + object_half_width(t.shape, self.c)
                markers.append({"shape": t.shape, "color_idx": t.color_idx,
                                "x": gx, "z": mz})
        objects = []
        for i, spec in enumerate(self.scene.objects):
            b = self.engine.bodies[i]
            objects.append({"shape": spec.shape, "color_idx": spec.color_idx,
                            "x": b.x, "z": b.z, "angle": 0.0})
        tiles = None
        if hasattr(self.scene, "tile_xa"):
            tiles = [(tx, col) for tx, col in
                     ((getattr(self.scene, "tile_xa", None),
                       self.c.tile_color_a),
                      (getattr(self.scene, "tile_xb", None),
                       self.c.tile_color_b))
                     if tx is not None]
            if not tiles:
                tiles = None
        return draw_scene_256(self.c, (self.engine.eff_x, self.engine.eff_z),
                              self.grip_cmd_prev > 0.5, objects, markers,
                              ped_x, tiles)

    def render_obs(self) -> np.ndarray:
        return downsample_to_obs(self.render256())
