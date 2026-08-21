"""THE physics-and-truth constants module (R0 design §2).

Every physical and truth constant lives here, in one frozen dataclass.
The single canonical instance CONSTANTS is constructed at the bottom of
this file and nowhere else. Values were pinned once by the R0 sweep
(scripts/sweep_physics.py; design amendment #1) and are never
hand-tuned: any change is a design-doc amendment + world_version bump.
"""

import hashlib
import json
from dataclasses import asdict, dataclass

WORLD_VERSION = 1


@dataclass(frozen=True)
class PhysicsConstants:
    # -- simulation --
    gravity: float            # u/s^2, downward (positive number)
    dt: float                 # physics substep, seconds
    substeps: int             # physics substeps per control step
    solver_iterations: int
    space_damping: float      # pymunk space.damping (per-second retain)
    # -- materials --
    friction_ground: float
    friction_object: float
    friction_effector: float
    elasticity: float
    ball_angular_damping: float  # multiplicative per substep (rolling loss)
    # -- bodies --
    effector_radius: float
    ball_radius: float
    block_half: float         # half-extent of square block
    ball_mass: float
    block_mass: float
    # -- effector control --
    max_step: float           # u per control step at |action|=1
    latch_gap: float          # max separation for grip latch, u
    # -- arena --
    arena_size: int           # units == render px (64)
    ground_z: float           # top of ground slab
    wall_x_lo: float          # inner face of left wall
    wall_x_hi: float          # inner face of right wall
    eff_x_lo: float           # effector clamp box
    eff_x_hi: float
    eff_z_lo: float
    eff_z_hi: float
    # -- truth --
    tol_success: float        # |x_target - goal_x| threshold, u
    v_settle: float           # |v_target| threshold, u/s
    hold_steps: int           # consecutive control steps at goal
    t_max: int                # max control steps, single-stage tasks
    t_max_two_stage: int      # max control steps, two-stage tasks (R2 am.)

    def control_dt(self) -> float:
        return self.dt * self.substeps


def constants_hash(c: PhysicsConstants) -> str:
    payload = {"world_version": WORLD_VERSION, **asdict(c)}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


# Pinned by the R0 sweep 2026-08-20 (research/artifacts/r0_sweep.json;
# design amendment #1). Do not edit outside an amendment.
CONSTANTS = PhysicsConstants(
    gravity=120.0,
    dt=1.0 / 120.0,
    substeps=12,
    solver_iterations=20,
    space_damping=0.9,
    friction_ground=0.8,
    friction_object=0.4,
    friction_effector=0.6,
    elasticity=0.05,
    ball_angular_damping=0.95,
    effector_radius=3.0,
    ball_radius=4.0,
    block_half=4.0,
    ball_mass=1.0,
    block_mass=1.4,
    max_step=2.5,
    latch_gap=0.5,
    arena_size=64,
    ground_z=6.0,
    wall_x_lo=2.0,
    wall_x_hi=62.0,
    eff_x_lo=5.5,
    eff_x_hi=58.5,
    eff_z_lo=9.5,
    eff_z_hi=58.0,
    tol_success=3.0,
    v_settle=0.5,
    hold_steps=10,
    t_max=150,
    t_max_two_stage=300,
)

CONSTANTS_HASH = constants_hash(CONSTANTS)
