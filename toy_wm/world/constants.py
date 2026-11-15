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

# v4 (2026-11-14, R8 design §3, v4a): observation 128 px (2 px per unit,
# toy_wm/world/raster.py OBS_PX); physics and truth unchanged.
# v5 (2026-11-15, R8 design amendment #5): finish rule tol_success 3 -> 5
# (= tile_half_w: the object's centre is over the tile); tile palette of
# 4 colours (scenes draw two distinct per scene; object palette of 4 in
# raster.OBJECT_COLORS).
WORLD_VERSION = 5


@dataclass(frozen=True)
class PhysicsConstants:
    # -- simulation (world v2: owned bit-exact engine, R3 design §1) --
    gravity: float            # u/s^2, downward (positive number)
    dt: float                 # physics substep, seconds
    substeps: int             # physics substeps per control step
    # -- engine materials (v2; derived values pinned as exact literals,
    #    mirrored verbatim in web/lib/engine.ts) --
    air_damp_sub: float       # velocity retain per substep (= 0.9^(1/120))
    mu_block_ground: float    # Coulomb coefficient, block on ground
    ball_roll_decay_sub: float  # ball vx retain per ground-contact substep
    mu_obj_obj: float         # object-object tangential coefficient
    restitution: float        # normal bounce (0 = inelastic)
    v_max_object: float       # global object speed clamp (anti-launch cap)
    # -- bodies --
    effector_radius: float
    ball_radius: float
    block_half: float         # half-extent of square block
    ball_mass: float
    block_mass: float
    # -- effector control --
    max_step: float           # u per control step at |action|=1
    latch_gap: float          # max separation for grip latch, u
    # -- pedestal (F3 pick_place static; x is per-scene) --
    ped_half_w: float         # pedestal half-width
    ped_height: float         # pedestal height above ground
    # -- tiles (world v3, R4 design §1: visual-only ground paint;
    #    ZERO physics — the engine never sees them) --
    tile_half_w: float        # tile half-width, u
    tile_colors: tuple        # RGB per tile colour id (world v5): 0 yellow,
    #                           1 magenta, 2 cyan, 3 brown
    # -- arena --
    arena_size: int           # arena side, units (obs px: raster.OBS_PX)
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
# v2 initial values chosen to match measured pymunk-v1 behavior
# (preserving task difficulty); re-pinned by the R3 sweep (amendment).
CONSTANTS = PhysicsConstants(
    gravity=120.0,
    dt=1.0 / 120.0,
    substeps=8,
    air_damp_sub=0.9991223810358414,
    mu_block_ground=0.18,
    ball_roll_decay_sub=0.86,
    mu_obj_obj=0.3,
    restitution=0.0,
    v_max_object=20.0,
    ped_half_w=6.0,
    ped_height=6.0,
    tile_half_w=5.0,
    tile_colors=((230, 200, 60), (200, 70, 200), (40, 220, 230),
                 (140, 90, 30)),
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
    tol_success=5.0,
    v_settle=0.5,
    hold_steps=10,
    t_max=150,
    t_max_two_stage=300,
)

CONSTANTS_HASH = constants_hash(CONSTANTS)
