"""World-model state layout and labels (R9 design §3; pinned there).

The read-out predicts STATE_DIM = 11 numbers per frame:
  [0:8]  per object colour id c (0..3): (xn, zn) of that colour's object,
         at [2c, 2c + 1]; masked out when the scene has no such object;
  [8:11] effector xn, zn and latched (diagnostic; no bar).
Positions are normalised like the policy's (v / 32 - 1).

Labels are read from the stored `priv_state` LABEL SIDE ONLY: object x and
z of a frame are quantities that single frame shows (SPEC §9; R9 design
§9 item 2, signed 2026-11-17). priv_state never enters a model input.
The effector entries come from proprioception, which is a model input.

CHUNK control steps are the unit of the public forecast (`predict`); training
unrolls UNROLL chunks. How many predictor applications make a chunk depends on
the variant (toy_wm/wm/model.py: 1 for the jump variants, 8 for the step ones).
"""
import numpy as np

from toy_wm.train.dataset import _colour_ids
from toy_wm.world.scenes4 import N_OBJ_COLORS

CHUNK = 8                         # control steps per predictor application
UNROLL = 4                        # applications unrolled in training
STATE_OBJ = 2 * N_OBJ_COLORS      # 8
STATE_DIM = STATE_OBJ + 3         # 11
POS_SCALE = 32.0                  # world units per normalised unit


def norm_pos(v):
    """World units -> normalised position (v / 32 - 1)."""
    return v / POS_SCALE - 1.0


def denorm_pos(vn):
    """Normalised position -> world units."""
    return (vn + 1.0) * POS_SCALE


def object_xz_frames(arrays: dict, n_obj: int, n_rows: int) -> np.ndarray:
    """float32 [n_rows, n_obj, 2]: object i's (x, z) in world units at
    frame t, from the stored `priv_state` (layout [eff_x, eff_z] then per
    body [x, z, angle, vx, vz]; body i is scene["objects"][i]). LABEL AND
    EVALUATION SIDE ONLY. Raises if priv_state is missing, has the wrong
    width or fewer than n_rows rows."""
    if "priv_state" not in arrays:
        raise ValueError("object_xz_frames: episode has no priv_state")
    ps = np.asarray(arrays["priv_state"])
    if ps.ndim != 2 or ps.shape[1] != 2 + 5 * n_obj:
        raise ValueError(f"object_xz_frames: priv_state shape {ps.shape}, "
                         f"expected [rows, {2 + 5 * n_obj}]")
    if ps.shape[0] < n_rows:
        raise ValueError(f"object_xz_frames: priv_state has {ps.shape[0]} "
                         f"rows, need {n_rows}")
    body = ps[:n_rows, 2:].reshape(n_rows, n_obj, 5)
    return body[:, :, 0:2].astype(np.float32)


def object_v_frames(arrays: dict, n_obj: int, n_rows: int) -> np.ndarray:
    """float32 [n_rows, n_obj, 2]: object i's (vx, vz) in u/s. EVALUATION
    ONLY (the constant-velocity floor of design §6 A-iv); never a label
    and never an input."""
    if "priv_state" not in arrays:
        raise ValueError("object_v_frames: episode has no priv_state")
    ps = np.asarray(arrays["priv_state"])
    if ps.ndim != 2 or ps.shape[1] != 2 + 5 * n_obj or ps.shape[0] < n_rows:
        raise ValueError(f"object_v_frames: priv_state shape {ps.shape}, "
                         f"need [>= {n_rows}, {2 + 5 * n_obj}]")
    body = ps[:n_rows, 2:].reshape(n_rows, n_obj, 5)
    return body[:, :, 3:5].astype(np.float32)


def state_targets(sc: dict, obj_xz: np.ndarray, proprio: np.ndarray) -> tuple:
    """(target float32 [R, STATE_DIM], mask float32 [R, STATE_DIM]) for R
    frames of one episode. obj_xz: [R, n_obj, 2] world units (from
    object_xz_frames); proprio: [R, 4] raw (eff_x, eff_z, grip_prev,
    latched). Object entries sit at their colour id's slot; colours absent
    from the scene are zero with mask 0."""
    oc, _ = _colour_ids(sc, "state_targets")
    obj_xz = np.asarray(obj_xz, dtype=np.float32)
    proprio = np.asarray(proprio, dtype=np.float32)
    if obj_xz.ndim != 3 or obj_xz.shape[1:] != (len(oc), 2):
        raise ValueError(f"state_targets: obj_xz shape {obj_xz.shape}, "
                         f"expected [R, {len(oc)}, 2]")
    if proprio.ndim != 2 or proprio.shape != (obj_xz.shape[0], 4):
        raise ValueError(f"state_targets: proprio shape {proprio.shape}, "
                         f"expected [{obj_xz.shape[0]}, 4]")
    rows = obj_xz.shape[0]
    tgt = np.zeros((rows, STATE_DIM), dtype=np.float32)
    mask = np.zeros((rows, STATE_DIM), dtype=np.float32)
    for i, c in enumerate(oc):
        tgt[:, 2 * c:2 * c + 2] = norm_pos(obj_xz[:, i, :])
        mask[:, 2 * c:2 * c + 2] = 1.0
    tgt[:, STATE_OBJ] = norm_pos(proprio[:, 0])
    tgt[:, STATE_OBJ + 1] = norm_pos(proprio[:, 1])
    tgt[:, STATE_OBJ + 2] = proprio[:, 3]
    mask[:, STATE_OBJ:] = 1.0
    return tgt, mask


def ped_targets(sc: dict, rows: int) -> np.ndarray:
    """float32 [rows]: the pedestal's x, normalised, for each frame of an
    episode (the `slots` variant's pedestal label, R9 amendment #28; the
    pedestal is drawn in every frame and never moves). Every scene of
    world v5 has one; a scene without `ped_x` refuses."""
    ped = sc.get("ped_x")
    if ped is None:
        raise ValueError(f"ped_targets: scene {sc.get('scene_id')!r} has no "
                         f"pedestal (ped_x); the world-model labels need one")
    return np.full(rows, norm_pos(float(ped)), dtype=np.float32)
