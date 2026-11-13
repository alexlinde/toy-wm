"""Episode schema, SCHEMA_VERSION = 1 (design §5).

One compressed .npz per episode, named by content-hash prefix. priv_state
is EVAL-ONLY: never a policy input on any rung. created_at is excluded
from hashing. Reader refuses any other schema version; writer refuses
missing meta fields.
"""

import hashlib
import json
import os

import numpy as np

SCHEMA_VERSION = 2   # v2 (R2): adds the per-step `stage` array

ARRAY_ORDER = ("obs", "proprio", "actions", "phase", "stage", "priv_state")
# Optional extra array (burst-perturbed collections): the EXECUTED actions.
# Present only when a perturbation was applied; training ignores it.
OPTIONAL_ARRAYS = ("exec_actions",)
ARRAY_ORDER_V1 = ("obs", "proprio", "actions", "phase", "priv_state")

REQUIRED_META = (
    "schema_version", "world_version", "constants_hash", "code_git_sha",
    "versions", "task_family", "scene", "scene_hash", "band", "policy_id",
    "action_noise", "seed_path", "T", "termination", "success", "t_success",
    "final_dist", "initial_dist", "progress", "t_stage1", "created_at",
)
HASH_EXCLUDED = ("created_at", "content_hash")


def content_hash(arrays: dict, meta: dict) -> str:
    order = ARRAY_ORDER if meta["schema_version"] == 2 else ARRAY_ORDER_V1
    h = hashlib.sha256(b"toy-wm-episode-v%d" % meta["schema_version"])
    for k in order:
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    for k in OPTIONAL_ARRAYS:
        if k in arrays:
            a = np.ascontiguousarray(arrays[k])
            h.update(k.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    hashable = {k: v for k, v in meta.items() if k not in HASH_EXCLUDED}
    h.update(json.dumps(hashable, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def write_episode(out_dir: str, arrays: dict, meta: dict) -> tuple:
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    for k in ARRAY_ORDER:
        if k not in arrays:
            raise KeyError(f"missing array {k!r}")
    for k in REQUIRED_META:
        if k not in meta:
            raise KeyError(f"missing meta field {k!r}")
    ch = content_hash(arrays, meta)
    meta = dict(meta)
    meta["content_hash"] = ch
    ep_id = ch[:16]
    path = os.path.join(out_dir, f"{ep_id}.npz")
    np.savez_compressed(
        path,
        meta=np.array(json.dumps(meta, sort_keys=True)),
        **{k: arrays[k] for k in ARRAY_ORDER + OPTIONAL_ARRAYS
           if k in arrays},
    )
    return ep_id, path


def read_episode(path: str) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta["schema_version"] not in (1, 2):
            raise ValueError(
                f"{path}: unknown schema_version {meta['schema_version']}"
            )
        order = ARRAY_ORDER if meta["schema_version"] == 2 else ARRAY_ORDER_V1
        arrays = {k: z[k] for k in order}
        for k in OPTIONAL_ARRAYS:
            if k in z.files:
                arrays[k] = z[k]
    return arrays, meta
