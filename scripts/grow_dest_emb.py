"""Grow a policy checkpoint's destination embedding by one row (R9 design
#44): 5 destinations + NULL (6 rows) -> 6 destinations + NULL (7 rows).
Rows 0-4 are copied, the new row 5 (DEST_OBJ, "on the other object") is a
copy of row 4 (the pedestal's), the NULL row moves from 5 to 6. Applied to
the model state AND the EMA shadow. The checkpoint carries no optimizer
state, so nothing else is keyed by the table. The output records
`grown_from` (file name, sha256 of the input file, step, rows)."""

import argparse
import hashlib
import os
import sys

import torch

from toy_wm.train.dataset import N_DEST_IDS
from toy_wm.world.scenes4 import DEST_OBJ, DEST_PED

OLD_ROWS = 6
OLD_NULL = OLD_ROWS - 1


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def grow_table(w: torch.Tensor) -> torch.Tensor:
    if w.dim() != 2 or w.shape[0] != OLD_ROWS:
        raise ValueError(f"destination table must have exactly {OLD_ROWS} "
                         f"rows, got shape {tuple(w.shape)}")
    if N_DEST_IDS != OLD_ROWS + 1 or DEST_OBJ != OLD_NULL \
            or DEST_PED != OLD_NULL - 1:
        raise ValueError("this tree's destination ids are not the 6 -> 7 "
                         "layout this script grows to")
    out = torch.empty((OLD_ROWS + 1, w.shape[1]), dtype=w.dtype)
    out[:OLD_NULL] = w[:OLD_NULL]
    out[DEST_OBJ] = w[DEST_PED]
    out[OLD_NULL + 1] = w[OLD_NULL]
    return out


def _find_key(state: dict) -> str:
    keys = [k for k in state if k.endswith("dest_emb.weight")]
    if len(keys) != 1:
        raise ValueError(f"expected one dest_emb.weight, found {keys}")
    return keys[0]


def grow_checkpoint(ckpt: dict, src_name: str, src_sha: str) -> dict:
    if "grown_from" in ckpt:
        raise ValueError("checkpoint was already grown")
    out = dict(ckpt)
    for sk in ("model_state", "ema_state"):
        if ckpt.get(sk) is None:
            raise ValueError(f"checkpoint has no {sk}")
        state = dict(ckpt[sk])
        k = _find_key(state)
        state[k] = grow_table(state[k].detach().cpu())
        out[sk] = state
    out["grown_from"] = {"file": src_name, "sha256": src_sha,
                         "step": ckpt["step"], "rows_before": OLD_ROWS,
                         "rows_after": OLD_ROWS + 1,
                         "new_row": "copy of the pedestal row (4)"}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="src", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ckpt = torch.load(a.src, map_location="cpu", weights_only=False)
    out = grow_checkpoint(ckpt, os.path.abspath(a.src), sha256_file(a.src))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)
    print(f"{a.src} -> {a.out}  sha256 {sha256_file(a.out)}")


if __name__ == "__main__":
    sys.exit(main())
