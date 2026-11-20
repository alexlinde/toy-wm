"""R9 amendment #30 eyes: scenes the chooser arm gained and lost against the plain policy.

usage:
  uv run python research/artifacts/r9n_eyes.py --arm-root runs/r9n/s0/dist_wm1 \
      --ref-root runs/r9n/s0/dist_k1 --out runs/r9n/eyes/s0_dist --n 20 --seed 0 \
      --frames-per-ep 10 --scenes-per-sheet 5

Each root holds the chain's parts (p*/index.json + episodes). The parts are
concatenated; scenes are picked by scripts/r6_sheets.select_flips (half the arm
succeeded where the reference failed, half the reverse, round-robin over bands,
deterministic under --seed). Every picked scene is drawn as two rows from the
recorded frames, the reference's episode above the arm's. Writes
gained_NN.png, lost_NN.png and selection.json (with the full gained / lost counts)."""
import argparse
import glob
import json
import os
import random
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import r6_sheets as S  # noqa: E402


def load_root(root: str) -> list:
    parts = sorted(d for d in glob.glob(os.path.join(root, "p*")) if os.path.isdir(d))
    if not parts:
        raise SystemExit(f"{root}: no parts")
    rows = [r for d in parts for r in S.load_dir(d)]
    for r in rows:                       # the chooser's rows store "no success" as -1
        if r.get("t_success") is not None and r["t_success"] < 0:
            r["t_success"] = None
    ids = [r["scene_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{root}: scene ids repeat across parts")
    return rows


def sheets(pairs: list, prefix: str, out: str, k: int, per: int) -> list:
    paths = []
    for s in range(0, len(pairs), per):
        imgs = []
        for ref_row, arm_row in pairs[s:s + per]:
            imgs.append(S.render_row(ref_row, "REF (k1)", k))
            imgs.append(S.render_row(arm_row, "ARM (chooser)", k))
        w = max(i.width for i in imgs)
        sheet = Image.new("RGB", (w, sum(i.height for i in imgs)), (0, 0, 0))
        y = 0
        for i in imgs:
            sheet.paste(i, (0, y))
            y += i.height
        p = os.path.join(out, f"{prefix}_{s // per:02d}.png")
        sheet.save(p)
        paths.append(p)
    return paths


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm-root", required=True)
    p.add_argument("--ref-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--frames-per-ep", type=int, required=True)
    p.add_argument("--scenes-per-sheet", type=int, required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arm, ref = load_root(a.arm_root), load_root(a.ref_root)
    by_ref = {r["scene_id"]: r for r in ref}
    if set(by_ref) != {r["scene_id"] for r in arm}:
        raise SystemExit("arm and reference do not cover the same scenes")
    flips = S.select_flips(arm, ref, a.n, random.Random(a.seed), set())
    gained = [(by_ref[r["scene_id"]], r) for r, tag in flips if r["success"]]
    lost = [(by_ref[r["scene_id"]], r) for r, tag in flips if not r["success"]]
    paths = (sheets(gained, "gained", a.out, a.frames_per_ep, a.scenes_per_sheet)
             + sheets(lost, "lost", a.out, a.frames_per_ep, a.scenes_per_sheet))
    n_gain = sum(1 for r in arm if r["success"] and not by_ref[r["scene_id"]]["success"])
    n_lost = sum(1 for r in arm if not r["success"] and by_ref[r["scene_id"]]["success"])

    def rec(pair):
        return {"scene_id": pair[1]["scene_id"], "band": pair[1]["band"],
                "ref_episode": os.path.relpath(pair[0]["_path"], a.ref_root),
                "arm_episode": os.path.relpath(pair[1]["_path"], a.arm_root)}
    with open(os.path.join(a.out, "selection.json"), "w") as f:
        json.dump({"arm_root": a.arm_root, "ref_root": a.ref_root, "seed": a.seed,
                   "scenes": len(arm), "gained_total": n_gain, "lost_total": n_lost,
                   "gained": [rec(x) for x in gained], "lost": [rec(x) for x in lost],
                   "sheets": [os.path.basename(x) for x in paths]}, f, indent=1)
    print(f"gained {len(gained)} of {n_gain}, lost {len(lost)} of {n_lost}, sheets {len(paths)} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
