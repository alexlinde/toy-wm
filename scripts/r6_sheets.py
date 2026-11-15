"""R6 eyes-on renderer (design R0 §9, 20+20 protocol), family-agnostic.

Draws the RECORDED obs frames (works for F1..F4); never replays
the world. Reads eval dirs written by `collect --mode suite`
(index.json + <episode_id>.npz). Standalone: numpy + Pillow + imageio only.

Selection (deterministic under --seed):
  sample: n_sample arm episodes stratified round-robin across bands;
          failures oversampled: up to ceil(0.75*n) failures (all of them
          if fewer), remainder successes; short side filled by the other.
  flip:   with --ref-dir, half arm+/ref- and half arm-/ref+ (fill from
          the other side if short); without, failures not in the sample.
"""

import argparse
import json
import math
import os
import random

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

# nearest-neighbour upsample of the recorded obs (world v4: 128 px);
# sheet frames 256 px, video frames 256 px
UP = 2
HUD_H = 32
MP4_UP = 2


def _round_robin(rows, n, rng):
    """Pick up to n rows, cycling across bands (sorted), shuffled within."""
    by = {}
    for r in sorted(rows, key=lambda r: r["scene_id"]):
        by.setdefault(r["band"], []).append(r)
    for b in by:
        rng.shuffle(by[b])
    out = []
    while len(out) < n and any(by.values()):
        for b in sorted(by):
            if by[b] and len(out) < n:
                out.append(by[b].pop())
    return out


def select_sample(rows, n, rng):
    fails = [r for r in rows if not r["success"]]
    oks = [r for r in rows if r["success"]]
    nf = min(len(fails), math.ceil(0.75 * n))
    ns = min(len(oks), n - nf)
    nf = min(len(fails), n - ns)  # short on successes -> more failures
    return _round_robin(fails, nf, rng) + _round_robin(oks, ns, rng)


def select_flips(arm_rows, ref_rows, n, rng, exclude):
    """-> list of (row, tag). ref_rows None => failures not in exclude."""
    if ref_rows is None:
        pool = [r for r in arm_rows
                if not r["success"] and r["scene_id"] not in exclude]
        return [(r, "FAIL") for r in _round_robin(pool, n, rng)]
    ref = {r["scene_id"]: r for r in ref_rows}
    gain = [r for r in arm_rows if r["success"] and r["scene_id"] in ref
            and not ref[r["scene_id"]]["success"]]
    loss = [r for r in arm_rows if not r["success"] and r["scene_id"] in ref
            and ref[r["scene_id"]]["success"]]
    ng = min(len(gain), n // 2 + n % 2)
    nl = min(len(loss), n - ng)
    ng = min(len(gain), n - nl)
    return ([(r, "FLIP arm+/ref-") for r in _round_robin(gain, ng, rng)]
            + [(r, "FLIP arm-/ref+") for r in _round_robin(loss, nl, rng)])


def load_dir(d):
    with open(os.path.join(d, "index.json")) as f:
        idx = json.load(f)
    rows = idx["truth"]["rows"]
    eps = {e["scene_hash"]: e["episode_id"] for e in idx["episodes"]}
    for r in rows:
        r["_path"] = os.path.join(d, eps[r["scene_hash"]] + ".npz")
    return rows


def _obs(path):
    with np.load(path, allow_pickle=False) as z:
        return z["obs"]


def hud_text(r, tag):
    ok = "SUCCESS" if r["success"] else "FAIL"
    ts = r.get("t_success")
    t = f"t_s={ts}" if ts is not None else f"T={r['T']}"
    l1 = f"{r['scene_id']}  band {r['band']}  {ok} ({r['termination']})"
    l2 = f"{t}  final_dist={r['final_dist']}" + (f"  {tag}" if tag else "")
    return l1, l2


def frame_indices(T, k):
    return sorted({int(round(i * T / max(k - 1, 1))) for i in range(k)})


def render_row(r, tag, k):
    obs = _obs(r["_path"])
    T = obs.shape[0] - 1
    ids = frame_indices(T, k)
    ts = r.get("t_success")
    if ts is not None and ts <= T and ts not in ids:
        ids = sorted(ids + [ts])
    fs = obs.shape[1] * UP
    img = Image.new("RGB", (fs * len(ids), HUD_H + fs), (20, 20, 20))
    d = ImageDraw.Draw(img)
    l1, l2 = hud_text(r, tag)
    col = (120, 255, 120) if r["success"] else (255, 120, 120)
    d.text((3, 2), l1, fill=col)
    d.text((3, 15), l2, fill=(255, 255, 160) if tag else (220, 220, 220))
    for j, t in enumerate(ids):
        im = Image.fromarray(obs[t]).resize((fs, fs), Image.NEAREST)
        img.paste(im, (j * fs, HUD_H))
        d.text((j * fs + 2, HUD_H + 2), f"t={t}", fill=(255, 255, 255))
        if ts is not None and t == ts:
            d.rectangle([j * fs, HUD_H, (j + 1) * fs - 1, HUD_H + fs - 1],
                        outline=(0, 255, 0), width=2)
    return img


def write_sheets(items, prefix, out, k, per):
    paths = []
    for s in range(0, len(items), per):
        rows = [render_row(r, tag, k) for r, tag in items[s:s + per]]
        W = max(i.width for i in rows)
        sheet = Image.new("RGB", (W, sum(i.height for i in rows)), (0, 0, 0))
        y = 0
        for i in rows:
            sheet.paste(i, (0, y))
            y += i.height
        p = os.path.join(out, f"{prefix}_{s // per:02d}.png")
        sheet.save(p)
        paths.append(p)
    return paths


def write_mp4(r, tag, path, fps):
    obs = _obs(r["_path"])
    l1, l2 = hud_text(r, tag)
    fs = obs.shape[1] * MP4_UP
    frames = []
    for t in range(obs.shape[0]):
        im = Image.new("RGB", (fs, fs + HUD_H), (20, 20, 20))
        im.paste(Image.fromarray(obs[t]).resize((fs, fs), Image.NEAREST),
                 (0, HUD_H))
        d = ImageDraw.Draw(im)
        d.text((3, 2), l1, fill=(255, 255, 255))
        d.text((3, 15), f"{l2}  t={t}", fill=(255, 255, 160))
        frames.append(np.asarray(im))
    imageio.mimsave(path, frames, fps=fps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm-dir", required=True)
    p.add_argument("--ref-dir", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--n-sample", type=int, default=20)
    p.add_argument("--n-flip", type=int, default=20)
    p.add_argument("--frames-per-ep", type=int, default=10)
    p.add_argument("--eps-per-sheet", type=int, default=5)
    p.add_argument("--mp4", type=int, default=0)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    arm = load_dir(a.arm_dir)
    ref = load_dir(a.ref_dir) if a.ref_dir else None
    sample = select_sample(arm, a.n_sample, rng)
    flips = select_flips(arm, ref, a.n_flip, rng,
                         {r["scene_id"] for r in sample})
    s_items = [(r, "") for r in sample]
    sp = write_sheets(s_items, "sample", a.out, a.frames_per_ep,
                      a.eps_per_sheet)
    fp = write_sheets(flips, "flip", a.out, a.frames_per_ep, a.eps_per_sheet)
    allit = s_items + flips
    for i, (r, tag) in enumerate(allit[:a.mp4]):
        write_mp4(r, tag, os.path.join(a.out, f"ep_{i:02d}.mp4"), a.fps)

    def rec(r, tag):
        return {"scene_id": r["scene_id"], "band": r["band"],
                "success": r["success"], "episode": os.path.basename(r["_path"]),
                "tag": tag}
    sel = {"arm_dir": a.arm_dir, "ref_dir": a.ref_dir, "seed": a.seed,
           "sample": [rec(r, t) for r, t in s_items],
           "flip": [rec(r, t) for r, t in flips],
           "sheets": [os.path.basename(x) for x in sp + fp]}
    with open(os.path.join(a.out, "selection.json"), "w") as f:
        json.dump(sel, f, indent=1)
    print(f"sample={len(sample)} flip={len(flips)} sheets={len(sp + fp)} -> {a.out}")


if __name__ == "__main__":
    main()
