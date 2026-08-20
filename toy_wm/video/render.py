"""Video protocol renderer (design §9): 256px mp4 per episode via
deterministic replay + HUD, and contact sheets from the stored 64px obs
(the actual instrument the student sees), for the eyes-pass."""

import argparse
import glob
import json
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from toy_wm.data.schema import read_episode
from toy_wm.eval.truth import SuccessTracker
from toy_wm.teachers.base import PHASE_NAMES
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import scene_from_dict
from toy_wm.world.world import World

S = 4  # world units -> video px


def _to_img_xy(x: float, z: float) -> tuple:
    return x * S, (64.0 - z) * S


def render_episode_video(ep_path: str, out_path: str) -> None:
    arrays, meta = read_episode(ep_path)
    scene = scene_from_dict(meta["scene"])
    c = CONSTANTS
    world = World(scene, c)
    tracker = SuccessTracker(c, scene.target_idx, scene.goal_x)
    fps = int(round(1.0 / c.control_dt()))

    label = (f"{meta['content_hash'][:8]} {meta['band']} "
             f"{meta['policy_id']}")
    frames = []
    succeeded = False
    T = int(meta["T"])
    for t in range(T + 1):
        img = Image.fromarray(world.render256())
        d = ImageDraw.Draw(img)
        # goal tick: thin line dropping toward the marker
        gx, _ = _to_img_xy(scene.goal_x, 0.0)
        d.line([(gx, 0), (gx, 30)], fill=(255, 255, 0), width=1)
        phase = int(arrays["phase"][t]) if t < T else int(arrays["phase"][T - 1])
        act = arrays["actions"][t] if t < T else arrays["actions"][T - 1]
        d.text((4, 2), label, fill=(255, 255, 255))
        d.text((4, 14), f"t={t:3d} {PHASE_NAMES.get(phase, '?'):8s} "
                        f"a=({act[0]:+.2f},{act[1]:+.2f},{act[2]:.0f})",
               fill=(255, 255, 255))
        # action arrow at the effector
        ex, ez = float(arrays["proprio"][t][0]), float(arrays["proprio"][t][1])
        ax, az = _to_img_xy(ex, ez)
        if t < T:
            d.line([(ax, az), (ax + float(act[0]) * 10.0, az - float(act[1]) * 10.0)],
                   fill=(255, 255, 0), width=2)
        if succeeded:
            d.rectangle([0, 0, img.width - 1, img.height - 1],
                        outline=(0, 255, 0), width=4)
        elif t == T and meta["termination"] == "timeout":
            d.rectangle([0, 0, img.width - 1, img.height - 1],
                        outline=(200, 60, 60), width=4)
        frames.append(np.asarray(img))
        if t < T:
            world.step(arrays["actions"][t])
            if tracker.update(world.priv_state()):
                succeeded = True

    w = imageio.get_writer(out_path, fps=fps, macro_block_size=16)
    for f in frames:
        w.append_data(f)
    w.close()


def contact_sheet(ep_paths: list, out_path: str, frames_per_ep: int) -> None:
    """One PNG: rows = episodes, cols = evenly sampled 64px obs upscaled x3."""
    tile = 64 * 3
    pad = 2
    header = 14
    rows = []
    for p in ep_paths:
        arrays, meta = read_episode(p)
        obs = arrays["obs"]
        idx = np.linspace(0, obs.shape[0] - 1, frames_per_ep).round().astype(int)
        tiles = [np.repeat(np.repeat(obs[i], 3, axis=0), 3, axis=1) for i in idx]
        rows.append((meta, idx, tiles))

    W = pad + frames_per_ep * (tile + pad)
    H = len(rows) * (header + tile + pad) + pad
    sheet = Image.new("RGB", (W, H), (10, 10, 12))
    d = ImageDraw.Draw(sheet)
    y = pad
    for meta, idx, tiles in rows:
        ok = "SUCCESS" if meta["success"] else f"FAIL({meta['termination']})"
        d.text((pad + 2, y), f"{meta['content_hash'][:8]}  band {meta['band']}  "
                             f"{meta['policy_id']}  T={meta['T']}  {ok}  "
                             f"final_d={meta['final_dist']:.1f}",
               fill=(255, 255, 255))
        y += header
        for k, t in enumerate(tiles):
            x = pad + k * (tile + pad)
            sheet.paste(Image.fromarray(t), (x, y))
            d.text((x + 2, y + tile - 12), f"t={idx[k]}", fill=(255, 255, 0))
        y += tile + pad
    sheet.save(out_path)


def main():
    p = argparse.ArgumentParser(description="toy-wm video protocol renderer")
    p.add_argument("--episodes", required=True, help="collection dir with .npz")
    p.add_argument("--out", required=True)
    p.add_argument("--max-videos", type=int, required=True)
    p.add_argument("--eps-per-sheet", type=int, required=True)
    p.add_argument("--render-videos", type=int, required=True,
                   help="1 = mp4s + sheets, 0 = contact sheets only")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(a.episodes, "*.npz")))
    if not paths:
        raise SystemExit(f"no episodes found in {a.episodes}")
    # failures first (design §9: failures oversampled), then successes
    def is_fail(p):
        _, m = read_episode(p)
        return not m["success"]
    paths_sorted = sorted(paths, key=lambda p: (not is_fail(p), p))
    chosen = paths_sorted[: a.max_videos]

    if a.render_videos:
        for p_ in chosen:
            out_mp4 = os.path.join(a.out,
                                   os.path.basename(p_).replace(".npz", ".mp4"))
            render_episode_video(p_, out_mp4)
    for i in range(0, len(chosen), a.eps_per_sheet):
        contact_sheet(chosen[i:i + a.eps_per_sheet],
                      os.path.join(a.out, f"sheet_{i // a.eps_per_sheet:02d}.png"),
                      10)
    manifest = {"episodes_dir": a.episodes, "videos": [os.path.basename(x)
                for x in chosen]}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"rendered {len(chosen)} videos + "
          f"{(len(chosen) + a.eps_per_sheet - 1) // a.eps_per_sheet} sheets -> {a.out}")


if __name__ == "__main__":
    main()
