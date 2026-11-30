"""Contact sheets of the world model's forecasts and of the counterfactual set.

  # no model: do the five E-branch alternatives do what their names say?
  uv run python scripts/wm_sheets.py branch-truth --branch runs/r9/e_branch \\
      --n 20 --seed 0 --out runs/r9/eyes/branch_truth
  # the same anchors with the model's forecast end positions
  uv run python scripts/wm_sheets.py branch --ckpt RUN/ckpt.pt \\
      --branch runs/r9/e_branch --n 20 --seed 0 --device cpu \\
      --out RUN/eyes/branch
  # 32-step rollouts drawn over the true frames: 20 sampled + 20 worst
  uv run python scripts/wm_sheets.py rollouts --ckpt RUN/ckpt.pt \\
      --eval RUN/eval --sets teach:runs/r9/e_teach,pol:DIR,pert:DIR \\
      --n-sample 20 --n-worst 20 --seed 0 --device cpu --out RUN/eyes/roll

World-to-pixel mapping is the renderer's (toy_wm/world/raster.py): x right,
z up, OBS_PX / ARENA_U px per unit, image row 0 at z = ARENA_U; a position
maps to the continuous pixel coordinate (x * s, (ARENA_U - z) * s).
Colours are raster.OBJECT_COLORS.

branch-truth / branch: one row per anchor (seeded, round-robin over the
(set, regime) cells): the anchor frame enlarged with each object's start
(ring) and its true END under b0..b4 (filled square in the alternative's
colour, labelled); then the five true end frames, re-simulated from the
episode (replay to the anchor, run the alternative; the end state is
checked against branch.npz). `branch` adds the model's forecast end as a
hollow circle in the alternative's colour (anchor panel) and in the
object's colour (end panels), with the error in u.

rollouts: windows at h = 32 from the evaluator's cases.npz: n-sample seeded
random windows and the n-worst largest-error non-shake moved cases (at most
one per episode). True frames at t, t+8, t+16, t+24, t+32; forecast
(rolled from t with the executed actions; at t the read-out) as a hollow
circle in the object's colour, truth as a cross; error per panel. The
forecast at 32 is checked against cases.npz.
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

from toy_wm.data.schema import read_episode
from toy_wm.wm.branch import BRANCHES, exec_actions_of, obj_xz, replay_to
from toy_wm.wm.evaluate import (encode_np, load_branch, load_npz,
                                readout_np, roll_readout, slot_xz)
from toy_wm.wm.state import CHUNK
from toy_wm.wm.windows import REGIMES, episode_paths, parse_sets
from toy_wm.world.raster import ARENA_U, OBJECT_COLORS, OBS_PX

PX_PER_U = OBS_PX / ARENA_U          # observation px per world unit
ANCHOR_UP = 3                        # anchor panel: 384 px
END_UP = 2                           # end / rollout panels: 256 px
HUD_H = 30
LEGEND_H = 46
ALT_COLORS = ((255, 255, 255), (255, 230, 0), (0, 230, 230), (190, 90, 255),
              (255, 130, 0))
COLOUR_NAMES = ("red", "green", "blue", "pink")
END_TOL = 1e-4                       # re-simulated end vs branch.npz
FORECAST_TOL = 1e-2                  # sheet forecast vs cases.npz, u
ROLL_STEPS = (0, 8, 16, 24, 32)


def world_to_px(x, z, up):
    """World (x, z) -> continuous pixel (col, row) in a frame enlarged
    `up` times (the renderer's mapping)."""
    s = PX_PER_U * up
    return x * s, (ARENA_U - z) * s


def enlarge(frame: np.ndarray, up: int) -> Image.Image:
    return Image.fromarray(frame).resize((OBS_PX * up, OBS_PX * up),
                                         Image.NEAREST)


def _square(d, x, z, up, col, half):
    c, r = world_to_px(x, z, up)
    d.rectangle([c - half, r - half, c + half, r + half], fill=col,
                outline=(0, 0, 0))


def _ring(d, x, z, up, col, rad, width):
    c, r = world_to_px(x, z, up)
    d.ellipse([c - rad - 1, r - rad - 1, c + rad + 1, r + rad + 1],
              outline=(0, 0, 0), width=width + 2)
    d.ellipse([c - rad, r - rad, c + rad, r + rad], outline=col, width=width)


def _cross(d, x, z, up, col, half):
    c, r = world_to_px(x, z, up)
    for w, cc in ((4, (0, 0, 0)), (2, col)):
        d.line([c - half, r - half, c + half, r + half], fill=cc, width=w)
        d.line([c - half, r + half, c + half, r - half], fill=cc, width=w)


# ------------------------------------------------------------ branch rows

def pick_anchors(B: dict, n: int, seed: int) -> list:
    """n anchor indices, round-robin over the (set, regime) cells in
    sorted order, seeded random within a cell."""
    rng = np.random.default_rng(seed)
    cells = {}
    for i in range(B["t"].size):
        cells.setdefault((int(B["set_id"][i]), int(B["regime"][i])),
                         []).append(i)
    for k in cells:
        rng.shuffle(cells[k])
    out = []
    while len(out) < n and any(cells.values()):
        for k in sorted(cells):
            if cells[k] and len(out) < n:
                out.append(int(cells[k].pop()))
    return out


def end_frames(B: dict, rep: dict, i: int) -> list:
    """Re-simulate anchor i's five alternatives; -> five end frames. The
    end object positions must equal branch.npz."""
    si = int(B["set_id"][i])
    path = episode_paths(rep["sets"][si]["dir"])[int(B["episode_index"][i])]
    if os.path.basename(path)[:-4] != str(B["episode_id"][i]):
        raise ValueError(f"anchor {i}: episode {path} is not "
                         f"{B['episode_id'][i]}")
    arrays, meta = read_episode(path)
    shake = meta["shake"]["schedule"] if "shake" in meta else None
    world, _p, _q = replay_to(meta["scene"], exec_actions_of(arrays), shake,
                              int(B["t"][i]))
    frames = []
    for b in range(len(BRANCHES)):
        w = copy.deepcopy(world)
        for a in B["actions"][i, b]:
            w.step(a)
        d = np.abs(obj_xz(w.priv_state()) - B["end_xz"][i, b]).max()
        if d > END_TOL:
            raise AssertionError(f"anchor {i} {BRANCHES[b]}: re-simulated "
                                 f"end differs from branch.npz by {d}")
        frames.append(w.render_obs())
    return frames


def branch_forecasts(model, B: dict, idx: list, device: str) -> np.ndarray:
    """Forecast end (16 steps) [len(idx), 5, 2, 2] for the chosen anchors."""
    ii = np.asarray(idx)
    with torch.no_grad():
        z = encode_np(model, B["obs_t"][ii], B["obs_tm1"][ii],
                      B["proprio"][ii], device, len(idx))
        out = np.zeros((len(idx), len(BRANCHES), 2, 2))
        for b in range(len(BRANCHES)):
            R = roll_readout(model, z, B["actions"][ii, b], device, len(idx))
            out[:, b] = slot_xz(R[:, 1], B["colour_ids"][ii])
    return out


def branch_row(B, rep, i, fc) -> Image.Image:
    """One anchor: HUD, anchor panel with markers, five end panels."""
    aw = OBS_PX * ANCHOR_UP
    ew = OBS_PX * END_UP
    img = Image.new("RGB", (aw + len(BRANCHES) * ew, HUD_H + aw),
                    (20, 20, 20))
    d = ImageDraw.Draw(img)
    si = int(B["set_id"][i])
    col = B["colour_ids"][i]
    start = B["start_xz"][i]
    disp = np.linalg.norm(B["end_xz"][i] - start[None], axis=-1)   # [5, 2]
    d.text((3, 2), f"anchor {i}  set {rep['sets'][si]['name']}  ep "
           f"{B['episode_id'][i][:12]} (#{B['episode_index'][i]})  t="
           f"{B['t'][i]}  regime {rep['regimes'][B['regime'][i]]}  "
           f"heldout {bool(B['heldout'][i])}  grip_prev "
           f"{B['proprio'][i][2]:.0f}  latched {B['proprio'][i][3]:.0f}",
           fill=(230, 230, 230))
    d.text((3, 16), "end displacement (u) per alt, objects " + "/".join(
        COLOUR_NAMES[c] for c in col) + ":  " + "  ".join(
        f"{BRANCHES[b][:5]} {disp[b, 0]:.1f}/{disp[b, 1]:.1f}"
        for b in range(len(BRANCHES))), fill=(255, 255, 160))
    anc = enlarge(B["obs_t"][i], ANCHOR_UP)
    da = ImageDraw.Draw(anc)
    for o in range(2):
        _ring(da, start[o, 0], start[o, 1], ANCHOR_UP, (255, 255, 255), 7, 2)
        for b in range(len(BRANCHES)):
            ex, ez = B["end_xz"][i, b, o]
            # spread the labels so overlapping ends stay readable
            _square(da, ex, ez, ANCHOR_UP, ALT_COLORS[b], 4)
            c, r = world_to_px(ex, ez, ANCHOR_UP)
            da.text((c + 5, r - 6 + 9 * (b - 2)), f"b{b}",
                    fill=ALT_COLORS[b])
            if fc is not None:
                px, pz = fc[b, o]
                _ring(da, px, pz, ANCHOR_UP, ALT_COLORS[b], 6, 1)
    img.paste(anc, (0, HUD_H))
    for b, fr in enumerate(end_frames(B, rep, i)):
        im = enlarge(fr, END_UP)
        de = ImageDraw.Draw(im)
        de.text((3, 2), f"b{b} {BRANCHES[b]} (true end)",
                fill=ALT_COLORS[b])
        if fc is not None:
            errs = []
            for o in range(2):
                _cross(de, *B["end_xz"][i, b, o], END_UP, (255, 255, 255), 5)
                _ring(de, *fc[b, o], END_UP, OBJECT_COLORS[col[o]], 8, 2)
                errs.append(float(np.linalg.norm(fc[b, o]
                                                 - B["end_xz"][i, b, o])))
            de.text((3, 14), "err " + " / ".join(f"{e:.1f}" for e in errs)
                    + " u", fill=(255, 255, 160))
        img.paste(im, (aw + b * ew, HUD_H))
        d.rectangle([aw + b * ew, HUD_H, aw + (b + 1) * ew - 1,
                     HUD_H + ew - 1], outline=ALT_COLORS[b], width=2)
    return img


def legend(width: int, lines: list) -> Image.Image:
    img = Image.new("RGB", (width, LEGEND_H), (40, 40, 48))
    d = ImageDraw.Draw(img)
    for k, (txt, col) in enumerate(lines):
        d.text((4, 2 + 14 * k), txt, fill=col)
    return img


def branch_legend(width: int, with_model: bool) -> Image.Image:
    alts = "   ".join(f"b{b} {BRANCHES[b]}" for b in range(len(BRANCHES)))
    lines = [("anchor panel: white ring = object start; filled square + "
              "label bK = that object's TRUE end after 16 steps of "
              "alternative bK", (230, 230, 230)),
             ("alternatives (colour): " + alts, (255, 230, 0))]
    if with_model:
        lines.append(("model: hollow circle = forecast end (anchor panel: "
                      "alternative colour; end panels: object colour, white "
                      "cross = truth)", (0, 230, 230)))
    else:
        lines.append(("right: the true end frame of each alternative, "
                      "re-simulated from the episode", (0, 230, 230)))
    return legend(width, lines)


def save_sheets(rows: list, head, prefix: str, out: str, per: int) -> list:
    paths = []
    for s in range(0, len(rows), per):
        chunk = rows[s:s + per]
        W = max(r.width for r in chunk)
        top = head(W)
        sheet = Image.new("RGB", (W, top.height + sum(r.height
                                                      for r in chunk)),
                          (0, 0, 0))
        sheet.paste(top, (0, 0))
        y = top.height
        for r in chunk:
            sheet.paste(r, (0, y))
            y += r.height
        p = os.path.join(out, f"{prefix}_{s // per:02d}.png")
        sheet.save(p)
        paths.append(p)
    return paths


def cmd_branch(a, with_model: bool) -> None:
    B, rep = load_branch(a.branch)
    idx = pick_anchors(B, a.n, a.seed)
    fc = None
    if with_model:
        from toy_wm.wm.model import load_checkpoint
        model, _ck = load_checkpoint(a.ckpt, a.device)
        fc = branch_forecasts(model, B, idx, a.device)
    rows = [branch_row(B, rep, i, None if fc is None else fc[k])
            for k, i in enumerate(idx)]
    os.makedirs(a.out, exist_ok=True)
    prefix = "branch" if with_model else "branch_truth"
    paths = save_sheets(rows, lambda w: branch_legend(w, with_model), prefix,
                        a.out, 5)
    sel = {"argv": sys.argv, "branch": a.branch, "seed": a.seed,
           "anchors": [{"anchor": i, "set": rep["sets"][int(B["set_id"][i])]
                        ["name"], "regime": REGIMES[int(B["regime"][i])],
                        "episode_id": str(B["episode_id"][i]),
                        "t": int(B["t"][i])} for i in idx],
           "sheets": [os.path.basename(p) for p in paths]}
    with open(os.path.join(a.out, "selection.json"), "w") as f:
        json.dump(sel, f, indent=1)
    print(f"{len(idx)} anchors, {len(paths)} sheets -> {a.out}")


# ------------------------------------------------------------- rollouts

def pick_windows(C: dict, n_sample: int, n_worst: int, seed: int) -> list:
    """[(set_id, episode, t, tag)] at h = 32: seeded random windows, then
    the largest-error non-shake moved cases, at most one per episode."""
    m32 = C["h"] == 32
    keys = sorted({(int(s), int(e), int(t)) for s, e, t in zip(
        C["set_id"][m32], C["episode"][m32], C["t"][m32])})
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(keys), size=min(n_sample, len(keys)),
                      replace=False) if keys else []
    out = [keys[int(k)] + ("sample",) for k in sorted(pick)]
    seen = set()
    cand = np.flatnonzero(m32 & C["moved"] & ~C["shake_excluded"])
    cand = cand[np.argsort(-C["err"][cand], kind="mergesort")]
    worst = []
    for r in cand:
        k = (int(C["set_id"][r]), int(C["episode"][r]))
        if k in seen:
            continue
        seen.add(k)
        worst.append(k + (int(C["t"][r]), f"worst {C['err'][r]:.1f} u"))
        if len(worst) >= n_worst:
            break
    return out + worst


def window_forecast(model, arrays: dict, t: int, device: str) -> np.ndarray:
    """Read-out at t and after 1..4 applications from t (executed actions):
    [5, STATE_DIM]."""
    ex = exec_actions_of(arrays)
    obs = arrays["obs"]
    with torch.no_grad():
        z = encode_np(model, obs[t:t + 1], obs[max(t - 1, 0):max(t - 1, 0)
                                                + 1],
                      arrays["proprio"][t:t + 1], device, 1)
        r0 = readout_np(model, z)
        R = roll_readout(model, z, ex[None, t:t + 4 * CHUNK], device, 1)
    return np.concatenate([r0, R[0]], axis=0)


def rollout_row(model, C, set_names, set_dirs, win, device) -> tuple:
    si, ep, t, tag = win
    path = episode_paths(set_dirs[si])[ep]
    arrays, meta = read_episode(path)
    col = np.array([o["color_idx"] for o in meta["scene"]["objects"]])
    fc = slot_xz(window_forecast(model, arrays, t, device), col)  # [5,2,2]
    truth = obj_xz(arrays["priv_state"])                           # [R,2,2]
    m = ((C["set_id"] == si) & (C["episode"] == ep) & (C["t"] == t)
         & (C["h"] == 32))
    rows = np.flatnonzero(m)
    chk = max(float(np.linalg.norm(fc[4, C["obj"][r]] - C["pred_xz"][r]))
              for r in rows)
    if chk > FORECAST_TOL:
        raise AssertionError(f"{path} t={t}: sheet forecast differs from "
                             f"cases.npz by {chk:.4f} u")
    reg = REGIMES[int(C["regime"][rows[0]])]
    shk = bool(C["shake_excluded"][rows[0]])
    mv = "/".join("moved" if C["moved"][r] else "still" for r in rows)
    ew = OBS_PX * END_UP
    img = Image.new("RGB", (len(ROLL_STEPS) * ew, HUD_H + ew), (20, 20, 20))
    d = ImageDraw.Draw(img)
    d.text((3, 2), f"{set_names[si]}  ep {os.path.basename(path)[:12]} "
           f"(#{ep})  t={t}  regime {reg}  {mv}  shake "
           f"{'YES' if shk else 'no'}  heldout {bool(meta['heldout'])}",
           fill=(230, 230, 230))
    d.text((3, 16), f"{tag}   objects " + "/".join(COLOUR_NAMES[c]
                                                 for c in col),
           fill=(255, 255, 160))
    for j, k in enumerate(ROLL_STEPS):
        im = enlarge(arrays["obs"][t + k], END_UP)
        de = ImageDraw.Draw(im)
        errs = []
        for o in range(2):
            _cross(de, *truth[t + k, o], END_UP, OBJECT_COLORS[col[o]], 5)
            _ring(de, *fc[j, o], END_UP, OBJECT_COLORS[col[o]], 8, 2)
            errs.append(float(np.linalg.norm(fc[j, o] - truth[t + k, o])))
        lab = "t read-out" if k == 0 else f"t+{k}"
        de.text((3, 2), f"{lab}  err "
                + " / ".join(f"{e:.1f}" for e in errs) + " u",
                fill=(255, 255, 160))
        img.paste(im, (j * ew, HUD_H))
    rec = {"set": set_names[si], "episode": os.path.basename(path), "t": t,
           "tag": tag, "regime": reg, "shake": shk,
           "err32": [float(np.linalg.norm(fc[4, o] - truth[t + 32, o]))
                     for o in range(2)], "check_vs_cases_u": chk}
    return img, rec


def cmd_rollouts(a) -> None:
    from toy_wm.wm.model import load_checkpoint
    C = load_npz(os.path.join(a.eval, "cases.npz"))
    names = [str(s) for s in C["set_names"]]
    sets = parse_sets(a.sets)
    if [n for n, _ in sets] != names:
        sys.exit(f"--sets names {[n for n, _ in sets]} != the evaluation's "
                 f"{names}")
    dirs = [d for _, d in sets]
    for d, d0 in zip(dirs, C["set_dirs"]):
        if os.path.realpath(d) != os.path.realpath(str(d0)):
            print(f"WARNING: --sets dir {d} differs from the evaluation's "
                  f"{d0}")
    model, _ck = load_checkpoint(a.ckpt, a.device)
    wins = pick_windows(C, a.n_sample, a.n_worst, a.seed)
    rows, recs = [], []
    for w in wins:
        im, rec = rollout_row(model, C, names, dirs, w, a.device)
        rows.append(im)
        recs.append(rec)
    os.makedirs(a.out, exist_ok=True)

    def head(w):
        return legend(w, [
            ("true frames at t, t+8, t+16, t+24, t+32; cross = true object "
             "position, hollow circle = model (t: read-out; later: rolled "
             "from t with the executed actions)", (230, 230, 230)),
            ("marker colour = object colour; err per panel in u, objects in "
             "the order named in the row header", (255, 230, 0))])
    ns = sum(1 for w in wins if w[3] == "sample")
    paths = save_sheets(rows[:ns], head, "sample", a.out, 5) + save_sheets(
        rows[ns:], head, "worst", a.out, 5)
    with open(os.path.join(a.out, "selection.json"), "w") as f:
        json.dump({"argv": sys.argv, "windows": recs,
                   "sheets": [os.path.basename(p) for p in paths]}, f,
                  indent=1)
    print(f"{ns} sampled + {len(wins) - ns} worst windows, {len(paths)} "
          f"sheets -> {a.out}")


def main():
    p = argparse.ArgumentParser(description="world-model contact sheets")
    sub = p.add_subparsers(dest="cmd", required=True)
    bt = sub.add_parser("branch-truth", help="E-branch truth, no model")
    bm = sub.add_parser("branch", help="E-branch with forecasts")
    for q in (bt, bm):
        q.add_argument("--branch", required=True, help="E-branch directory")
        q.add_argument("--n", type=int, required=True)
        q.add_argument("--seed", type=int, required=True)
        q.add_argument("--out", required=True)
    bm.add_argument("--ckpt", required=True)
    bm.add_argument("--device", required=True)
    ro = sub.add_parser("rollouts", help="32-step rollouts over true frames")
    ro.add_argument("--ckpt", required=True)
    ro.add_argument("--eval", required=True, help="evaluate output dir")
    ro.add_argument("--sets", required=True, help="name:DIR[,name:DIR...]")
    ro.add_argument("--n-sample", type=int, required=True)
    ro.add_argument("--n-worst", type=int, required=True)
    ro.add_argument("--seed", type=int, required=True)
    ro.add_argument("--device", required=True)
    ro.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "branch-truth":
        cmd_branch(a, False)
    elif a.cmd == "branch":
        cmd_branch(a, True)
    else:
        cmd_rollouts(a)


if __name__ == "__main__":
    main()
