"""World-model evaluator: forecasts against the simulator's truth, case by
case. What it reports is computed in toy_wm/wm/report.py.

  uv run python -m toy_wm.wm.evaluate --ckpt RUN/ckpt.pt \\
      --sets pol:DIR,arr:DIR,stack:DIR --branch DIR --device cuda:0 \\
      --batch 512 --max-episodes-per-set 0 --out RUN/eval

The model sees frames, proprioception and EXECUTED actions (`exec_actions`
when the episode stores them, else `actions`) and nothing else. Truth is
the stored `priv_state` (EVALUATION SIDE ONLY, never a model input) through
`toy_wm/wm/windows.py`, whose definitions are used unchanged.

Per evaluation set (episode directories):
- K-read (current frame): G(E(frame t)) on every frame (frame t-1 of frame 0 is frame 0;
  proprio at t) against the true object (x, z) of that frame, by colour
  slot. Effector read-out reported as a diagnostic.
- Forecasts: every window anchor t of `windows.window_anchors`; z_t is the
  K-read encoding of frame t, rolled with the executed actions of steps
  t.. for min(6, (T - t) // 8) applications; read out after applications
  1, 2, 4, 6 (h = 8, 16, 32, 48). Joined row by row with
  `windows.episode_cases` and scored with `forecast_stats` /
  `identity_stats`; also identity restricted to close pairs (true objects
  END 6..16 u apart, both inclusive).
- Whole-episode open loop: from frame 0, floor(T / 8) applications;
  error of each object at the last rolled step; hits at 3 and 5 u for the
  commanded object (scene obj_slot) and for all objects. Episodes with any
  shake impulse are skipped and counted, as are episodes with T < 8.
The counterfactual set ("E-branch", `toy_wm/wm/branch.py` output): encode the anchor, roll two
applications under each of the five action sequences, read out mid (8)
and end (16). F-i / F-ii via `branch_pairs` / `branch_stats`; the ranking
read (largest object displacement from the start per alternative: the
true start for the truth, the model's own read-out of the anchor frame for
the forecast).

Outputs (in --out): eval.json, cases.npz, branch_cases.npz. The two npz
files are the per-case record:
  cases.npz       one row per forecast case: windows.CASE_KEYS (window_id
                  made unique over the sets) + set_id, close_pair,
                  pred_xz, err; kread_* (one row per frame x object);
                  ol_* (open loop, one row per episode x object);
                  set_names, set_dirs.
  branch_cases.npz one row per anchor x alternative (b1..b4) x object:
                  anchor, alt, obj, colour, set_id, regime, heldout,
                  true/pred end and mid, b0 true/pred end, true_diff,
                  pred_diff (vs b0 / b0's forecast), fi_gap,
                  obj_distinct, anchor_distinct, anchor_same, fi_hit
                  (obj_distinct and gap <= F_I_TOL), fii_hit (per anchor x
                  alternative, repeated on both object rows: anchor_same
                  and every object's |pred_diff| < F_II_TOL); rank_* (one
                  row per anchor: true/pred largest displacement per
                  alternative); branch_set_names.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from toy_wm.data.schema import read_episode
from toy_wm.train.dataset import _schedule_of
from toy_wm.wm.branch import BRANCHES, exec_actions_of
from toy_wm.wm.state import (CHUNK, STATE_DIM, STATE_OBJ, denorm_pos,
                             object_xz_frames)
from toy_wm.wm.report import (BRANCH_ROW_KEYS, BC_rows, MAX_APPS,
                              close_pair_flags, definitions, err_block,
                              f_block, forecast_report, kread_report,
                              openloop_report, ranking, summary_lines)
from toy_wm.wm.windows import (F_I_TOL, F_II_TOL, branch_pairs, branch_stats,
                               concat_cases, episode_cases, episode_paths,
                               parse_sets, select, shake_steps,
                               window_anchors)
from toy_wm.world.raster import OBS_PX

N_OBJ = 2


# ------------------------------------------------------------ model calls

def slot_xz(state: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """Read-out rows [..., STATE_DIM] -> world-unit (x, z) of each scene
    object [..., n_obj, 2]; colours [..., n_obj] (broadcast against the
    leading dims) picks each object's colour slot."""
    state = np.asarray(state)
    col = np.asarray(colours, dtype=np.int64)
    lead = state.shape[:-1]
    col = np.broadcast_to(col, lead + col.shape[-1:])
    ix = np.take_along_axis(state, 2 * col, axis=-1)
    iz = np.take_along_axis(state, 2 * col + 1, axis=-1)
    return denorm_pos(np.stack([ix, iz], axis=-1).astype(np.float64))


def encode_np(model, obs_t: np.ndarray, obs_tm1: np.ndarray,
              proprio: np.ndarray, device: str, batch: int) -> torch.Tensor:
    """E on uint8 frames [N, H, W, 3] and raw proprio [N, 4] in chunks of
    `batch`. -> z [N, D] on device."""
    out = []
    for s in range(0, obs_t.shape[0], batch):
        ft = torch.from_numpy(np.ascontiguousarray(obs_t[s:s + batch]))
        fm = torch.from_numpy(np.ascontiguousarray(obs_tm1[s:s + batch]))
        pr = torch.from_numpy(np.ascontiguousarray(
            proprio[s:s + batch], dtype=np.float32))
        out.append(model.encode_raw(ft.to(device), fm.to(device),
                                    pr.to(device)))
    return torch.cat(out, dim=0)


def readout_np(model, z: torch.Tensor) -> np.ndarray:
    return model.readout(z).detach().cpu().numpy().astype(np.float64)


def roll_readout(model, z: torch.Tensor, actions: np.ndarray, device: str,
                 batch: int) -> np.ndarray:
    """Roll z [N, D] with actions [N, CHUNK*k, 3] (float32, executed) for k
    applications, chunks of `batch` rows. -> read-out after each
    application [N, k, STATE_DIM] (numpy)."""
    out = []
    for s in range(0, z.shape[0], batch):
        a = torch.from_numpy(np.ascontiguousarray(actions[s:s + batch],
                                                  dtype=np.float32))
        zr = model.rollout(z[s:s + batch], a.to(device))
        out.append(readout_np(model, zr))
    if not out:
        k = actions.shape[1] // CHUNK
        return np.zeros((0, k, STATE_DIM))
    return np.concatenate(out, axis=0)


def tm1_index(T: int) -> np.ndarray:
    """Frame t-1 of each frame 0..T (frame 0's predecessor is frame 0)."""
    return np.maximum(np.arange(T + 1) - 1, 0)


# ------------------------------------------------------------ episode side

def load_eval_episode(path: str) -> tuple:
    """(arrays, meta, executed actions float32 [T, 3]) with shape checks.
    A perturbed segment without stored exec_actions refuses."""
    arrays, meta = read_episode(path)
    T = int(meta["T"])
    if arrays["actions"].shape != (T, 3):
        raise ValueError(f"{path}: actions {arrays['actions'].shape} vs T {T}")
    if arrays["obs"].shape != (T + 1, OBS_PX, OBS_PX, 3):
        raise ValueError(f"{path}: obs {arrays['obs'].shape}")
    if arrays["proprio"].shape != (T + 1, 4):
        raise ValueError(f"{path}: proprio {arrays['proprio'].shape}")
    if len(meta["scene"]["objects"]) != N_OBJ:
        raise ValueError(f"{path}: expected {N_OBJ} objects")
    if "exec_actions" not in arrays and _schedule_of(meta, "perturb"):
        raise ValueError(f"{path}: perturbed segment without exec_actions")
    ex = exec_actions_of(arrays)
    if ex.shape != (T, 3):
        raise ValueError(f"{path}: executed actions {ex.shape}")
    return arrays, meta, ex


def forecast_anchors(T: int) -> list:
    """[(t, n_apps)] for the distinct window anchors of an episode."""
    ts = sorted({t for t, _h in window_anchors(T)})
    return [(t, min(MAX_APPS, (T - t) // CHUNK)) for t in ts]


def _padded_actions(ex: np.ndarray, t: int, n_apps: int,
                    width: int) -> np.ndarray:
    """[width*CHUNK, 3]: executed actions t .. t + n_apps*CHUNK - 1, zero
    after (the padded applications are never read)."""
    a = np.zeros((width * CHUNK, 3), np.float32)
    a[:n_apps * CHUNK] = ex[t:t + n_apps * CHUNK]
    return a


def _process_group(model, group: list, device: str, batch: int) -> list:
    """Model side of a group of loaded episodes. Returns per episode
    {"read": [T+1, S], "fc": {t: [MAX_APPS, S] (NaN past n_apps)},
    "ol": [S] or None}."""
    obs_t = np.concatenate([g["arrays"]["obs"] for g in group])
    obs_tm1 = np.concatenate([g["arrays"]["obs"][tm1_index(g["T"])]
                              for g in group])
    prop = np.concatenate([g["arrays"]["proprio"] for g in group])
    z = encode_np(model, obs_t, obs_tm1, prop, device, batch)
    read = readout_np(model, z)

    rows, acts, owner = [], [], []
    ol_rows, ol_k, ol_owner = [], [], []
    off = 0
    for gi, g in enumerate(group):
        for t, n in forecast_anchors(g["T"]):
            rows.append(off + t)
            acts.append(_padded_actions(g["ex"], t, n, MAX_APPS))
            owner.append((gi, t, n))
        if g["ol_k"]:
            ol_rows.append(off)
            ol_k.append(g["ol_k"])
            ol_owner.append(gi)
        off += g["T"] + 1
    out = []
    o = 0
    for g in group:
        out.append({"read": read[o:o + g["T"] + 1], "fc": {}, "ol": None})
        o += g["T"] + 1
    if rows:
        idx = torch.as_tensor(rows, device=z.device)
        R = roll_readout(model, z[idx], np.stack(acts), device, batch)
        for r, (gi, t, n) in zip(R, owner):
            r = r.copy()
            r[n:] = np.nan
            out[gi]["fc"][t] = r
    if ol_rows:
        kmax = max(ol_k)
        A = np.stack([_padded_actions(group[gi]["ex"], 0, k, kmax)
                      for gi, k in zip(ol_owner, ol_k)])
        idx = torch.as_tensor(ol_rows, device=z.device)
        R = roll_readout(model, z[idx], A, device, batch)
        for r, gi, k in zip(R, ol_owner, ol_k):
            out[gi]["ol"] = r[k - 1]
    return out


def eval_set(model, set_id: int, d: str, device: str, batch: int,
             max_eps: int, wid0: int) -> dict:
    """Everything for one evaluation set. Window ids start at wid0."""
    paths = episode_paths(d)
    if max_eps:
        paths = paths[:max_eps]
    t0 = time.time()
    case_parts, pred_parts = [], []
    kr = {k: [] for k in ("episode", "t", "obj", "colour", "err")}
    eff_err, lat_ok = [], []
    ol = {k: [] for k in ("episode", "obj", "cmd", "steps", "err")}
    ol_skip_shake, ol_skip_short = 0, 0
    frames = 0
    wid = wid0
    group, gframes = [], 0

    def flush():
        nonlocal wid
        res = _process_group(model, group, device, batch)
        for g, r in zip(group, res):
            arrays, meta, T = g["arrays"], g["meta"], g["T"]
            col = np.array([o["color_idx"] for o in meta["scene"]["objects"]])
            truth = object_xz_frames(arrays, N_OBJ, T + 1).astype(np.float64)
            pr = slot_xz(r["read"], col)                       # [T+1, 2, 2]
            e = np.linalg.norm(pr - truth, axis=-1)
            for i in range(N_OBJ):
                kr["episode"].append(np.full(T + 1, g["ep"]))
                kr["t"].append(np.arange(T + 1))
                kr["obj"].append(np.full(T + 1, i))
                kr["colour"].append(np.full(T + 1, col[i]))
                kr["err"].append(e[:, i])
            prop = np.asarray(arrays["proprio"], dtype=np.float64)
            eff_err.append(np.linalg.norm(
                denorm_pos(r["read"][:, STATE_OBJ:STATE_OBJ + 2])
                - prop[:, :2], axis=-1))
            lat_ok.append((r["read"][:, STATE_OBJ + 2] > 0.5)
                          == (prop[:, 3] > 0.5))
            c = episode_cases(arrays, meta, g["ep"], wid)
            if c["window_id"].size:
                wid = int(c["window_id"].max()) + 1
                fc = np.stack([r["fc"][int(t)] for t in c["t"]])
                app = c["h"] // CHUNK - 1
                st = fc[np.arange(fc.shape[0]), app]           # [n, S]
                pxz = slot_xz(st, col)                          # [n, 2, 2]
                pred = pxz[np.arange(pxz.shape[0]), c["obj"]]
                if not np.all(np.isfinite(pred)):
                    raise AssertionError("a case read a padded application")
            else:
                pred = np.zeros((0, 2))
            case_parts.append(c)
            pred_parts.append(pred)
            if r["ol"] is not None:
                k = g["ol_k"]
                oxz = slot_xz(r["ol"], col)
                cmd = int(meta["scene"]["obj_slot"])
                for i in range(N_OBJ):
                    ol["episode"].append(g["ep"])
                    ol["obj"].append(i)
                    ol["cmd"].append(i == cmd)
                    ol["steps"].append(k * CHUNK)
                    ol["err"].append(float(np.linalg.norm(
                        oxz[i] - truth[k * CHUNK, i])))
        group.clear()

    for ep, p in enumerate(paths):
        arrays, meta, ex = load_eval_episode(p)
        T = int(meta["T"])
        frames += T + 1
        k = T // CHUNK
        if shake_steps(meta):
            ol_skip_shake += 1
            k = 0
        elif k == 0:
            ol_skip_short += 1
        group.append({"ep": ep, "arrays": arrays, "meta": meta, "ex": ex,
                      "T": T, "ol_k": k})
        gframes += T + 1
        if gframes >= batch:
            flush()
            gframes = 0
    if group:
        flush()
    cases = concat_cases(case_parts)
    cases["pred_xz"] = (np.concatenate(pred_parts) if pred_parts
                        else np.zeros((0, 2)))
    cases["err"] = np.linalg.norm(cases["pred_xz"] - cases["end_xz"], axis=1)
    cases["set_id"] = np.full(cases["t"].size, set_id, np.int64)
    cases["close_pair"] = close_pair_flags(cases)
    secs = time.time() - t0
    kread = {k: np.concatenate(v) if v else np.zeros(0)
             for k, v in kr.items()}
    kread["set_id"] = np.full(kread["err"].size, set_id, np.int64)
    olr = {k: np.asarray(v) for k, v in ol.items()}
    olr["set_id"] = np.full(olr["err"].size, set_id, np.int64)
    return {"cases": cases, "kread": kread,
            "effector": {"err": np.concatenate(eff_err),
                         "latched_ok": np.concatenate(lat_ok)},
            "openloop": olr,
            "n_episodes": len(paths), "frames": frames, "next_wid": wid,
            "ol_skipped_shake": ol_skip_shake,
            "ol_skipped_short": ol_skip_short, "seconds": secs}


# ------------------------------------------------------------- E-branch

def load_branch(bdir: str) -> tuple:
    with np.load(os.path.join(bdir, "branch.npz"), allow_pickle=False) as z:
        B = {k: z[k] for k in z.files}
    with open(os.path.join(bdir, "branch.json")) as f:
        rep = json.load(f)
    if rep["branches"] != list(BRANCHES) or rep["mid_step"] != CHUNK \
            or rep["branch_len"] != 2 * CHUNK:
        raise ValueError(f"{bdir}: branch layout {rep['branches']} / mid "
                         f"{rep['mid_step']} / len {rep['branch_len']} is not "
                         f"{list(BRANCHES)} / {CHUNK} / {2 * CHUNK}")
    return B, rep


def eval_branch(model, bdir: str, device: str, batch: int) -> tuple:
    """-> (branch_cases dict, summary dict, predictions dict)."""
    B, rep = load_branch(bdir)
    n = B["t"].size
    nb = len(BRANCHES)
    z = encode_np(model, B["obs_t"], B["obs_tm1"], B["proprio"], device,
                  batch)
    col = B["colour_ids"]
    p_start = slot_xz(readout_np(model, z), col)                # [N, 2, 2]
    p_mid = np.zeros((n, nb, N_OBJ, 2))
    p_end = np.zeros((n, nb, N_OBJ, 2))
    for b in range(nb):
        R = roll_readout(model, z, B["actions"][:, b], device, batch)
        p_mid[:, b] = slot_xz(R[:, 0], col)
        p_end[:, b] = slot_xz(R[:, 1], col)
    t_end = B["end_xz"].astype(np.float64)
    t_mid = B["mid_xz"].astype(np.float64)
    t_start = B["start_xz"].astype(np.float64)

    rows = {k: [] for k in BRANCH_ROW_KEYS}
    per_alt = {}
    for b in range(1, nb):
        tp = branch_pairs(t_end[:, 0], t_end[:, b])
        st = branch_stats(t_end[:, 0], t_end[:, b], p_end[:, 0], p_end[:, b])
        pd = p_end[:, b] - p_end[:, 0]
        gap = np.linalg.norm(pd - tp["diff"], axis=2)
        fi = tp["obj_distinct"] & (gap <= F_I_TOL)
        if not np.array_equal(fi[tp["obj_distinct"]], st["f_i_hits"]):
            raise AssertionError("F-i rows disagree with branch_stats")
        fii = tp["same"] & (np.linalg.norm(pd, axis=2) < F_II_TOL).all(1)
        if tp["same"].any() and not np.isclose(
                fii[tp["same"]].mean(), st["f_ii"]):
            raise AssertionError("F-ii rows disagree with branch_stats")
        per_alt[BRANCHES[b]] = {k: v for k, v in st.items()
                                if k != "f_i_hits"}
        for o in range(N_OBJ):
            rows["anchor"].append(np.arange(n))
            rows["alt"].append(np.full(n, b))
            rows["obj"].append(np.full(n, o))
            rows["colour"].append(col[:, o])
            rows["set_id"].append(B["set_id"])
            rows["regime"].append(B["regime"])
            rows["heldout"].append(B["heldout"])
            rows["true_end"].append(t_end[:, b, o])
            rows["pred_end"].append(p_end[:, b, o])
            rows["true_mid"].append(t_mid[:, b, o])
            rows["pred_mid"].append(p_mid[:, b, o])
            rows["true_b0_end"].append(t_end[:, 0, o])
            rows["pred_b0_end"].append(p_end[:, 0, o])
            rows["true_diff"].append(tp["diff"][:, o])
            rows["pred_diff"].append(pd[:, o])
            rows["fi_gap"].append(gap[:, o])
            rows["obj_distinct"].append(tp["obj_distinct"][:, o])
            rows["anchor_distinct"].append(tp["distinct"])
            rows["anchor_same"].append(tp["same"])
            rows["fi_hit"].append(fi[:, o])
            rows["fii_hit"].append(fii)
    BC = {k: np.concatenate(v) for k, v in rows.items()}
    # ranking: largest object displacement from the start per alternative
    BC["rank_true_disp"] = np.linalg.norm(
        t_end - t_start[:, None], axis=-1).max(-1)              # [N, 5]
    BC["rank_pred_disp"] = np.linalg.norm(
        p_end - p_start[:, None], axis=-1).max(-1)
    BC["rank_set_id"] = B["set_id"]
    BC["rank_regime"] = B["regime"]
    BC["branch_set_names"] = np.array([s["name"] for s in rep["sets"]])
    # diagnostics: forecast position error per alternative at mid and end
    diag = {}
    for b in range(nb):
        em = np.linalg.norm(p_mid[:, b] - t_mid[:, b], axis=-1).ravel()
        ee = np.linalg.norm(p_end[:, b] - t_end[:, b], axis=-1).ravel()
        diag[BRANCHES[b]] = {
            "mid_err": err_block(em), "end_err": err_block(ee)}
    summ = {"dir": bdir, "n_anchors": int(n),
            "sets": [s["name"] for s in rep["sets"]],
            "per_alternative": per_alt,
            "position_error": diag,
            "by_set": {}, "by_regime": {},
            "ranking": ranking(BC["rank_true_disp"], BC["rank_pred_disp"]),
            "ranking_by_set": {}}
    for si, s in enumerate(rep["sets"]):
        m = BC["set_id"] == si
        summ["by_set"][s["name"]] = f_block(select(BC_rows(BC), m))
        ma = B["set_id"] == si
        summ["ranking_by_set"][s["name"]] = ranking(
            BC["rank_true_disp"][ma], BC["rank_pred_disp"][ma])
    for ri, r in enumerate(rep["regimes"]):
        summ["by_regime"][r] = f_block(select(BC_rows(BC), BC["regime"] == ri))
    summ["pooled"] = f_block(BC_rows(BC))
    preds = {"start": p_start, "mid": p_mid, "end": p_end}
    return BC, summ, preds


# ------------------------------------------------------------------ main

def evaluate(model, sets: list, branch_dir: str, device: str, batch: int,
             max_eps: int) -> tuple:
    """-> (report dict, cases dict for cases.npz, branch_cases dict)."""
    per = []
    wid = 0
    rep = {"sets": {}, "kread": {}, "effector": {}, "forecast": {},
           "openloop": {}}
    with torch.no_grad():
        for si, (name, d) in enumerate(sets):
            r = eval_set(model, si, d, device, batch, max_eps, wid)
            wid = r["next_wid"]
            per.append(r)
            rep["sets"][name] = {
                "dir": d, "episodes": r["n_episodes"], "frames": r["frames"],
                "cases": int(r["cases"]["t"].size),
                "seconds": round(r["seconds"], 2),
                "episodes_per_s": round(r["n_episodes"] / r["seconds"], 3),
                "frames_per_s": round(r["frames"] / r["seconds"], 1)}
            rep["kread"][name] = kread_report(r["kread"]["err"])
            rep["effector"][name] = {
                "xz_err": err_block(r["effector"]["err"]),
                "latched_acc": float(r["effector"]["latched_ok"].mean())}
            rep["forecast"][name] = forecast_report(r["cases"])
            rep["openloop"][name] = openloop_report(
                r["openloop"], r["ol_skipped_shake"], r["ol_skipped_short"])
            print(f"{name}: {r['n_episodes']} episodes, {r['frames']} frames, "
                  f"{r['seconds']:.1f} s", flush=True)
        t0 = time.time()
        BC, bsum, _preds = eval_branch(model, branch_dir, device, batch)
        bsum["seconds"] = round(time.time() - t0, 2)
    allc = concat_cases([r["cases"] for r in per])
    for k in ("pred_xz", "err", "set_id", "close_pair"):
        allc[k] = np.concatenate([r["cases"][k] for r in per])
    rep["forecast"]["pooled"] = forecast_report(allc)
    C = dict(allc)
    for k in ("set_id", "episode", "t", "obj", "colour", "err"):
        C[f"kread_{k}"] = np.concatenate([r["kread"][k] for r in per])
    for k in ("set_id", "episode", "obj", "cmd", "steps", "err"):
        C[f"ol_{k}"] = np.concatenate([r["openloop"][k] for r in per])
    C["set_names"] = np.array([n for n, _ in sets])
    C["set_dirs"] = np.array([d for _, d in sets])
    rep["kread"]["pooled"] = kread_report(C["kread_err"])
    rep["openloop"]["pooled"] = openloop_report(
        {k: C[f"ol_{k}"] for k in ("cmd", "err")},
        sum(r["ol_skipped_shake"] for r in per),
        sum(r["ol_skipped_short"] for r in per))
    rep["branch"] = bsum
    return rep, C, BC


def write_outputs(out: str, rep: dict, C: dict, BC: dict) -> None:
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "cases.npz"), **C)
    np.savez_compressed(os.path.join(out, "branch_cases.npz"), **BC)
    with open(os.path.join(out, "eval.json"), "w") as f:
        json.dump(rep, f, indent=1)


def load_npz(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    from toy_wm.wm.model import load_checkpoint
    p = argparse.ArgumentParser(description="world-model evaluator")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--sets", required=True, help="name:DIR[,name:DIR...]")
    p.add_argument("--branch", required=True, help="E-branch directory")
    p.add_argument("--device", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--max-episodes-per-set", type=int, required=True,
                   help="first N episodes of each set (0 = all)")
    p.add_argument("--out", required=True, help="output directory")
    a = p.parse_args()
    if a.batch < 1 or a.max_episodes_per_set < 0:
        p.error("--batch >= 1 and --max-episodes-per-set >= 0")
    if os.path.exists(os.path.join(a.out, "eval.json")):
        sys.exit(f"{a.out}/eval.json exists; refusing to overwrite")
    sets = parse_sets(a.sets)
    model, ck = load_checkpoint(a.ckpt, a.device)
    t0 = time.time()
    rep, C, BC = evaluate(model, sets, a.branch, a.device, a.batch,
                          a.max_episodes_per_set)
    secs = time.time() - t0
    eps = sum(s["episodes"] for s in rep["sets"].values())
    frames = sum(s["frames"] for s in rep["sets"].values())
    head = {"argv": sys.argv, "ckpt": a.ckpt,
            "ckpt_meta": {"variant": ck["config"]["variant"],
                          "seed": ck["seed"], "corpora": ck["corpora"],
                          "step": ck["step"]},
            "device": a.device, "batch": a.batch,
            "max_episodes_per_set": a.max_episodes_per_set,
            "definitions": definitions(),
            "timing": {"seconds": round(secs, 2), "episodes": eps,
                       "frames_encoded": frames + rep["branch"]["n_anchors"],
                       "episodes_per_s": round(eps / secs, 3)}}
    rep = {**head, **rep}
    write_outputs(a.out, rep, C, BC)
    print(f"{eps} episodes, {frames} frames + {rep['branch']['n_anchors']} "
          f"branch anchors in {secs:.1f} s ({eps / secs:.2f} episodes/s)")
    print("\n".join(summary_lines(rep)))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
