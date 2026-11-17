"""Evaluation windows, cases and the design §6 arithmetic (R9 design §5-§6).

Model-free and shared: the floors read (toy_wm/wm/floors.py) and the model
evaluator use exactly these definitions.

A WINDOW of an episode with T actions is (t, h): anchor t in 0, STRIDE,
2*STRIDE, ... and horizon h in HORIZONS with t + h <= T. A CASE is
(window, object). All truth comes from the stored `priv_state` (EVALUATION
SIDE ONLY; it never enters a model input) and proprioception.

Per case (one row each, numpy arrays in a dict, see CASE_KEYS):
  episode, window_id, t, h, obj, colour, heldout,
  start_xz, end_xz      true object (x, z) at t and t + h, world units;
  disp                  Euclidean |end - start| in (x, z);
  moved                 disp >= MOVED_U (else "still");
  shake_excluded        a shake impulse at a step s with t <= s < t + h
                        (impulses are applied before the world step at s);
  regime                REGIMES index: carry = latched at t and at t + h;
                        release = latched at t, not at t + h; contact = not
                        latched at t and min effector-centre to object-centre
                        distance at t <= CONTACT_U; free otherwise
                        (a WINDOW property, equal for both objects);
  v_start               true object (vx, vz) at t, u/s (constant-velocity
                        floor only);
  identity_ok_window    the two true objects END >= IDENTITY_SEP_U apart;
  err_persist           persistence floor error = disp;
  err_cv                |start + v_start * h * STEP_S - end|.
"""
import numpy as np

from toy_wm.wm.state import object_v_frames, object_xz_frames
from toy_wm.world.constants import CONSTANTS

STRIDE = 4
HORIZONS = (8, 16, 32, 48)
MOVED_U = 2.0
IDENTITY_SEP_U = 6.0
CONTACT_U = 8.0
STEP_S = CONSTANTS.control_dt()          # one control step, seconds (1/15)

REGIMES = ("free", "contact", "carry", "release")
REGIME_ID = {r: i for i, r in enumerate(REGIMES)}

# §6 hit radii reported for every horizon (bars: A-i moved 2 / still 1;
# A-ii moved 3 / still 1.5; 5 u is the task tolerance, for scale)
HIT_RADII = (1.0, 1.5, 2.0, 3.0, 5.0)

# E-branch (§6 F-i / F-ii)
DISTINCT_U = 3.0      # some object's true end differs from b0's by >= this
SAME_U = 1.0          # every object's true end differs by < this
F_I_TOL = 3.0         # forecast difference within this of the true one
F_II_TOL = 1.5        # forecast difference under this

CASE_KEYS = ("episode", "window_id", "t", "h", "obj", "colour", "heldout",
             "start_xz", "end_xz", "disp", "moved", "shake_excluded",
             "regime", "v_start", "identity_ok_window", "err_persist",
             "err_cv")


def episode_paths(d: str) -> list:
    """The episode .npz files of a collection directory, sorted by file
    name (= content-hash id): the episode index order every R9 reader
    uses. Raises when there are none."""
    import glob
    import os
    paths = sorted(glob.glob(os.path.join(d, "*.npz")))
    if not paths:
        raise FileNotFoundError(f"no episode .npz files in {d!r}")
    return paths


def parse_sets(spec: str) -> list:
    """'name:DIR[,name:DIR...]' -> [(name, DIR)]; names unique."""
    out = []
    for part in spec.split(","):
        name, sep, d = part.partition(":")
        if not sep or not name or not d:
            raise ValueError(f"bad set spec {part!r} (want name:DIR)")
        out.append((name, d))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate set names in {spec!r}")
    return out


def window_anchors(T: int) -> list:
    """[(t, h)] for an episode with T actions: t = 0, STRIDE, ...; h in
    HORIZONS; t + h <= T. Ordered by t then h."""
    if T < 0:
        raise ValueError(f"window_anchors: T = {T}")
    return [(t, h) for t in range(0, T + 1, STRIDE) for h in HORIZONS
            if t + h <= T]


def shake_steps(meta: dict) -> list:
    """Sorted control steps at which a shake impulse was applied in this
    episode ([] when the episode has no shake). A driver-phase schedule
    (takeover demos: the impulses precede the recorded segment) is
    refused; no evaluation set holds one."""
    if "shake" not in meta:
        return []
    sh = meta["shake"]
    if sh.get("phase") == "driver":
        raise ValueError("shake_steps: driver-phase shake schedule "
                         "(takeover episode) is not an evaluation episode")
    return sorted(int(ev["t"]) for ev in sh["schedule"])


def anchor_regime(latched_t: float, eff_xz: np.ndarray,
                  obj_xz: np.ndarray) -> str:
    """Regime judged at one frame (E-branch anchors): carry = latched;
    contact = not latched and min effector-object centre distance <=
    CONTACT_U; free otherwise. eff_xz [2], obj_xz [n_obj, 2]."""
    if latched_t > 0.5:
        return "carry"
    d = np.linalg.norm(np.asarray(obj_xz, dtype=np.float64)
                       - np.asarray(eff_xz, dtype=np.float64)[None], axis=1)
    return "contact" if float(d.min()) <= CONTACT_U else "free"


def window_regime(latched_t: float, latched_th: float, eff_xz: np.ndarray,
                  obj_xz: np.ndarray) -> str:
    """Regime of window (t, h): carry / release from the latch at t and
    t + h, else contact / free from the anchor frame."""
    if latched_t > 0.5:
        return "carry" if latched_th > 0.5 else "release"
    return anchor_regime(latched_t, eff_xz, obj_xz)


def episode_cases(arrays: dict, meta: dict, episode: int,
                  window_id0: int) -> dict:
    """All cases of one episode (rows ordered by window, then object).
    `episode` is the caller's episode index; window ids start at
    window_id0 and are unique per (t, h)."""
    sc = meta["scene"]
    n_obj = len(sc["objects"])
    if n_obj != 2:
        raise ValueError(f"episode_cases: {n_obj} objects, expected 2")
    T = int(meta["T"])
    if arrays["actions"].shape[0] != T:
        raise ValueError(f"episode_cases: meta T {T} != actions "
                         f"{arrays['actions'].shape[0]}")
    rows = T + 1
    xz = object_xz_frames(arrays, n_obj, rows).astype(np.float64)
    vel = object_v_frames(arrays, n_obj, rows).astype(np.float64)
    prop = np.asarray(arrays["proprio"], dtype=np.float64)
    if prop.shape != (rows, 4):
        raise ValueError(f"episode_cases: proprio shape {prop.shape}")
    colours = [int(o["color_idx"]) for o in sc["objects"]]
    heldout = bool(meta["heldout"])
    shakes = np.array(shake_steps(meta), dtype=np.int64)

    out = {k: [] for k in CASE_KEYS}
    wid = window_id0
    for t, h in window_anchors(T):
        start = xz[t]
        end = xz[t + h]
        reg = REGIME_ID[window_regime(prop[t, 3], prop[t + h, 3],
                                      prop[t, :2], start)]
        shk = bool(np.any((shakes >= t) & (shakes < t + h)))
        id_ok = bool(np.linalg.norm(end[0] - end[1]) >= IDENTITY_SEP_U)
        for i in range(n_obj):
            disp = float(np.linalg.norm(end[i] - start[i]))
            cv = start[i] + vel[t, i] * (h * STEP_S)
            out["episode"].append(episode)
            out["window_id"].append(wid)
            out["t"].append(t)
            out["h"].append(h)
            out["obj"].append(i)
            out["colour"].append(colours[i])
            out["heldout"].append(heldout)
            out["start_xz"].append(start[i])
            out["end_xz"].append(end[i])
            out["disp"].append(disp)
            out["moved"].append(disp >= MOVED_U)
            out["shake_excluded"].append(shk)
            out["regime"].append(reg)
            out["v_start"].append(vel[t, i])
            out["identity_ok_window"].append(id_ok)
            out["err_persist"].append(disp)
            out["err_cv"].append(float(np.linalg.norm(cv - end[i])))
        wid += 1
    return _as_arrays(out)


_DTYPES = {"episode": np.int64, "window_id": np.int64, "t": np.int64,
           "h": np.int64, "obj": np.int64, "colour": np.int64,
           "heldout": bool, "start_xz": np.float64, "end_xz": np.float64,
           "disp": np.float64, "moved": bool, "shake_excluded": bool,
           "regime": np.int64, "v_start": np.float64,
           "identity_ok_window": bool, "err_persist": np.float64,
           "err_cv": np.float64}
_WIDTH2 = ("start_xz", "end_xz", "v_start")


def _as_arrays(out: dict) -> dict:
    res = {}
    for k in CASE_KEYS:
        if k in _WIDTH2:
            res[k] = (np.asarray(out[k], dtype=_DTYPES[k]).reshape(-1, 2))
        else:
            res[k] = np.asarray(out[k], dtype=_DTYPES[k])
    return res


def concat_cases(parts: list) -> dict:
    """Concatenate case dicts (episode_cases outputs) row-wise."""
    if not parts:
        return _as_arrays({k: [] for k in CASE_KEYS})
    return {k: np.concatenate([p[k] for p in parts], axis=0)
            for k in CASE_KEYS}


def select(cases: dict, mask: np.ndarray) -> dict:
    """Rows of a case dict where mask is True."""
    mask = np.asarray(mask, dtype=bool)
    return {k: v[mask] for k, v in cases.items()}


def _pct(x: np.ndarray, q: float):
    return float(np.percentile(x, q)) if x.size else None


def error_summary(err: np.ndarray) -> dict:
    """n, median, p90 and mean of an error vector (None when empty)."""
    err = np.asarray(err, dtype=np.float64)
    return {"n": int(err.size), "median": _pct(err, 50.0),
            "p90": _pct(err, 90.0),
            "mean": float(err.mean()) if err.size else None}


def hit_rates(err: np.ndarray) -> dict:
    """{radius: fraction of errors <= radius} over HIT_RADII (None when
    empty). Keys are str(radius)."""
    err = np.asarray(err, dtype=np.float64)
    return {str(r): (float(np.mean(err <= r)) if err.size else None)
            for r in HIT_RADII}


def forecast_stats(cases: dict, pred_end_xz: np.ndarray) -> dict:
    """§6 position statistics for forecasts of the cases' end positions.
    pred_end_xz: [n_cases, 2] world units, row-aligned with `cases`. The
    caller selects the rows (horizon, set, shake exclusion, regime).
    Returns moved / still: n, hits at HIT_RADII, error median / p90 /
    mean; and the two floors on the moved cases for A-iv."""
    pred = np.asarray(pred_end_xz, dtype=np.float64)
    n = cases["end_xz"].shape[0]
    if pred.shape != (n, 2):
        raise ValueError(f"forecast_stats: pred shape {pred.shape}, "
                         f"expected [{n}, 2]")
    err = np.linalg.norm(pred - cases["end_xz"], axis=1)
    mv = cases["moved"]
    out = {}
    for name, m in (("moved", mv), ("still", ~mv)):
        out[name] = {"n": int(m.sum()), "hit": hit_rates(err[m]),
                     "err": error_summary(err[m])}
    out["floor_moved"] = {"persist": error_summary(cases["err_persist"][mv]),
                          "cv": error_summary(cases["err_cv"][mv])}
    return out


def identity_stats(cases: dict, pred_end_xz: np.ndarray) -> dict:
    """§6 A-iii on the cases' identity windows (true objects end >=
    IDENTITY_SEP_U apart). An object keeps identity when its forecast is
    nearer its own true end than the other object's. Returns per-object
    and per-window (both objects keep identity) rates. Rows of one window
    must both be present (pairs found by window_id)."""
    pred = np.asarray(pred_end_xz, dtype=np.float64)
    n = cases["end_xz"].shape[0]
    if pred.shape != (n, 2):
        raise ValueError(f"identity_stats: pred shape {pred.shape}, "
                         f"expected [{n}, 2]")
    sel = np.flatnonzero(cases["identity_ok_window"])
    order = sel[np.lexsort((cases["obj"][sel], cases["window_id"][sel]))]
    if order.size % 2:
        raise ValueError("identity_stats: an identity window lacks one of "
                         "its two object rows")
    a, b = order[0::2], order[1::2]
    if np.any(cases["window_id"][a] != cases["window_id"][b]) or np.any(
            cases["obj"][a] == cases["obj"][b]):
        raise ValueError("identity_stats: rows do not pair by window")
    te_a, te_b = cases["end_xz"][a], cases["end_xz"][b]
    ok_a = (np.linalg.norm(pred[a] - te_a, axis=1)
            < np.linalg.norm(pred[a] - te_b, axis=1))
    ok_b = (np.linalg.norm(pred[b] - te_b, axis=1)
            < np.linalg.norm(pred[b] - te_a, axis=1))
    nw = int(a.size)
    return {"n_windows": nw,
            "per_object": float(np.mean(np.concatenate([ok_a, ok_b])))
            if nw else None,
            "per_window": float(np.mean(ok_a & ok_b)) if nw else None}


def branch_pairs(true_b0: np.ndarray, true_alt: np.ndarray) -> dict:
    """Truth side of §6 F-i / F-ii for one alternative against b0.
    true_*: [N, n_obj, 2] end positions. Returns the true differences
    [N, n_obj, 2], their norms, the per-object distinct mask (norm >=
    DISTINCT_U), the per-anchor distinct mask (some object distinct) and
    the per-anchor same mask (every object < SAME_U)."""
    b0 = np.asarray(true_b0, dtype=np.float64)
    alt = np.asarray(true_alt, dtype=np.float64)
    if b0.shape != alt.shape or b0.ndim != 3 or b0.shape[2] != 2:
        raise ValueError(f"branch_pairs: shapes {b0.shape} {alt.shape}")
    d = alt - b0
    dn = np.linalg.norm(d, axis=2)
    obj_distinct = dn >= DISTINCT_U
    return {"diff": d, "diff_norm": dn, "obj_distinct": obj_distinct,
            "distinct": obj_distinct.any(axis=1),
            "same": (dn < SAME_U).all(axis=1)}


def branch_stats(true_b0: np.ndarray, true_alt: np.ndarray,
                 pred_b0: np.ndarray, pred_alt: np.ndarray) -> dict:
    """§6 F-i / F-ii for one alternative against b0 (all [N, n_obj, 2]).
    F-i: over (anchor, object) cases whose true difference is >=
    DISTINCT_U, hit when |forecast diff - true diff| <= F_I_TOL. F-ii:
    over SAME anchors, hit when every object's |forecast diff| <
    F_II_TOL (also reported per object)."""
    tp = branch_pairs(true_b0, true_alt)
    p0 = np.asarray(pred_b0, dtype=np.float64)
    pa = np.asarray(pred_alt, dtype=np.float64)
    if p0.shape != tp["diff"].shape or pa.shape != tp["diff"].shape:
        raise ValueError(f"branch_stats: pred shapes {p0.shape} {pa.shape}"
                         f", truth {tp['diff'].shape}")
    pd = pa - p0
    gap = np.linalg.norm(pd - tp["diff"], axis=2)
    od = tp["obj_distinct"]
    fi = gap[od] <= F_I_TOL
    pdn = np.linalg.norm(pd, axis=2)
    same = tp["same"]
    fii_obj = pdn[same] < F_II_TOL
    fii_anchor = fii_obj.all(axis=1) if same.any() else np.zeros(0, bool)
    return {
        "n_distinct_anchors": int(tp["distinct"].sum()),
        "n_distinct_cases": int(od.sum()),
        "f_i": float(fi.mean()) if fi.size else None,
        "f_i_hits": fi,
        "n_same_anchors": int(same.sum()),
        "f_ii": float(fii_anchor.mean()) if fii_anchor.size else None,
        "f_ii_per_object": float(fii_obj.mean()) if fii_obj.size else None,
    }
