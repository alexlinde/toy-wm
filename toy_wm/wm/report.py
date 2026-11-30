"""What the world-model evaluator reports: pure functions of the per-case
arrays (toy_wm/wm/evaluate.py), no model and no files. `kread` = the read-out
of the current frame; F-i / F-ii = does the forecast change with the actions
by as much as the truth does (F-i: where the truth differs, F-ii: where it
does not)."""

import numpy as np

from toy_wm.wm.state import CHUNK
from toy_wm.wm.windows import (CONTACT_U, DISTINCT_U, F_I_TOL, F_II_TOL,
                               HIT_RADII, HORIZONS, IDENTITY_SEP_U, MOVED_U,
                               REGIMES, SAME_U, STRIDE, forecast_stats,
                               identity_stats, select)

MAX_APPS = 6                      # forecast length: 6 chunks = 48 steps
READ_HIT_U = 1.0                  # current-frame read-out counted as a hit
CLOSE_LO_U = 6.0                  # close-pair identity: ends 6..16 u apart
CLOSE_HI_U = 16.0
OPENLOOP_RADII = (3.0, 5.0)
RANK_MARGIN_U = 2.0               # Hit@1 only where true top >= runner-up + 2


BRANCH_ROW_KEYS = ("anchor", "alt", "obj", "colour", "set_id", "regime",
                   "heldout", "true_end", "pred_end", "true_mid", "pred_mid",
                   "true_b0_end", "pred_b0_end", "true_diff", "pred_diff",
                   "fi_gap", "obj_distinct", "anchor_distinct", "anchor_same",
                   "fi_hit", "fii_hit")


def BC_rows(BC: dict) -> dict:
    """The per-row part of a branch_cases dict."""
    return {k: BC[k] for k in BRANCH_ROW_KEYS}


def f_block(bc: dict) -> dict:
    """F-i / F-ii counts over branch rows (any selection)."""
    fi_num = int((bc["fi_hit"] & bc["obj_distinct"]).sum())
    fi_den = int(bc["obj_distinct"].sum())
    o0 = bc["obj"] == 0
    fii_num = int((bc["fii_hit"] & bc["anchor_same"] & o0).sum())
    fii_den = int((bc["anchor_same"] & o0).sum())
    return {"f_i": _ratio(fi_num, fi_den), "f_ii": _ratio(fii_num, fii_den)}


def _ratio(num: int, den: int) -> dict:
    return {"num": int(num), "den": int(den),
            "rate": (num / den) if den else None}


def err_block(e: np.ndarray) -> dict:
    e = np.asarray(e, dtype=np.float64)
    if not e.size:
        return {"n": 0, "median": None, "p90": None, "max": None}
    return {"n": int(e.size), "median": float(np.median(e)),
            "p90": float(np.percentile(e, 90)), "max": float(e.max())}


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size)
    xs = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a: np.ndarray, b: np.ndarray):
    """Spearman rank correlation (average ranks); None if either side is
    constant."""
    ra, rb = _ranks(np.asarray(a, float)), _ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def ranking(true_disp: np.ndarray, pred_disp: np.ndarray) -> dict:
    """Hit@1 (forecast argmax = true argmax) on anchors whose true top is
    >= RANK_MARGIN_U above the true runner-up; mean per-anchor Spearman
    over the five alternatives (anchors with a constant side skipped)."""
    n = true_disp.shape[0]
    hits, eligible, rhos = 0, 0, []
    for i in range(n):
        s = np.sort(true_disp[i])
        if s[-1] - s[-2] >= RANK_MARGIN_U:
            eligible += 1
            hits += int(np.argmax(pred_disp[i]) == np.argmax(true_disp[i]))
        r = spearman(true_disp[i], pred_disp[i])
        if r is not None:
            rhos.append(r)
    return {"hit_at_1": _ratio(hits, eligible),
            "spearman_mean": float(np.mean(rhos)) if rhos else None,
            "spearman_anchors": len(rhos), "anchors": int(n),
            "margin_u": RANK_MARGIN_U}


def _identity(c: dict, flag: str) -> dict:
    c2 = dict(c)
    c2["identity_ok_window"] = c[flag]
    return identity_stats(c2, c["pred_xz"])


def forecast_block(c: dict) -> dict:
    s = forecast_stats(c, c["pred_xz"])
    s["identity"] = _identity(c, "identity_ok_window")
    s["identity_close_pair"] = _identity(c, "close_pair")
    return s


def forecast_report(c: dict) -> dict:
    """Per horizon: the rows without a shake, the shake windows, and the
    former by regime and by pairing."""
    out = {}
    for h in HORIZONS:
        ch = select(c, c["h"] == h)
        keep = select(ch, ~ch["shake_excluded"])
        out[str(h)] = {
            "no_shake": forecast_block(keep),
            "shake_windows": forecast_block(select(ch, ch["shake_excluded"])),
            "by_regime": {r: forecast_block(select(keep, keep["regime"] == i))
                          for i, r in enumerate(REGIMES)},
            "by_pairing": {
                "trained": forecast_block(select(keep, ~keep["heldout"])),
                "heldout": forecast_block(select(keep, keep["heldout"]))},
        }
    return out


def kread_report(err: np.ndarray) -> dict:
    e = np.asarray(err, dtype=np.float64)
    blk = err_block(e)
    blk["hit"] = _ratio(int((e <= READ_HIT_U).sum()), int(e.size))
    return blk


def openloop_report(ol: dict, skipped_shake: int, skipped_short: int) -> dict:
    out = {"skipped_shake_episodes": int(skipped_shake),
           "skipped_short_episodes": int(skipped_short)}
    for name, m in (("commanded", ol["cmd"].astype(bool)),
                    ("all_objects", np.ones(ol["err"].size, bool))):
        e = ol["err"][m]
        blk = err_block(e)
        for r in OPENLOOP_RADII:
            blk[f"hit_{r:g}u"] = _ratio(int((e <= r).sum()), int(e.size))
        out[name] = blk
    return out


def close_pair_flags(cases: dict) -> np.ndarray:
    """Per case: the window's two true objects END CLOSE_LO_U..CLOSE_HI_U
    apart (both inclusive). Rows of a window must both be present."""
    n = cases["window_id"].size
    out = np.zeros(n, bool)
    if n == 0:
        return out
    order = np.lexsort((cases["obj"], cases["window_id"]))
    a, b = order[0::2], order[1::2]
    if order.size % 2 or np.any(cases["window_id"][a]
                                != cases["window_id"][b]):
        raise ValueError("close_pair_flags: rows do not pair by window")
    d = np.linalg.norm(cases["end_xz"][a] - cases["end_xz"][b], axis=1)
    f = (d >= CLOSE_LO_U) & (d <= CLOSE_HI_U)
    out[a] = f
    out[b] = f
    return out


def summary_lines(rep: dict) -> list:
    """The headline rates, for printing."""
    def pct(x):
        return "-" if x["rate"] is None else \
            f"{100 * x['rate']:.1f}% of {x['den']}"
    out = [f"{nm}: current frame within {READ_HIT_U:g} u {pct(k['hit'])}"
           for nm, k in rep["kread"].items()]
    for h, r in rep["forecast"]["pooled"].items():
        for cls in ("moved", "still"):
            b = r["no_shake"][cls]
            out.append(f"after {h} steps, {cls} objects: n {b['n']}, within "
                       f"2 u {b['hit']['2.0']}, median error "
                       f"{b['err']['median']}")
    b = rep["branch"]["pooled"]
    out.append(f"another action sequence: its effect within {F_I_TOL:g} u "
               f"{pct(b['f_i'])}; none where there is none "
               f"{pct(b['f_ii'])}")
    return out


def definitions() -> dict:
    return {"stride": STRIDE, "horizons": list(HORIZONS), "chunk": CHUNK,
            "max_apps": MAX_APPS, "moved_u": MOVED_U,
            "identity_sep_u": IDENTITY_SEP_U,
            "close_pair_u": [CLOSE_LO_U, CLOSE_HI_U], "contact_u": CONTACT_U,
            "hit_radii": list(HIT_RADII), "distinct_u": DISTINCT_U,
            "same_u": SAME_U, "f_i_tol": F_I_TOL, "f_ii_tol": F_II_TOL,
            "openloop_radii": list(OPENLOOP_RADII),
            "rank_margin_u": RANK_MARGIN_U, "regimes": list(REGIMES),
            "notes": "F-i / F-ii pooled over b1-b4; close-pair identity: ends 6..16 u inclusive; ranking "
                     "forecast displacement is from the model's own read-out "
                     "of the anchor frame; open loop skips episodes with any "
                     "shake impulse"}
