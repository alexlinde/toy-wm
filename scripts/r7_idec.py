"""R7 Phase 0 "I-dec": is the signed F2 endgame error decodable from the
TRAINED representations the R6 policy acts on?

H1: the frozen R6 base cond vector (a) and the R6 RL critic encoder (b)
discard the fine endgame error (final target x - goal x, signed, units
== render px) that a fresh pixel model (c, control) recovers.

Label per frame: err = x_final_target - goal_x from priv_state (EVAL-ONLY
label, never an input). Final target = the F2 goal whose conjunctive stage
completes LAST (or never) under toy_wm.eval.truth.ConjunctiveTracker; the
episode's stage array is 255 for policy rollouts, so the tracker is rerun
over priv_state. Endgame frames = frames after the first stage completion
with |err| <= endgame_max. The verdict is the pure function `verdict`.
"""

import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np

from toy_wm.world.constants import CONSTANTS

RATIO_BAR = 2.0
CONTROL_WEAK_U = 1.0
BAND_LO, BAND_HI = 2.0, 5.0


# ----------------------------------------------------------- pure pieces

def verdict(band_a: list, band_b: list, band_ctrl: list) -> dict:
    """Pre-registered verdict. Inputs: per-seed band MAEs (u) of extractor
    a (base cond), b (critic encoder), control. ratio_x = median(x) /
    median(control)."""
    mc = float(np.median(band_ctrl))
    ra = float(np.median(band_a)) / mc
    rb = float(np.median(band_b)) / mc
    if ra >= RATIO_BAR and rb >= RATIO_BAR:
        label = "H1_LIVE"
    elif ra < RATIO_BAR and rb < RATIO_BAR:
        label = "H1_DEAD"
    else:
        label = "MIXED"
    return {"ratio_a": ra, "ratio_b": rb, "control_band_mae": mc,
            "label": label, "CONTROL_WEAK": bool(mc > CONTROL_WEAK_U)}


def scene_is_val(scene_id: str, split_seed: int, val_pct: int) -> bool:
    h = hashlib.sha256(f"{split_seed}/{scene_id}".encode()).digest()
    return int.from_bytes(h[:4], "big") % 100 < val_pct


def endgame_labels(priv: np.ndarray, goals: list, endgame_max: float):
    """-> (frame_idx [n] int, err [n] float) or None if no stage ever
    completes. priv [T+1,12]; goals [[target_idx, goal_x], ...]."""
    from toy_wm.eval.truth import ConjunctiveTracker
    trk = ConjunctiveTracker(CONSTANTS, tuple((int(t), float(g))
                                              for t, g in goals))
    for t in range(1, priv.shape[0]):
        trk.update(priv[t])
    done = trk.stage_done_t
    if max(done) < 0:
        return None
    first_t = min(d for d in done if d >= 0)
    # never-done counts as last; ties among done goals are ambiguous -> skip
    key = [d if d >= 0 else 10 ** 9 for d in done]
    if sorted(key)[0] == sorted(key)[1]:
        return None
    k = int(np.argmax(key))
    tidx, gx = goals[k]
    x = priv[:, 2 + 5 * int(tidx)].astype(np.float64)
    err = x - float(gx)
    idx = np.arange(priv.shape[0])
    # stage_done_t is the update index t (frame t+1 holds the post-step
    # state); endgame frames are those strictly after the first completion
    sel = (idx >= first_t + 1) & (idx >= 1) & (np.abs(err) <= endgame_max)
    return idx[sel], err[sel]


def metrics(pred: np.ndarray, err: np.ndarray, tol: float) -> dict:
    ae = np.abs(pred - err)
    band = (np.abs(err) >= BAND_LO) & (np.abs(err) <= BAND_HI)
    out = {"n_all": int(len(err)), "n_band": int(band.sum()),
           "mae_all": float(ae.mean()),
           "mae_band": float(ae[band].mean()) if band.any() else float("nan"),
           "p90_band": float(np.percentile(ae[band], 90))
           if band.any() else float("nan")}
    if band.any():
        t = np.abs(err[band]) <= tol
        p = np.abs(pred[band]) <= tol
        tpr = float(p[t].mean()) if t.any() else float("nan")
        tnr = float((~p[~t]).mean()) if (~t).any() else float("nan")
        out["balacc_band"] = float(np.nanmean([tpr, tnr]))
        out["n_band_in_tol"] = int(t.sum())
    else:
        out["balacc_band"] = float("nan")
        out["n_band_in_tol"] = 0
    return out


# ----------------------------------------------------------- data

def load_frames(dirs: list, endgame_max: float, split_seed: int,
                val_pct: int) -> dict:
    from toy_wm.data.schema import read_episode
    keys = ("obs_t", "obs_tm1", "proprio", "err")
    acc = {s: {k: [] for k in keys} for s in ("train", "val")}
    scenes = {"train": set(), "val": set()}
    n_eps = {"train": 0, "val": 0}
    n_skip = 0
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            arrays, meta = read_episode(f)
            sc = meta["scene"]
            if "goals" not in sc or len(sc["goals"]) != 2:
                raise ValueError(f"{f}: not an F2 two-goal scene")
            lab = endgame_labels(arrays["priv_state"], sc["goals"],
                                 endgame_max)
            if lab is None:
                n_skip += 1
                continue
            idx, err = lab
            if len(idx) == 0:
                n_skip += 1
                continue
            split = "val" if scene_is_val(sc["scene_id"], split_seed,
                                          val_pct) else "train"
            scenes[split].add(sc["scene_id"])
            n_eps[split] += 1
            a = acc[split]
            a["obs_t"].append(arrays["obs"][idx])
            a["obs_tm1"].append(arrays["obs"][idx - 1])
            a["proprio"].append(arrays["proprio"][idx])
            a["err"].append(err.astype(np.float32))
    out = {}
    for s in acc:
        out[s] = {k: np.concatenate(v) for k, v in acc[s].items()}
    out["info"] = {"episodes": n_eps, "skipped_episodes": n_skip,
                   "scenes": {s: len(v) for s, v in scenes.items()},
                   "scene_overlap": len(scenes["train"] & scenes["val"])}
    return out


# ----------------------------------------------------------- features

def _torch():
    import torch
    return torch


def _prep(split: dict, sl, dev):
    from toy_wm.train.dataset import norm_pixels, norm_proprio
    torch = _torch()
    ot = norm_pixels(torch.from_numpy(split["obs_t"][sl]).to(dev))
    op = norm_pixels(torch.from_numpy(split["obs_tm1"][sl]).to(dev))
    pr = norm_proprio(torch.from_numpy(split["proprio"][sl]).to(dev))
    return ot, op, pr


def extract(trunk_fn, split: dict, dev: str, bs: int) -> np.ndarray:
    torch = _torch()
    outs = []
    n = len(split["err"])
    with torch.no_grad():
        for s in range(0, n, bs):
            ot, op, pr = _prep(split, slice(s, s + bs), dev)
            outs.append(trunk_fn(ot, op, pr).cpu().numpy())
    return np.concatenate(outs)


def base_extractor(path: str, dev: str):
    from toy_wm.rl.base import load_base_model
    model, _, _ = load_base_model(path, dev)

    def fn(ot, op, pr):
        feats = model.trunk(ot, op, pr)
        return model._cond(feats, None, None, None, None, False)
    return fn


def critic_extractor(path: str, dev: str):
    from toy_wm.rl.trainer import CKPT_KIND, build_agent
    torch = _torch()
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck.get("kind") != CKPT_KIND:
        raise ValueError(f"{path} is not an R6 RL checkpoint")
    agent = build_agent(ck["agent_meta"], dev)
    agent.critic.load_state_dict(ck["critic"])
    agent.eval()

    def fn(ot, op, pr):
        return agent.critic.encode(ot, op, pr)[0]
    return fn


# ----------------------------------------------------------- probes

def fit_linear(ftr, ytr, fva, ridge: float):
    torch = _torch()
    X = torch.from_numpy(ftr).double()
    X1 = torch.cat([X, torch.ones(len(X), 1, dtype=torch.double)], 1)
    A = X1.T @ X1 + ridge * torch.eye(X1.shape[1], dtype=torch.double)
    w = torch.linalg.solve(A, X1.T @ torch.from_numpy(ytr).double())
    V = torch.from_numpy(fva).double()
    V1 = torch.cat([V, torch.ones(len(V), 1, dtype=torch.double)], 1)
    return (V1 @ w).numpy()


def fit_mlp(ftr, ytr, fva, seed: int, epochs: int, lr: float, bs: int,
            hidden: int, dev: str):
    torch = _torch()
    nn = torch.nn
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(ftr.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X = torch.from_numpy(ftr).to(dev)
    Y = torch.from_numpy(ytr).to(dev)
    g = torch.Generator().manual_seed(seed)
    steps = epochs * ((len(X) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g).to(dev)
        for s in range(0, len(X), bs):
            b = perm[s:s + bs]
            loss = ((net(X[b]).squeeze(-1) - Y[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        return net(torch.from_numpy(fva).to(dev)).squeeze(-1).cpu().numpy()


def run_probes(ftr, ytr, fva, yva, args, seed: int, scale: float) -> dict:
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fva = (ftr - mu) / sd, (fva - mu) / sd
    yn = (ytr / scale).astype(np.float32)
    res = {}
    for name, pred in (
        ("linear", fit_linear(ftr, yn, fva, args.ridge)),
        ("mlp", fit_mlp(ftr.astype(np.float32), yn, fva.astype(np.float32),
                        seed, args.probe_epochs, args.probe_lr,
                        args.probe_bs, args.probe_hidden, args.device)),
    ):
        res[name] = metrics(pred * scale, yva, CONSTANTS.tol_success)
    best = min(res, key=lambda k: res[k]["mae_band"])
    res["best"] = best
    return res


def run_control(tr, va, args, seed: int, scale: float) -> dict:
    """Fresh Trunk (base architecture) + MLP head, trained end-to-end."""
    from toy_wm.train.trunk import Trunk
    torch = _torch()
    nn = torch.nn
    dev = args.device
    torch.manual_seed(seed)
    trunk = Trunk(num_kp=args.num_kp, cond_dim=args.cond_dim,
                  variant="ssm").to(dev)
    head = nn.Sequential(nn.Linear(args.cond_dim, args.probe_hidden),
                         nn.ReLU(),
                         nn.Linear(args.probe_hidden, 1)).to(dev)
    params = list(trunk.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=args.control_lr)
    n = len(tr["err"])
    steps = args.control_epochs * ((n + args.control_bs - 1) // args.control_bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y = torch.from_numpy((tr["err"] / scale).astype(np.float32)).to(dev)
    g = torch.Generator().manual_seed(seed)
    for _ in range(args.control_epochs):
        perm = torch.randperm(n, generator=g).numpy()
        for s in range(0, n, args.control_bs):
            b = np.sort(perm[s:s + args.control_bs])
            ot, op, pr = _prep(tr, b, dev)
            pred = head(trunk(ot, op, pr)["cond"]).squeeze(-1)
            loss = ((pred - y[torch.from_numpy(b).to(dev)]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    trunk.eval()
    head.eval()
    preds = extract(lambda a, b_, c: head(trunk(a, b_, c)["cond"]), va, dev,
                    args.batch)
    return metrics(preds[:, 0] * scale, va["err"], CONSTANTS.tol_success)


# ----------------------------------------------------------- main

def expand(globs: list) -> list:
    out = []
    for g in globs:
        out += sorted(p for p in glob.glob(g) if os.path.isdir(p))
    return sorted(set(out))


def med(rows: list, key: str) -> float:
    return float(np.median([r[key] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-globs", nargs="+", required=True)
    ap.add_argument("--base-ckpts", nargs=3, required=True)
    ap.add_argument("--critic-ckpts", nargs=3, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--val-pct", type=int, required=True)
    ap.add_argument("--endgame-max", type=float, required=True)
    ap.add_argument("--err-scale", type=float, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--ridge", type=float, required=True)
    ap.add_argument("--probe-epochs", type=int, required=True)
    ap.add_argument("--probe-lr", type=float, required=True)
    ap.add_argument("--probe-bs", type=int, required=True)
    ap.add_argument("--probe-hidden", type=int, required=True)
    ap.add_argument("--control-epochs", type=int, required=True)
    ap.add_argument("--control-lr", type=float, required=True)
    ap.add_argument("--control-bs", type=int, required=True)
    ap.add_argument("--num-kp", type=int, required=True)
    ap.add_argument("--cond-dim", type=int, required=True)
    ap.add_argument("--torch-threads", type=int, required=True)
    ap.add_argument("--max-train-frames", type=int, required=True,
                    help="0 = no cap; else uniform subsample of train")
    args = ap.parse_args()
    torch = _torch()
    torch.set_num_threads(args.torch_threads)
    t0 = time.time()

    dirs = expand(args.data_globs)
    data = load_frames(dirs, args.endgame_max, args.split_seed, args.val_pct)
    tr, va = data["train"], data["val"]
    if args.max_train_frames and len(tr["err"]) > args.max_train_frames:
        rng = np.random.RandomState(args.seed)
        sel = np.sort(rng.choice(len(tr["err"]), args.max_train_frames,
                                 replace=False))
        tr = {k: v[sel] for k, v in tr.items()}
    band_va = (np.abs(va["err"]) >= BAND_LO) & (np.abs(va["err"]) <= BAND_HI)
    band_tr = (np.abs(tr["err"]) >= BAND_LO) & (np.abs(tr["err"]) <= BAND_HI)
    counts = {"n_dirs": len(dirs), "n_train": int(len(tr["err"])),
              "n_val": int(len(va["err"])),
              "n_train_band": int(band_tr.sum()),
              "n_val_band": int(band_va.sum()),
              "val_band_in_tol": int((np.abs(va["err"][band_va])
                                      <= CONSTANTS.tol_success).sum()),
              **data["info"]}
    print("data", json.dumps(counts), flush=True)

    result = {"counts": counts, "args": vars(args),
              "tol_success": CONSTANTS.tol_success, "extractors": {}}
    for name, paths, mk in (("a_base_cond", args.base_ckpts, base_extractor),
                            ("b_critic_enc", args.critic_ckpts,
                             critic_extractor)):
        rows = []
        for i, p in enumerate(paths):
            fn = mk(p, args.device)
            ftr = extract(fn, tr, args.device, args.batch)
            fva = extract(fn, va, args.device, args.batch)
            r = run_probes(ftr, tr["err"], fva, va["err"], args, args.seed + i,
                           args.err_scale)
            best = r[r["best"]]
            rows.append({"ckpt": p, "probes": {k: r[k] for k in
                                                ("linear", "mlp")},
                         "best": r["best"], **best})
            print(name, i, r["best"], {k: round(v, 3) if isinstance(v, float)
                                       else v for k, v in best.items()},
                  f"t={time.time() - t0:.0f}s", flush=True)
        result["extractors"][name] = {
            "per_seed": rows,
            "median": {k: med(rows, k) for k in
                       ("mae_all", "mae_band", "p90_band", "balacc_band")}}
    rows = []
    for i in range(3):
        m = run_control(tr, va, args, args.seed + 100 + i, args.err_scale)
        rows.append({"train_seed": args.seed + 100 + i, **m})
        print("control", i, {k: round(v, 3) if isinstance(v, float) else v
                             for k, v in m.items()},
              f"t={time.time() - t0:.0f}s", flush=True)
    result["extractors"]["c_control"] = {
        "per_seed": rows,
        "median": {k: med(rows, k) for k in
                   ("mae_all", "mae_band", "p90_band", "balacc_band")}}
    ex = result["extractors"]
    result["verdict"] = verdict(
        [r["mae_band"] for r in ex["a_base_cond"]["per_seed"]],
        [r["mae_band"] for r in ex["b_critic_enc"]["per_seed"]],
        [r["mae_band"] for r in ex["c_control"]["per_seed"]])
    result["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print("verdict", json.dumps(result["verdict"]), flush=True)


if __name__ == "__main__":
    main()
