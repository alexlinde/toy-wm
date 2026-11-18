"""R9 state-oracle probe (design amendment #11). AN EVALUATION REFERENCE, NOT A MODEL.

The adopted predictor (`step_wide`) with the image encoder replaced by an MLP
on the simulator's TRUE state (`priv_state`) of rows t and t-1. Read-out,
predictor, loss, optimiser, schedule, anchors and seeded batch draws are the
real model's (toy_wm/wm/model.py, dataset.py, train.py), by the same code.

This is the one scoped exception to the iron rule "priv_state is never a
model input" (R9 design #11, user's go 2026-11-18). Its limits: it is never a
model of record, gets no verdict, is not exported, drives nothing, and
supplies no labels or targets to any other model. Its checkpoints carry the
kind tag KIND below and do not load through toy_wm.wm.model.

usage:
  python r9d_oracle.py cache --demos DIR[@N],... --expect-anchors N --out FILE.pt     (true-state training data, no frames)
  python r9d_oracle.py train --data FILE.pt --steps N --seed K --batch B --lr LR --sup-every E --device D --threads N --log-every N --out DIR
  python r9d_oracle.py sheets --ckpt DIR/ckpt.pt --eval DIR/eval_play --sets play:DIR --n-sample N --n-worst N --seed K --out DIR
  python r9d_oracle.py eval  --ckpt DIR/ckpt.pt --sets name:DIR,... --branch DIR --max-episodes-per-set N --threads N --out DIR
"""

import argparse
import dataclasses
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from toy_wm.train.dataset import _colour_ids
from toy_wm.wm import evaluate as EV
from toy_wm.wm.dataset import (_executed_actions, anchor_free_steps,
                               anchor_jvalid, parse_corpus_spec,
                               segment_shake_steps)
from toy_wm.wm.model import (ACT_DIM, HORIZON, WorldModel, config_to_dict,
                             wm_config)
from toy_wm.wm.state import (CHUNK, POS_SCALE, norm_pos, object_xz_frames,
                             state_targets)
from toy_wm.world.rng import seed_from_path
from toy_wm.world.scenes4 import N_OBJ_COLORS

KIND = "wm_r9_state_oracle"      # not toy_wm.wm.model.KIND: will not load there
VARIANT = "step_wide"            # the adopted predictor (#10)
SLOT = 7                         # present, x, z, vx, vz, ball, block
FEAT = 4 + SLOT * N_OBJ_COLORS + 2   # effector 4, colour slots, pedestal 2 = 34
ENC_HIDDEN = 256
WARMUP = 500    # the trainer's value in steps 1 to 1c (batch 64 and lr 1e-4 are passed in)
MASK63 = (1 << 63) - 1
PARTS = ("total", "read", "forecast", "latent")
SHAPES = ("ball", "block")


def state_features(priv: np.ndarray, proprio: np.ndarray, sc: dict) -> np.ndarray:
    """float32 [R, FEAT]: the true state of each row. priv layout: eff_x,
    eff_z, then per body x, z, angle, vx, vz (angle is always 0 here)."""
    oc, _ = _colour_ids(sc, "r9d_oracle")
    rows, n = priv.shape[0], len(sc["objects"])
    if priv.shape[1] != 2 + 5 * n or proprio.shape != (rows, 4):
        raise ValueError(f"state_features: priv {priv.shape}, proprio {proprio.shape}")
    body = priv[:, 2:].reshape(rows, n, 5)
    if np.abs(body[:, :, 2]).max() != 0.0:
        raise ValueError("state_features: a body has a non-zero angle")
    f = np.zeros((rows, FEAT), np.float32)
    f[:, 0], f[:, 1] = norm_pos(priv[:, 0]), norm_pos(priv[:, 1])
    f[:, 2], f[:, 3] = proprio[:, 2], proprio[:, 3]
    for i, c in enumerate(oc):
        shape = sc["objects"][i]["shape"]
        if shape not in SHAPES:
            raise ValueError(f"state_features: unknown shape {shape!r}")
        o = 4 + SLOT * c
        f[:, o] = 1.0
        f[:, o + 1], f[:, o + 2] = norm_pos(body[:, i, 0]), norm_pos(body[:, i, 1])
        f[:, o + 3], f[:, o + 4] = body[:, i, 3] / POS_SCALE, body[:, i, 4] / POS_SCALE
        f[:, o + 5 + SHAPES.index(shape)] = 1.0
    ped = sc.get("ped_x")
    if ped is not None:
        f[:, FEAT - 2], f[:, FEAT - 1] = 1.0, norm_pos(float(ped))
    return f


class OracleModel(WorldModel):
    """WorldModel(step_wide) whose encoder is an MLP on true-state features.
    readout / step_once / roll_points / rollout / loss are inherited unchanged;
    the batch carries [.., 2*FEAT] feature pairs where the real batch carries
    frames ("obs_t"), and encode() ignores its other two arguments."""

    def __init__(self, sup_every: int):
        super().__init__(wm_config(VARIANT))
        # supervision spacing: 8 is step_wide's; amendment #12's `oracle_sup1` uses 1
        self.cfg = dataclasses.replace(self.cfg, sup_every=sup_every)
        del self.trunk
        self.state_enc = nn.Sequential(
            nn.Linear(2 * FEAT, ENC_HIDDEN), nn.ReLU(),
            nn.Linear(ENC_HIDDEN, self.cfg.cond_dim))

    def encode(self, obs_t, obs_tm1, proprio):
        return self.state_enc(obs_t)

    def encode_raw(self, frames_t, frames_tm1, proprio_raw):
        """The evaluator's entry: feature rows of t and of t-1."""
        return self.state_enc(torch.cat([frames_t, frames_tm1], dim=-1))


# ------------------------------------------------------------------ training data

def load_arrays(path: str) -> tuple:
    """(arrays without the frames, meta) of one episode file."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k not in ("meta", "obs")}
    return arrays, meta


def load_corpus(specs: list) -> dict:
    """The PLAY arm's anchors in toy_wm.wm.dataset.load_wm_corpus's order,
    with true-state features in place of frames."""
    feat, act, state, mask = [], [], [], []
    a_frame, a_start, a_free = [], [], []
    offset, n_ep = 0, 0
    for spec in specs:
        d, n = parse_corpus_spec(spec)
        with open(os.path.join(d, "index.json")) as f:
            rows = json.load(f)["episodes"]
        if n is not None and len(rows) < n:
            raise ValueError(f"{spec}: fewer than {n} episodes")
        for r in (rows if n is None else rows[:n]):
            path = os.path.join(d, f"{r['episode_id']}.npz")
            arrays, meta = load_arrays(path)
            T, sc = int(meta["T"]), meta["scene"]
            prop = np.asarray(arrays["proprio"], dtype=np.float32)
            priv = np.asarray(arrays["priv_state"], dtype=np.float32)
            feat.append(state_features(priv[:T + 1], prop, sc))
            a = np.zeros((T + 1, ACT_DIM), np.float32)
            a[:T] = _executed_actions(arrays, meta, path)
            act.append(a)
            tgt, m = state_targets(sc, object_xz_frames(arrays, len(sc["objects"]), T + 1), prop)
            state.append(tgt)
            mask.append(m)
            shakes = segment_shake_steps(meta)
            keep = anchor_jvalid(T, shakes) >= 1
            ts = np.arange(0, T - CHUNK + 1)[keep]
            a_frame.append(offset + ts)
            a_start.append(np.full(ts.size, offset))
            a_free.append(anchor_free_steps(T, shakes)[keep])
            offset += T + 1
            n_ep += 1
    t = torch.from_numpy
    return {"feat": t(np.concatenate(feat)), "actions": t(np.concatenate(act)),
            "state": t(np.concatenate(state)), "state_mask": t(np.concatenate(mask)),
            "anchor_frame": t(np.concatenate(a_frame).astype(np.int64)),
            "anchor_start": t(np.concatenate(a_start).astype(np.int64)),
            "anchor_free": t(np.concatenate(a_free).astype(np.int64)),
            "episodes": n_ep, "frames": offset}


TENSORS = ("feat", "actions", "state", "state_mask", "anchor_frame", "anchor_start", "anchor_free")


def cache(a) -> None:
    """Write the training data once, so a run needs one file and no corpora."""
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    specs = a.demos.split(",")
    ds = load_corpus(specs)
    n = int(ds["anchor_frame"].numel())
    print(f"oracle data: {ds['episodes']} episodes, {ds['frames']} frames, {n} anchors", flush=True)
    if a.expect_anchors != n:
        raise SystemExit(f"{n} anchors, expected {a.expect_anchors}")
    torch.save({"kind": KIND + "_data", "feat_dim": FEAT, "corpora": specs, **ds}, a.out)
    print(f"-> {a.out}")


def batch_of(ds: dict, idx: torch.Tensor, every: int) -> dict:
    """WMDataset.batch with feature pairs for frames (same indexing)."""
    npt = HORIZON // every
    dev = idx.device
    f0, st = ds["anchor_frame"][idx], ds["anchor_start"][idx]
    jv = torch.clamp(ds["anchor_free"][idx] // every, max=npt)
    j = torch.arange(npt + 1, device=dev)
    f = f0[:, None] + every * torch.minimum(j[None], jv[:, None])
    fm1 = torch.maximum(f - 1, st[:, None])
    valid = (torch.arange(1, npt + 1, device=dev)[None] <= jv[:, None]).to(torch.float32)
    k = torch.arange(HORIZON, device=dev)
    a_ok = k[None] < every * jv[:, None]
    a_idx = torch.where(a_ok, f0[:, None] + k[None], f0[:, None])
    x = torch.cat([ds["feat"][f], ds["feat"][fm1]], dim=-1)
    return {"inputs": {"obs_t": x, "obs_tm1": x, "proprio": x,
                       "actions": ds["actions"][a_idx] * a_ok[..., None].to(torch.float32)},
            "labels": {"state": ds["state"][f], "state_mask": ds["state_mask"][f]},
            "valid": valid}


def train(a) -> None:
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    log_path = os.path.join(a.out, "train_log.jsonl")
    for path in (ckpt_path, log_path):
        if os.path.exists(path):
            raise SystemExit(f"{path} exists: refusing to overwrite a run")
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    seed64 = seed_from_path(f"train/wm/{a.seed}")       # the trainer's seed path
    torch.manual_seed(seed64 & MASK63)
    data = torch.load(a.data, map_location="cpu", weights_only=False)
    if data.get("kind") != KIND + "_data" or data.get("feat_dim") != FEAT:
        raise SystemExit(f"{a.data}: not a {KIND} data file with {FEAT} features")
    specs = data["corpora"]
    ds = {k: data[k].to(a.device) for k in TENSORS}
    n_anchors = int(ds["anchor_frame"].numel())
    print(f"oracle data: {data['episodes']} episodes, {data['frames']} frames, {n_anchors} anchors "
          f"on {a.device}", flush=True)
    model = OracleModel(a.sup_every).to(a.device)
    cfg = model.cfg
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.95, 0.999), weight_decay=1e-6)

    def lr_lambda(step):
        if step < WARMUP:
            return (step + 1) / WARMUP
        t = (step - WARMUP) / max(1, a.steps - WARMUP)
        return 0.5 * (1.0 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen_idx = torch.Generator().manual_seed(seed64 & MASK63)
    t0 = time.time()
    acc, n_acc, row = {k: 0.0 for k in PARTS}, 0, None
    model.train()
    with open(log_path, "a") as logf:
        for step in range(1, a.steps + 1):
            idx = torch.randint(n_anchors, (a.batch,), generator=gen_idx).to(a.device)   # WMDataset.draw
            loss, parts = model.loss(batch_of(ds, idx, cfg.sup_every))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            acc["total"] += loss.item()
            for k in PARTS[1:]:
                acc[k] += parts[k].item()
            n_acc += 1
            if step % a.log_every == 0 or step == a.steps:
                secs = time.time() - t0
                row = {"step": step, **{k: acc[k] / n_acc for k in PARTS},
                       "seconds": round(secs, 1), "steps_per_s": round(step / secs, 2)}
                logf.write(json.dumps(row) + "\n")
                logf.flush()
                print(row, flush=True)
                acc, n_acc = {k: 0.0 for k in PARTS}, 0
    torch.save({"kind": KIND, "config": config_to_dict(cfg), "feat": FEAT,
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": a.steps, "seed": a.seed,
                "corpora": specs, "argv": sys.argv}, ckpt_path)
    with open(os.path.join(a.out, "train_done.json"), "w") as f:
        json.dump({"steps": a.steps, "seconds": round(time.time() - t0, 1), "final": row,
                   "anchors": n_anchors, "n_params": sum(q.numel() for q in model.parameters()),
                   "n_predictor_params": sum(q.numel() for q in model.pred_mlp.parameters()),
                   "argv": sys.argv}, f, indent=1)
    print(f"DONE oracle seed={a.seed} -> {ckpt_path}", flush=True)


# ------------------------------------------------------------------ evaluation

_load_eval_episode = EV.load_eval_episode
_load_branch = EV.load_branch


def oracle_eval_episode(path: str) -> tuple:
    """The evaluator's episode with true-state features where it holds frames."""
    arrays, meta, ex = _load_eval_episode(path)
    arrays = dict(arrays)
    T = int(meta["T"])
    arrays["obs"] = state_features(np.asarray(arrays["priv_state"], dtype=np.float32)[:T + 1],
                                   np.asarray(arrays["proprio"], dtype=np.float32), meta["scene"])
    return arrays, meta, ex


def oracle_branch(bdir: str) -> tuple:
    """E-branch with each anchor's true state (rows t and t-1 of its source
    episode) where it holds frames; refuses an anchor whose source row does
    not match the stored start positions and proprioception."""
    B, rep = _load_branch(bdir)
    B = dict(B)
    n = B["t"].size
    ft, fm = np.zeros((n, FEAT), np.float32), np.zeros((n, FEAT), np.float32)
    cache = {}
    for i in range(n):
        path = os.path.join(rep["sets"][int(B["set_id"][i])]["dir"], f"{B['episode_id'][i]}.npz")
        if path not in cache:
            arrays, meta = load_arrays(path)
            T = int(meta["T"])
            cache[path] = (state_features(np.asarray(arrays["priv_state"], dtype=np.float32)[:T + 1],
                                          np.asarray(arrays["proprio"], dtype=np.float32), meta["scene"]),
                           object_xz_frames(arrays, 2, T + 1), np.asarray(arrays["proprio"]))
        f, xz, prop = cache[path]
        t = int(B["t"][i])
        if np.abs(xz[t] - B["start_xz"][i]).max() > 1e-4 or np.abs(prop[t] - B["proprio"][i]).max() > 1e-4:
            raise ValueError(f"branch anchor {i}: source row {path}@{t} differs from the stored anchor")
        ft[i], fm[i] = f[t], f[max(t - 1, 0)]
    B["obs_t"], B["obs_tm1"] = ft, fm
    return B, rep


def evaluate(a) -> None:
    if os.path.exists(os.path.join(a.out, "eval.json")):
        raise SystemExit(f"{a.out}/eval.json exists; refusing to overwrite")
    torch.set_num_threads(a.threads)
    model, _ck = load_oracle(a.ckpt)
    EV.load_eval_episode = oracle_eval_episode
    EV.load_branch = oracle_branch
    rep, C, BC = EV.evaluate(model, EV.parse_sets(a.sets), a.branch, "cpu", 4096, a.max_episodes_per_set)
    rep = {"argv": sys.argv, "ckpt": a.ckpt, "kind": KIND,
           "note": "state-oracle probe: an evaluation reference, not a model (R9 design #11)",
           "max_episodes_per_set": a.max_episodes_per_set, **rep}
    EV.write_outputs(a.out, rep, C, BC)
    print("\n".join(EV.bars_table(rep["bars"])))
    print(f"-> {a.out}")


def load_oracle(path: str) -> tuple:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != KIND or ck.get("feat") != FEAT:
        raise SystemExit(f"{path}: not a {KIND} checkpoint with {FEAT} features")
    model = OracleModel(ck["config"]["sup_every"])
    model.load_state_dict(ck["model_state"], strict=True)
    return model.eval(), ck


def sheets(a) -> None:
    """scripts/wm_sheets.py `rollouts` for an oracle checkpoint: the sheet tool
    draws the true frames; only the forecast call is replaced (true-state
    features for frames). Its own check against cases.npz stays on."""
    import importlib.util
    import toy_wm.wm.model as WM
    spec = importlib.util.spec_from_file_location("wm_sheets", "scripts/wm_sheets.py")
    WS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(WS)

    def window_forecast(model, arrays, t, device):
        T = arrays["actions"].shape[0]
        sc = json.loads(str(np.load(window_forecast.path, allow_pickle=False)["meta"]))["scene"]
        f = state_features(np.asarray(arrays["priv_state"], dtype=np.float32)[:T + 1],
                           np.asarray(arrays["proprio"], dtype=np.float32), sc)
        ex = WS.exec_actions_of(arrays)
        with torch.no_grad():
            z = model.encode_raw(torch.from_numpy(f[t:t + 1]), torch.from_numpy(f[max(t - 1, 0):max(t - 1, 0) + 1]), None)
            r0 = EV.readout_np(model, z)
            R = EV.roll_readout(model, z, ex[None, t:t + 4 * CHUNK], "cpu", 1)
        return np.concatenate([r0, R[0]], axis=0)

    read_episode = WS.read_episode

    def read_and_note(path):
        window_forecast.path = path
        return read_episode(path)
    WS.read_episode = read_and_note
    WS.window_forecast = window_forecast
    WM.load_checkpoint = lambda path, device: load_oracle(path)
    WS.cmd_rollouts(argparse.Namespace(ckpt=a.ckpt, eval=a.eval, sets=a.sets, n_sample=a.n_sample,
                                       n_worst=a.n_worst, seed=a.seed, device="cpu", out=a.out))


def main() -> None:
    p = argparse.ArgumentParser(description="R9 state-oracle probe (evaluation reference)")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--demos", required=True)
    c.add_argument("--expect-anchors", type=int, required=True)
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--batch", type=int, required=True)
    t.add_argument("--lr", type=float, required=True)
    t.add_argument("--sup-every", type=int, required=True)
    t.add_argument("--device", required=True)
    t.add_argument("--threads", type=int, required=True)
    t.add_argument("--log-every", type=int, required=True)
    t.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--sets", required=True)
    e.add_argument("--branch", required=True)
    e.add_argument("--max-episodes-per-set", type=int, required=True)
    e.add_argument("--threads", type=int, required=True)
    e.add_argument("--out", required=True)
    h = sub.add_parser("sheets")
    h.add_argument("--ckpt", required=True)
    h.add_argument("--eval", required=True)
    h.add_argument("--sets", required=True)
    h.add_argument("--n-sample", type=int, required=True)
    h.add_argument("--n-worst", type=int, required=True)
    h.add_argument("--seed", type=int, required=True)
    h.add_argument("--out", required=True)
    a = p.parse_args()
    {"cache": cache, "train": train, "eval": evaluate, "sheets": sheets}[a.cmd](a)


if __name__ == "__main__":
    main()
