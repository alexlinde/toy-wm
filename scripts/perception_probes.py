"""Close-out probes (R4, user-gated 2026-08-22): isolate PERCEPTION in
two standing failure stories, both diagnosed so far only by eyes +
elimination.

Probe 1 (readout): how precisely can 64 px observations localize
object x at all? A small conv+spatial-softmax readout regresses both
object x-positions from single F2 frames (episode-level split). If the
error floor is ~1-2 u, the 3.0 u success tolerance sits at the
perception edge and F2's last-nudge failure class is perception-
limited; sub-unit error puts the blame back on head/control.

Probe 2 (binding): is "which object is commanded" extractable? (a)
CONTROL: raw-pixel CNN classifies the commanded slot from the t=0
marker-arm frame (marker rendered — the info is in pixels by
construction). (b) A frozen trained marker_dp trunk + linear head on
the same frames. Decodable-in-pixels but not-in-trunk = representation
failure; decodable-in-trunk = the parent's G2 shape (extracted but
unused by the policy).
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from toy_wm.data.schema import read_episode
from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.train.trunk import SpatialSoftmax

MASK63 = (1 << 63) - 1


class XYReadout(nn.Module):
    """Pixels -> both objects' x (normalized). Trunk-scale conv + ssm."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64),
            nn.ReLU(),
        )
        self.ssm = SpatialSoftmax(64, 16, 8)
        self.head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(),
                                  nn.Linear(64, 2))

    def forward(self, x):
        return self.head(self.ssm(self.conv(x)).flatten(1))


class SlotCNN(nn.Module):
    """Pixels -> commanded-slot logits (2-class)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64),
            nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.conv(x)


def load_f2_frames(corpus: str, stride: int):
    idx = json.load(open(os.path.join(corpus, "index.json")))
    eps = [r for r in idx["episodes"] if r["success"]]
    data = []
    for r in eps:
        arrays, meta = read_episode(
            os.path.join(corpus, f"{r['episode_id']}.npz"))
        obs, priv = arrays["obs"], arrays["priv_state"]
        T = min(len(obs), len(priv))
        for t in range(0, T, stride):
            data.append((obs[t], np.array([priv[t][2], priv[t][7]],
                                          dtype=np.float32)))
    return data


def probe_readout(corpus: str, steps: int, seed: int) -> dict:
    torch.manual_seed(seed)
    data = load_f2_frames(corpus, 3)
    n_val = max(1, len(data) // 5)
    train, val = data[:-n_val], data[-n_val:]

    def batchify(rows, idxs):
        xs = torch.from_numpy(np.stack([rows[i][0] for i in idxs]))
        ys = torch.from_numpy(np.stack([rows[i][1] for i in idxs]))
        return norm_pixels(xs), ys / 32.0 - 1.0

    net = XYReadout()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        idxs = torch.randint(len(train), (64,), generator=gen).tolist()
        x, y = batchify(train, idxs)
        loss = (net(x) - y).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  readout step {step+1} L1(norm)={float(loss):.4f}")
    net.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, len(val), 256):
            x, y = batchify(val, list(range(i, min(i + 256, len(val)))))
            errs.append(((net(x) - y).abs() * 32.0))
    e = torch.cat(errs).flatten().numpy()
    out = {"n_train": len(train), "n_val": len(val),
           "err_units_mean": round(float(e.mean()), 3),
           "err_units_p50": round(float(np.median(e)), 3),
           "err_units_p90": round(float(np.percentile(e, 90)), 3),
           "err_units_p99": round(float(np.percentile(e, 99)), 3)}
    print("PROBE 1 (perception readout, units):", json.dumps(out))
    return out


def load_marker_frames(corpus: str):
    idx = json.load(open(os.path.join(corpus, "index.json")))
    rows = []
    for r in idx["episodes"]:
        if not r["success"]:
            continue
        arrays, meta = read_episode(
            os.path.join(corpus, f"{r['episode_id']}.npz"))
        sc = meta["scene"]
        rows.append((arrays["obs"][0], int(sc["obj_slot"]),
                     np.array([sc["eff_x0"], sc["eff_z0"], 0.0, 0.0],
                              dtype=np.float32)))
    return rows


def probe_binding(corpus: str, ckpt_path: str, steps: int,
                  seed: int) -> dict:
    torch.manual_seed(seed)
    rows = load_marker_frames(corpus)
    n_val = max(1, len(rows) // 5)
    train, val = rows[:-n_val], rows[-n_val:]
    base = sum(r[1] for r in val) / len(val)

    def frames(rws, idxs):
        xs = norm_pixels(torch.from_numpy(np.stack([rws[i][0]
                                                    for i in idxs])))
        ys = torch.tensor([rws[i][1] for i in idxs], dtype=torch.long)
        pr = norm_proprio(torch.from_numpy(np.stack([rws[i][2]
                                                     for i in idxs])))
        return xs, ys, pr

    results = {"n_train": len(train), "n_val": len(val),
               "val_majority_frac": round(max(base, 1 - base), 3)}

    def evaluate(fwd):
        correct = 0
        with torch.no_grad():
            for i in range(0, len(val), 256):
                idxs = list(range(i, min(i + 256, len(val))))
                x, y, pr = frames(val, idxs)
                correct += int((fwd(x, pr).argmax(-1) == y).sum())
        return correct / len(val)

    # (a) raw-pixel CNN control
    cnn = SlotCNN()
    opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        idxs = torch.randint(len(train), (64,), generator=gen).tolist()
        x, y, pr = frames(train, idxs)
        loss = ce(cnn(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  binding-cnn step {step+1} ce={float(loss):.4f}")
    cnn.eval()
    results["pixel_cnn_acc"] = round(evaluate(lambda x, pr: cnn(x)), 3)

    # (b) frozen trained trunk + linear head
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PolicyModel(config_from_dict(ckpt["config"]))
    state = ckpt["ema_state"] if ckpt.get("ema_state") is not None \
        else ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    lin = nn.Linear(model.cfg.cond_dim, 2)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(seed + 1)

    def trunk_fwd(x, pr):
        return lin(model.trunk(x, x, pr)["cond"])

    for step in range(steps):
        idxs = torch.randint(len(train), (64,), generator=gen).tolist()
        x, y, pr = frames(train, idxs)
        loss = ce(trunk_fwd(x, pr), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  binding-trunk step {step+1} ce={float(loss):.4f}")
    results["frozen_trunk_linear_acc"] = round(evaluate(trunk_fwd), 3)
    print("PROBE 2 (binding decodability):", json.dumps(results))
    return results


def main():
    p = argparse.ArgumentParser(description="R4 close-out probes")
    p.add_argument("--f2-corpus", required=True)
    p.add_argument("--marker-corpus", required=True)
    p.add_argument("--marker-ckpt", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = {
        "probe1_perception_readout": probe_readout(a.f2_corpus, a.steps,
                                                   a.seed),
        "probe2_binding": probe_binding(a.marker_corpus, a.marker_ckpt,
                                        a.steps, a.seed),
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
