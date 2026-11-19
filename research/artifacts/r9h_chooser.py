"""R9 amendment #20: the simulator itself as the chooser (a perfect forecast, no
learned model). At every re-plan the checkpoint policy draws K candidate 16-step plans
in one batched DDIM call (candidate 0 = the draw of record, candidate j > 0 from the
noise stream salted `/cand{j}`); each is executed for its 16 steps with plain
`World.step` in a deep copy of the live world (no shake, no perturbation); the best by
#20's score is kept and its first 8 steps are executed, as the policy always does.
`run` wraps the collector's own `main`; `read` scores a run as #20 specifies."""
import argparse
import copy
import json
import math
import os
import pickle
import sys
import tempfile
import time

import r9g_streams as G

CAND_SIZE = 0.25     # score rounding, #20
LIVE = {}            # the live World of the episode being rolled out
LOG = {}             # scene seed_path -> list of {"chosen", "scores"} per re-plan
DEBUG = {"on": False, "checked": 0}


def _fingerprint(world) -> bytes:
    """All mutable state of the world, byte for byte."""
    return pickle.dumps((world.engine, world.grip_cmd_prev, world._prev_snapshot))


def score_candidate(world, scene, plan, c):
    """Execute `plan` ([16,3]) in a deep copy of `world`; return the #20 score tuple
    (rounded distance of the instructed object's centre to its delivered resting point,
    gripper-to-object distance). The real world is not touched."""
    from toy_wm.world.scenes import object_half_width
    w = copy.deepcopy(world)
    for a in plan:
        a = a.astype("float32").copy()
        a[2] = 1.0 if a[2] > 0.5 else 0.0
        w.step(a)
    idx = scene.target_idx
    half = object_half_width(scene.objects[idx].shape, c)
    if scene.goal_kind == "tile":
        gx, gz = scene.goal_x, c.ground_z + half
    elif scene.goal_kind == "ped":
        gx, gz = scene.ped_x, c.ground_z + c.ped_height + half
    else:
        raise ValueError(f"unsupported goal kind {scene.goal_kind!r}")
    b = w.engine.bodies[idx]
    d = math.hypot(b.x - gx, b.z - gz)
    g = math.hypot(w.engine.eff_x - b.x, w.engine.eff_z - b.z)
    return round(d / CAND_SIZE) * CAND_SIZE, g


def run(a) -> None:
    """One chooser run over scenes [start, start+limit) through the collector's `main`."""
    import numpy as np
    import torch
    import toy_wm.data.collect as C
    import toy_wm.data.rollout as R
    from toy_wm.train.policy import CheckpointPolicy, MASK63
    from toy_wm.train.model import EXEC_HORIZON
    from toy_wm.train.dataset import norm_pixels, norm_proprio
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.rng import seed_from_path
    if os.path.exists(os.path.join(a.out, "index.json")):
        raise SystemExit(f"{a.out} holds a collection already")
    if a.k < 1:
        raise SystemExit("--k must be >= 1")
    torch.set_num_threads(a.threads)
    DEBUG["on"] = bool(a.debug)
    suite = G.SUITE
    tmp = None
    if a.limit != "all" or a.start != 0:
        with open(G.SUITE) as f:
            s = json.load(f)
        stop = len(s["scenes"]) if a.limit == "all" else a.start + int(a.limit)
        s["scenes"] = s["scenes"][a.start:stop]
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(s, tmp)
        tmp.close()
        suite = tmp.name

    class Chooser(CheckpointPolicy):
        def _replan(self, frame, proprio):
            dev = self.device
            prev = self.prev_frame if self.prev_frame is not None else frame
            obs_t = norm_pixels(torch.from_numpy(frame[None]).to(dev))
            obs_tm1 = norm_pixels(torch.from_numpy(prev[None]).to(dev))
            prop = norm_proprio(torch.from_numpy(proprio[None]).to(dev))
            xs = []
            for j in range(self.k):
                sp = self.seed_path + (f"/cand{j}" if j > 0 else "")
                gen = torch.Generator(device=dev)
                gen.manual_seed(seed_from_path(f"sample/{sp}/{self.replan_count}") & MASK63)
                head = self.model.head
                xs.append(torch.randn((1, head.act_dim, head.horizon), generator=gen, device=dev))
            with torch.no_grad():
                cond = self.model.encode(obs_t, obs_tm1, prop, self.instr)["head_cond"]
                chunks = self.model.head._ddim_loop(torch.cat(xs), cond.expand(self.k, *cond.shape[1:]).contiguous(),
                                                    _ddim_steps())
            chunks = chunks.cpu().numpy()
            world = LIVE["world"]
            before = _fingerprint(world) if DEBUG["on"] else None
            scores = [score_candidate(world, world.scene, chunks[j], CONSTANTS) for j in range(self.k)]
            if DEBUG["on"]:
                if _fingerprint(world) != before:
                    raise SystemExit("scoring changed the real world")
                DEBUG["checked"] += 1
            best = min(range(self.k), key=lambda j: (scores[j][0], scores[j][1], j))
            LOG.setdefault(self.seed_path, []).append(
                {"chosen": best, "scores": [[s[0], round(s[1], 4)] for s in scores]})
            self.replan_count += 1
            self.buffer = [chunks[best, i] for i in range(EXEC_HORIZON)]

    def _ddim_steps():
        from toy_wm.train.model import DDIM_STEPS
        return DDIM_STEPS

    class RecordingWorld(R.World):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            LIVE["world"] = self

    orig_make, orig_world = C.make_policy, R.World

    def make_policy(name, seed_path, device):
        p = orig_make(name, seed_path, device)
        if name.startswith("ckpt:"):
            p.__class__ = Chooser
            p.k = a.k
        return p

    saved = sys.argv
    C.make_policy, R.World = make_policy, RecordingWorld
    sys.argv = [C.__file__, "--mode", "suite", "--suite", suite, "--policy", G.CKPT,
                "--action-noise", "0.0", "--out", a.out, "--device", a.device, *G.DISTURB]
    t0 = time.time()
    try:
        C.main()
    finally:
        C.make_policy, R.World, sys.argv = orig_make, orig_world, saved
        if tmp is not None:
            os.unlink(tmp.name)
    dt = time.time() - t0
    with open(os.path.join(a.out, "chooser.json"), "w") as f:
        json.dump({"k": a.k, "start": a.start, "limit": a.limit, "debug": bool(a.debug),
                   "debug_scorings_checked": DEBUG["checked"], "wall_seconds": dt,
                   "replans": LOG}, f)
    print(f"k={a.k}: {dt:.1f} s, debug scorings checked {DEBUG['checked']}", flush=True)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)


def read(a) -> None:
    """Score a chooser run (one or several scene-range parts) against the streams."""
    import numpy as np
    parts = a.run.split(",")
    rows, metas = [], []
    replans = {}
    for d in parts:
        idx = G._load(d)
        rows += idx["episodes"]
        for r in idx["episodes"]:
            metas.append(G._meta(os.path.join(d, r["episode_id"] + ".npz")))
        with open(os.path.join(d, "chooser.json")) as f:
            replans.update(json.load(f)["replans"])
    sdirs = a.streams.split(",")
    streams = [G._load(d) for d in sdirs]
    n = len(rows)
    for s in streams:
        if [(r["seed_path"], r["scene_hash"]) for r in s["episodes"]] != \
                [(r["seed_path"], r["scene_hash"]) for r in streams[0]["episodes"]]:
            raise SystemExit("streams differ in scenes")
    if [(r["seed_path"], r["scene_hash"]) for r in rows] != \
            [(r["seed_path"], r["scene_hash"]) for r in streams[0]["episodes"]][:n] and n != len(streams[0]["episodes"]):
        raise SystemExit("run scenes are not a prefix of the streams'")
    if n != len(streams[0]["episodes"]):
        print(f"NOTE: partial run, {n} of {len(streams[0]['episodes'])} scenes; streams restricted to the same prefix")
    skey = [(r["seed_path"], r["scene_hash"]) for r in rows]
    if skey != [(r["seed_path"], r["scene_hash"]) for r in streams[0]["episodes"]][:n]:
        raise SystemExit("run scenes are not the first scenes of the streams, in order")
    # disturbance identical to stream 0's, from stored meta
    dist_bad = 0
    for i in range(n):
        m0 = G._meta(os.path.join(sdirs[0], streams[0]["episodes"][i]["episode_id"] + ".npz"))
        if json.dumps([m0.get("shake"), m0.get("perturb")], sort_keys=True) != \
                json.dumps([metas[i].get("shake"), metas[i].get("perturb")], sort_keys=True):
            dist_bad += 1
    succ = [bool(r["success"]) for r in rows]
    sm = [[bool(s["episodes"][i]["success"]) for s in streams] for i in range(n)]
    s0 = [v[0] for v in sm]
    anyc = [any(v) for v in sm]
    S = len(streams)
    M = sum(sum(v) for v in sm) / (n * S)
    tot = sum(succ)
    rate = tot / n
    lost = [i for i in range(n) if s0[i] and not succ[i]]
    gained = [i for i in range(n) if succ[i] and not s0[i]]
    p = mcnemar_exact(len(lost), len(gained))
    pts = (rate - M) * 100
    if pts >= 3.0 and p < 0.05:
        word = "HELPS"
    elif pts < 1.5:
        word = "NO HELP"
    else:
        word = "MARGINAL"
    chosen = [x["chosen"] for r in rows for x in replans[r["seed_path"]]]
    nz = sum(c != 0 for c in chosen)
    by_term, by_band = {}, {}
    for i, r in enumerate(rows):
        by_term[r["termination"]] = by_term.get(r["termination"], 0) + 1
        if not succ[i]:
            by_band[r["band"]] = by_band.get(r["band"], 0) + 1
    out = {"n_scenes": n, "run": parts, "streams": sdirs, "successes": tot, "rate": rate,
           "M": M, "M_successes": M * n, "points_over_M": pts, "stream0_successes": sum(s0),
           "points_over_stream0": (rate - sum(s0) / n) * 100,
           "mcnemar_chooser_loses": len(lost), "mcnemar_chooser_gains": len(gained),
           "mcnemar_p_two_sided": p, "word": word,
           "C": sum(anyc) / n, "C_successes": sum(anyc),
           "scenes_any_stream_solves_chooser_fails": sum(1 for i in range(n) if anyc[i] and not succ[i]),
           "scenes_chooser_solves_no_stream_does": sum(1 for i in range(n) if succ[i] and not anyc[i]),
           "terminations": by_term, "failures_by_band": by_band,
           "replans": len(chosen), "replans_chosen_not_0": nz,
           "share_chosen_not_0": nz / len(chosen) if chosen else float("nan"),
           "disturbance_mismatch_vs_stream0": dist_bad,
           "lost_scenes": [skey[i][0] for i in lost], "gained_scenes": [skey[i][0] for i in gained],
           "failed_scenes": [skey[i][0] for i in range(n) if not succ[i]]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"scenes {n}  successes {tot} ({rate * 100:.2f}%)  M {M * 100:.2f}% ({M * n:.1f})  "
          f"{pts:+.2f} pts over M  stream0 {sum(s0)}  C {sum(anyc)}")
    print(f"vs stream 0: chooser loses {len(lost)}, gains {len(gained)}, exact McNemar p {p:.4g} (two-sided)")
    print(f"terminations {by_term}  disturbance mismatches {dist_bad}")
    print(f"re-plans {len(chosen)}, chosen != 0 in {nz} ({100 * nz / max(1, len(chosen)):.1f}%)")
    print(f"failures by band {dict(sorted(by_band.items()))}")
    print(f"WORD: {word}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--k", type=int, required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--threads", type=int, required=True)
    r.add_argument("--start", type=int, required=True, help="first scene index")
    r.add_argument("--limit", required=True, help="number of scenes from --start, or 'all'")
    r.add_argument("--debug", type=int, required=True, help="1: assert scoring leaves the live world unchanged")
    r.add_argument("--out", required=True)
    d = sub.add_parser("read")
    d.add_argument("--run", required=True, help="DIR or DIR,DIR,... (scene-range parts in order)")
    d.add_argument("--streams", required=True)
    d.add_argument("--out", required=True)
    a = p.parse_args()
    run(a) if a.cmd == "run" else read(a)


if __name__ == "__main__":
    main()
