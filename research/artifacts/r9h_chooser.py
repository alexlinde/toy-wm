"""R9 amendment #20: the simulator itself as the chooser (a perfect forecast, no
learned model). At every re-plan the checkpoint policy draws K candidate 16-step plans
in one batched DDIM call (candidate 0 = the draw of record, candidate j > 0 from the
noise stream salted `/cand{j}`); each is executed for its 16 steps with plain
`World.step` in a deep copy of the live world (no shake, no perturbation); the best by
#20's score is kept and its first 8 steps are executed, as the policy always does.
`run` wraps the collector's own `main`; `read` scores a run as #20 specifies.

R9 amendment #25 (phase 0): `--forecast` replaces only where the 16-step positions of the
instructed object and the gripper come from: `sim` (the world copy, #20), `kin` (no
learning, no contact) or `oracle:<ckpt>` (a state-oracle predictor rolled from the true
state; an evaluation reference within #11's limits). The simulator's copy is always
computed alongside as the reference for the forecast error and never touches the choice.

R9 amendment #28 (phase 1): `wm:<ckpt>` is a pixel world model of toy_wm.wm (e.g. `slots`)
rolled from the live world's rendered frames t and t-1 and proprioception, encoded exactly
as the WM evaluator does (`encode_raw` on the same uint8 frames and raw proprio the policy
receives at that re-plan); no simulator state enters it.

R9 amendment #44 (stacking, destination `obj`): every forecast now returns six numbers per
plan, (obj_x, obj_z, eff_x, eff_z, base_x, base_z), the last two the OTHER object (the base
of a stack instruction) from the same forecast. A placement instruction scores exactly as
before (the base is not read). A stack instruction scores the distance from the target's
forecast position to the resting point on top of the FORECAST base (`goal_at`), in the norm
the tile and pedestal scores use: hypot(x_t - x_b, z_t - (z_b + half_b + half_t)), rounded
to CAND_SIZE, gripper distance as the tie. The scene's static goal_x (the base's start x) is
never used for a stack. `--suite` names the suite (the held-out suite before #44)."""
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

HELPS_AT, NO_HELP_BELOW, SIM_SUCCESSES = 1036, 1020, 1050   # #20's words, #21's SIM
CAND_SIZE = 0.25     # score rounding, #20
LIVE = {}            # the live World of the episode being rolled out
LOG = {}             # scene seed_path -> list of {"chosen", "scores"} per re-plan
DEBUG = {"on": False, "checked": 0}


def _fingerprint(world) -> bytes:
    """All mutable state of the world, byte for byte."""
    return pickle.dumps((world.engine, world.grip_cmd_prev, world._prev_snapshot))


N_POS = 6            # (obj_x, obj_z, eff_x, eff_z, base_x, base_z) per plan (#44)


def goal_of(scene, c):
    """The delivered resting point (x, z) of the instructed object's centre, for a tile or
    the pedestal (a fixed point of the scene). A stack's resting point moves with the base:
    it refuses here (use goal_at with a forecast)."""
    from toy_wm.world.scenes import object_half_width
    half = object_half_width(scene.objects[scene.target_idx].shape, c)
    if scene.goal_kind == "tile":
        return scene.goal_x, c.ground_z + half
    if scene.goal_kind == "ped":
        return scene.ped_x, c.ground_z + c.ped_height + half
    if scene.goal_kind == "obj":
        raise ValueError("goal_of: a stack's resting point moves with the base; it is "
                         "goal_at(pos, ...) on a forecast that carries the base")
    raise ValueError(f"unsupported goal kind {scene.goal_kind!r}")


def stack_goal(base_x, base_z, scene, c):
    """#44: the resting point of the target's centre on top of a base at (base_x, base_z):
    (base_x, base_z + half_base + half_target), truth.rests_on's geometry. The base of a
    bound stack instruction is a block (scenes4 refuses anything else; checked again)."""
    from toy_wm.world.scenes import object_half_width
    base = scene.objects[scene.base_idx]
    if base.shape != "block":
        raise ValueError(f"stack_goal: the base is a {base.shape!r}, not a block")
    half_t = object_half_width(scene.objects[scene.target_idx].shape, c)
    half_b = object_half_width(base.shape, c)
    return base_x, base_z + half_b + half_t


def goal_at(pos, scene, c):
    """The resting point the score measures to, from one plan's positions pos (N_POS
    numbers): goal_of for a tile or the pedestal (pos[4:6] not read); for a stack, the
    resting point on top of the base where THIS forecast puts it (pos[4], pos[5])."""
    if len(pos) != N_POS:
        raise ValueError(f"goal_at: {len(pos)} positions, expected {N_POS} "
                         f"(obj_x, obj_z, eff_x, eff_z, base_x, base_z)")
    if scene.goal_kind == "obj":
        return stack_goal(pos[4], pos[5], scene, c)
    return goal_of(scene, c)


def raw_dg(pos, scene, c):
    """(unrounded object-to-resting-point distance, gripper-to-object distance) from
    positions pos = (obj_x, obj_z, eff_x, eff_z, base_x, base_z)."""
    gx, gz = goal_at(pos, scene, c)
    return math.hypot(pos[0] - gx, pos[1] - gz), math.hypot(pos[2] - pos[0], pos[3] - pos[1])


def score_of(pos, scene, c):
    """The #20 score tuple from positions pos = (obj_x, obj_z, eff_x, eff_z, base_x,
    base_z); for a stack the resting point is on the forecast base (#44, goal_at)."""
    d, g = raw_dg(pos, scene, c)
    return round(d / CAND_SIZE) * CAND_SIZE, g


def ens_score(member_pos, scene, c):
    """#26 ENS: the LARGEST of the members' object distances (then rounded as #20), the MEAN
    of their gripper distances. -> (score tuple, index of the member giving the largest d)."""
    dg = [raw_dg(p, scene, c) for p in member_pos]
    src = max(range(len(dg)), key=lambda m: dg[m][0])
    return (round(dg[src][0] / CAND_SIZE) * CAND_SIZE, sum(x[1] for x in dg) / len(dg)), src


def binarised(plan):
    """The plan with the grip binarised at 0.5, float32 [16, 3] (as the policy does)."""
    out = plan.astype("float32").copy()
    out[:, 2] = (out[:, 2] > 0.5).astype("float32")
    return out


def sim_positions(world, scene, plan):
    """Execute `plan` ([H,3]) in a deep copy of `world`; return (obj_x, obj_z, eff_x, eff_z,
    base_x, base_z) after its steps (base = the other object). The real world is not
    touched."""
    w = copy.deepcopy(world)
    for a in binarised(plan):
        w.step(a)
    b = w.engine.bodies[scene.target_idx]
    o = w.engine.bodies[1 - scene.target_idx]
    return (b.x, b.z, w.engine.eff_x, w.engine.eff_z, o.x, o.z)


def kin_positions(world, scene, plan, c):
    """#25's KIN forecast: the gripper moves by each action x max_step inside its clamp box;
    the instructed object moves only if it is latched at the re-plan (read from the live
    engine), rigidly with the gripper until the first step whose grip command is open, then
    straight down to the ground (or the pedestal top if its centre x is within the pedestal
    half-width of ped_x). An unlatched object never moves; nothing is grabbed. The other
    object (base_x, base_z) follows the same rule. KIN has no object-on-object contact, so a
    stack instruction refuses (#44)."""
    if scene.goal_kind == "obj":
        raise ValueError("kin_positions: KIN has no object-on-object contact; it does not "
                         "forecast a stack")
    e = world.engine
    ex, ez = e.eff_x, e.eff_z
    out = {}
    for idx in (scene.target_idx, 1 - scene.target_idx):
        ex, ez = e.eff_x, e.eff_z
        b = e.bodies[idx]
        bx, bz = b.x, b.z
        carried = e.latched_idx == idx
        released = False
        for a in binarised(plan):
            if carried and a[2] <= 0.5:
                carried, released = False, True
            tx = min(max(ex + float(min(max(a[0], -1.0), 1.0)) * c.max_step, c.eff_x_lo),
                     c.eff_x_hi)
            tz = min(max(ez + float(min(max(a[1], -1.0), 1.0)) * c.max_step, c.eff_z_lo),
                     c.eff_z_hi)
            ex, ez = tx, tz
            if carried:
                bx, bz = ex + e.latch_dx, ez + e.latch_dz
        if released:
            from toy_wm.world.scenes import object_half_width
            half = object_half_width(scene.objects[idx].shape, c)
            on_ped = scene.ped_x is not None and abs(bx - scene.ped_x) <= c.ped_half_w
            bz = c.ground_z + (c.ped_height if on_ped else 0.0) + half
        out[idx] = (bx, bz)
    t, o = out[scene.target_idx], out[1 - scene.target_idx]
    return (t[0], t[1], ex, ez, o[0], o[1])


def parse_forecast(spec: str):
    if spec in ("sim", "kin"):
        return spec, None
    if spec.startswith("oracle:") and len(spec) > 7:
        return "oracle", [spec[7:]]
    if spec.startswith("wm:") and len(spec) > 3:
        return "wm", [spec[3:]]
    if spec.startswith("ens:") and spec.count(",") == 2 and all(spec[4:].split(",")):
        return "ens", spec[4:].split(",")
    raise SystemExit("--forecast must be sim, kin, oracle:<ckpt.pt>, wm:<ckpt.pt> or "
                     "ens:<ckpt1>,<ckpt2>,<ckpt3>")


def oracle_positions(model, feats, scene, plans):
    """The oracle's 16-step forecast of every candidate from the true-state feature rows
    feats = (row t, row t-1), each [1, FEAT]: -> [K, 6] (obj_x, obj_z, eff_x, eff_z, base_x,
    base_z) in world units, the instructed object and the other object read from their
    colour slots."""
    import torch
    from toy_wm.wm import evaluate as EV
    from toy_wm.wm.state import denorm_pos
    k = plans.shape[0]
    acts = np_stack([binarised(plans[j]) for j in range(k)])
    with torch.no_grad():
        z = model.encode_raw(torch.from_numpy(feats[0]), torch.from_numpy(feats[1]), None)
        r = EV.roll_readout(model, z.expand(k, -1).contiguous(), acts, "cpu", k)[:, -1]
    return denorm_pos(r[:, read_columns(scene)])


def wm_positions(model, frame, prev, proprio, scene, plans, device):
    """A pixel world model's forecast of every candidate (#28) from what the policy sees at
    the re-plan: frame t and frame t-1 (uint8 [H, W, 3]; t-1 = t at an episode's first
    step, as the evaluator) and raw proprio [4], through `encode_raw` as
    toy_wm.wm.evaluate does; each candidate's binarised first H steps rolled; -> [K, 6]
    (obj_x, obj_z, eff_x, eff_z, base_x, base_z) in world units, the instructed object and
    the other object from their colour slots (read_columns)."""
    import numpy as np
    import torch
    from toy_wm.wm import evaluate as EV
    from toy_wm.wm.state import denorm_pos
    k = plans.shape[0]
    acts = np_stack([binarised(plans[j]) for j in range(k)])
    with torch.no_grad():
        z = EV.encode_np(model, np.asarray(frame)[None], np.asarray(prev)[None],
                         np.asarray(proprio, dtype=np.float32)[None], device, 1)
        r = EV.roll_readout(model, z.expand(k, -1).contiguous(), acts, device, k)[:, -1]
    return denorm_pos(r[:, read_columns(scene)])


def read_columns(scene) -> list:
    """The read-out columns (toy_wm/wm/state.py layout) of a forecast's N_POS positions:
    the instructed object's colour slot, the effector, the other object's colour slot."""
    from toy_wm.wm.state import STATE_OBJ
    col = scene.objects[scene.target_idx].color_idx
    oth = scene.objects[1 - scene.target_idx].color_idx
    return [2 * col, 2 * col + 1, STATE_OBJ, STATE_OBJ + 1, 2 * oth, 2 * oth + 1]


def np_stack(xs):
    import numpy as np
    return np.stack(xs).astype("float32")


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
    fkind, fpath = parse_forecast(a.forecast)
    if a.horizon not in (8, 16):
        raise SystemExit("--horizon must be 8 or 16")
    H = a.horizon
    models = []
    if fkind in ("oracle", "ens"):
        import r9d_oracle as O
        models = [O.load_oracle(pth)[0] for pth in fpath]
    if fkind == "wm":
        from toy_wm.wm.model import load_checkpoint as load_wm
        models = [load_wm(fpath[0], a.device)[0]]
    from toy_wm.data.collect import scene_dict_of
    suite = a.suite
    tmp = None
    if a.limit != "all" or a.start != 0:
        with open(a.suite) as f:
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
            scene = world.scene
            before = _fingerprint(world) if DEBUG["on"] else None
            plans = chunks[:, :H]
            sim = [sim_positions(world, scene, plans[j]) for j in range(self.k)]
            err = None
            members = None
            if fkind == "sim":
                pos = sim
            elif fkind == "kin":
                pos = [kin_positions(world, scene, plans[j], CONSTANTS) for j in range(self.k)]
            elif fkind == "wm":
                pos = [tuple(x) for x in wm_positions(models[0], frame, prev, proprio, scene, plans, dev)]
            else:
                hist = LIVE["hist"]
                rows = hist[-2:] if len(hist) >= 2 else hist[-1:] * 2
                sc = scene_dict_of(scene)
                f = [O.state_features(r[0][None], r[1][None], sc) for r in (rows[-1], rows[-2])]
                members = [[tuple(x) for x in oracle_positions(m, f, scene, plans)] for m in models]
                pos = members[0]
            if fkind == "ens":
                es = [ens_score([members[m][j] for m in range(3)], scene, CONSTANTS) for j in range(self.k)]
                # the error is that of the member that gave the chosen-distance source
                pos = [members[es[j][1]][j] for j in range(self.k)]
            err_base = None
            if fkind != "sim":
                err = [round(math.hypot(pos[j][0] - sim[j][0], pos[j][1] - sim[j][1]), 4)
                       for j in range(self.k)]
                if scene.goal_kind == "obj":     # #44: the base's forecast enters the score
                    err_base = [round(math.hypot(pos[j][4] - sim[j][4], pos[j][5] - sim[j][5]), 4)
                                for j in range(self.k)]
            if DEBUG["on"]:
                if _fingerprint(world) != before:
                    raise SystemExit("scoring changed the real world")
                DEBUG["checked"] += 1
            scores = [e[0] for e in es] if fkind == "ens" else \
                [score_of(pos[j], scene, CONSTANTS) for j in range(self.k)]
            best = min(range(self.k), key=lambda j: (scores[j][0], scores[j][1], j))
            rec = {"chosen": best, "scores": [[s[0], round(s[1], 4)] for s in scores]}
            if err is not None:
                rec["err_obj"] = err
            if err_base is not None:
                rec["err_base"] = err_base
            if fkind == "ens":
                rec["err_members"] = [[round(math.hypot(members[m][j][0] - sim[j][0],
                                                        members[m][j][1] - sim[j][1]), 4)
                                       for j in range(self.k)] for m in range(3)]
            LOG.setdefault(self.seed_path, []).append(rec)
            self.replan_count += 1
            self.buffer = [chunks[best, i] for i in range(EXEC_HORIZON)]

    def _ddim_steps():
        from toy_wm.train.model import DDIM_STEPS
        return DDIM_STEPS

    class RecordingWorld(R.World):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            LIVE["world"] = self
            LIVE["hist"] = []

        def proprio(self):
            # the rollout loop calls this once per control step, right after it stores the
            # frame, so the last two snapshots are the loop's rows t and t-1 (priv_state and
            # proprio as stored in an episode). Consumed only by the oracle forecast.
            out = super().proprio()
            if fkind in ("oracle", "ens"):
                LIVE["hist"].append((self.priv_state(), out))
                del LIVE["hist"][:-2]
            return out

    orig_make, orig_world = C.make_policy, R.World

    def make_policy(name, seed_path, device):
        p = orig_make(name, seed_path, device)
        if name.startswith("ckpt:"):
            p.__class__ = Chooser
            p.k = a.k
        return p

    saved = sys.argv
    C.make_policy, R.World = make_policy, RecordingWorld
    sys.argv = [C.__file__, "--mode", "suite", "--suite", suite, "--policy", "ckpt:" + a.policy,
                "--action-noise", "0.0", "--out", a.out, "--device", a.device, *G.collect_flags(a)]
    t0 = time.time()
    try:
        C.main()
    finally:
        C.make_policy, R.World, sys.argv = orig_make, orig_world, saved
        if tmp is not None:
            os.unlink(tmp.name)
    dt = time.time() - t0
    with open(os.path.join(a.out, "chooser.json"), "w") as f:
        json.dump({"k": a.k, "policy": a.policy, "forecast": a.forecast, "horizon": H, "suite": a.suite,
                   "arrange": a.arrange, "disturb": a.disturb, "start": a.start, "limit": a.limit, "debug": bool(a.debug),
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
    if tot >= HELPS_AT and p < 0.05:
        word = "HELPS"
    elif tot < NO_HELP_BELOW:
        word = "NO HELP"
    else:
        word = "MARGINAL"
    # LOG is keyed by seed_path, which several episodes of one scene share; each key holds the
    # re-plans of all of them once, so count each key once
    sps = sorted({r["seed_path"] for r in rows})
    chosen = [x["chosen"] for sp in sps for x in replans[sp]]
    nz = sum(c != 0 for c in chosen)
    errs = sorted(e for sp in sps for x in replans[sp] for e in x.get("err_obj", []))
    q = lambda v, f: v[min(len(v) - 1, int(math.ceil(f * len(v))) - 1)] if v else float("nan")
    err_med, err_p95 = (q(errs, 0.5), q(errs, 0.95))
    share_sim = (tot - M * n) / (SIM_SUCCESSES * n / 1080 - M * n) if n else float("nan")
    arm_dirs = {}
    horizon = None
    with open(os.path.join(parts[0], "chooser.json")) as f:
        horizon = json.load(f).get("horizon", 16)
    if a.sim_h8:
        srows = []
        for d in a.sim_h8.split(","):
            srows += G._load(d)["episodes"]
        sh8 = sum(bool(r["success"]) for r in srows)
        arm_dirs["sim_h8_successes"] = sh8
        arm_dirs["share_of_sim_h8_gain"] = (tot - M * n) / (sh8 - M * n)
    if a.against:
        orows = []
        for d in a.against.split(","):
            orows += G._load(d)["episodes"]
        ok = [(r["seed_path"], r["scene_hash"]) for r in orows]
        if ok != skey:
            raise SystemExit("--against run covers different scenes")
        osucc = [bool(r["success"]) for r in orows]
        g2 = [skey[i][0] for i in range(n) if succ[i] and not osucc[i]]
        l2 = [skey[i][0] for i in range(n) if osucc[i] and not succ[i]]
        arm_dirs.update({"against": a.against, "against_successes": sum(osucc), "gained_vs_against": len(g2),
                    "lost_vs_against": len(l2), "mcnemar_p_vs_against": mcnemar_exact(len(l2), len(g2))})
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
           "horizon": horizon, "forecast_error_obj_median": err_med, "forecast_error_obj_p95": err_p95,
           "forecast_error_n": len(errs), "share_of_sim_gain": share_sim, **arm_dirs,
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
    print(f"horizon {horizon}" + (f"  share of 8-step SIM's gain {arm_dirs['share_of_sim_h8_gain']:.3f} (SIM-h8 {arm_dirs['sim_h8_successes']})" if a.sim_h8 else ""))
    print(f"share of SIM's gain {share_sim:.3f}  forecast error (instructed object, u) median {err_med:.3f} p95 {err_p95:.3f} over {len(errs)}")
    if arm_dirs:
        print(f"vs {a.against}: gains {arm_dirs['gained_vs_against']}, loses {arm_dirs['lost_vs_against']}, "
              f"exact McNemar p {arm_dirs['mcnemar_p_vs_against']:.4g}")
    print(f"WORD: {word}")


def arranged(a) -> None:
    """#25 0-B: per arrangement kind, scenes run / skipped, successes of stream 0
    (`<base>/s0_<kind>`) and of the SIM chooser (`<base>/sim8_<kind>`), and the paired
    gained/lost between them. Pairs by scene_hash; the two runs must hold the same scenes."""
    out = {}
    for kind in a.kinds.split(","):
        runs = {}
        for tag in ("s0", "sim8"):
            idx = G._load(os.path.join(a.base, f"{tag}_{kind}"))
            runs[tag] = idx
        r0, r1 = runs["s0"]["episodes"], runs["sim8"]["episodes"]
        k0 = [(r["seed_path"], r["scene_hash"]) for r in r0]
        k1 = [(r["seed_path"], r["scene_hash"]) for r in r1]
        if k0 != k1:
            raise SystemExit(f"{kind}: s0 and sim8 hold different scenes ({len(k0)} vs {len(k1)})")
        s0 = [bool(r["success"]) for r in r0]
        s1 = [bool(r["success"]) for r in r1]
        gained = sum(1 for x, y in zip(s0, s1) if y and not x)
        lost = sum(1 for x, y in zip(s0, s1) if x and not y)
        out[kind] = {"scenes_run": len(r0), "skipped": {t: runs[t]["counts"].get("skipped_arrange") for t in runs},
                     "s0_successes": sum(s0), "sim8_successes": sum(s1), "gained": gained, "lost": lost,
                     "mcnemar_p_two_sided": mcnemar_exact(lost, gained),
                     "s0_timeouts": sum(r["termination"] == "timeout" for r in r0),
                     "sim8_timeouts": sum(r["termination"] == "timeout" for r in r1)}
        print(kind, out[kind])
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


def selfcheck(a) -> None:
    """Hand-made cases for the KIN forecast (#25) and its gripper agreement with the simulator."""
    import types
    import numpy as np
    from toy_wm.world.constants import CONSTANTS as c
    from toy_wm.world.scenes import object_half_width

    def mk(latched, ped_x, bx, bz, eff, ldx, ldz, shape="block"):
        # body 1 (the other object) rests on the ground at x = 40, out of the way
        eng = types.SimpleNamespace(eff_x=eff[0], eff_z=eff[1], latched_idx=latched, latch_dx=ldx, latch_dz=ldz,
                                    bodies=[types.SimpleNamespace(x=bx, z=bz),
                                            types.SimpleNamespace(x=40.0, z=c.ground_z + c.block_half)])
        sc = types.SimpleNamespace(target_idx=0, ped_x=ped_x, goal_kind="tile",
                                   objects=[types.SimpleNamespace(shape=shape),
                                            types.SimpleNamespace(shape="block")])
        return types.SimpleNamespace(engine=eng), sc

    def kin4(*args):
        return kin_positions(*args)[:4]
    half = object_half_width("block", c)
    ms = c.max_step

    def plan(moves):
        return np.array([[m[0], m[1], m[2]] for m in moves] + [moves[-1]] * (16 - len(moves)), np.float32)

    # 1. latched, carried 4 steps right (x +4*ms), then released: lands on the pedestal top
    w, sc = mk(0, 30.0, 20.0, 10.0, (20.0, 10.0), 0.0, 0.0)
    pl = plan([(1, 0, 1)] * 4 + [(0, 0, 0)])
    bx, bz, ex, ez = kin4(w, sc, pl, c)
    assert abs(bx - (20 + 4 * ms)) < 1e-9 and bz == c.ground_z + c.ped_height + half, (bx, bz)
    assert abs(ex - (20 + 4 * ms)) < 1e-9
    # 2. same release with the pedestal far away: lands on the ground
    w, sc = mk(0, 50.0, 20.0, 10.0, (20.0, 10.0), 0.0, 0.0)
    assert kin4(w, sc, pl, c)[1] == c.ground_z + half
    # 3. never released: follows rigidly (with the latch offset), clamped with the gripper
    w, sc = mk(0, None, 56.0, 20.0, (56.5, 20.0), -0.5, 0.0)
    bx, bz, ex, ez = kin4(w, sc, plan([(1, 0, 1)]), c)
    assert ex == c.eff_x_hi and abs(bx - (c.eff_x_hi - 0.5)) < 1e-9 and bz == 20.0
    # 4. an unlatched object stays, however the gripper moves or closes
    w, sc = mk(None, 30.0, 20.0, c.ground_z + half, (20.0, 10.0), 0.0, 0.0)
    bx, bz, ex, ez = kin4(w, sc, plan([(1, 1, 1)] * 16), c)
    assert (bx, bz) == (20.0, c.ground_z + half) and ex > 20.0
    # 5. latched to the OTHER body: the instructed object stays
    w, sc = mk(1, 30.0, 20.0, 10.0, (20.0, 10.0), 0.0, 0.0)
    assert kin4(w, sc, plan([(1, 0, 1)] * 16), c)[:2] == (20.0, 10.0)
    # 6. release on the first step: the object does not move with the gripper
    w, sc = mk(0, 50.0, 20.0, 15.0, (20.0, 15.0), 0.0, 0.0)
    bx, bz, _, _ = kin4(w, sc, plan([(1, 0, 0)]), c)
    assert bx == 20.0 and bz == c.ground_z + half
    # 6b. 8-step read: a release at step 10 is not yet seen when only the first 8 steps are read
    w, sc = mk(0, 80.0, 20.0, 10.0, (20.0, 10.0), 0.0, 0.0)
    pl = plan([(1, 0, 1)] * 10 + [(0, 0, 0)])
    bx, bz, ex, _ = kin4(w, sc, pl[:8], c)
    assert abs(bx - (20 + 8 * ms)) < 1e-9 and bz == 10.0 and abs(ex - bx) < 1e-9
    bx, bz, _, _ = kin4(w, sc, pl, c)
    assert abs(bx - (20 + 10 * ms)) < 1e-9 and bz == c.ground_z + half
    print("kin hand cases: ok (7)")
    # 7. the gripper path equals the simulator's in free space (real World, open grip)
    from toy_wm.world.world import World
    from toy_wm.data.collect import any_scene_from_dict
    with open("suites/suite_f5_heldout_v1.json") as f:
        sc4 = any_scene_from_dict(json.load(f)["scenes"][0]["scene"])
    rng = np.random.RandomState(0)
    worst = 0.0
    for j in range(20):
        world = World(sc4, c)
        pl = rng.uniform(-1, 1, (16, 3)).astype("float32")
        pl[:, 2] = 0.0
        sim = sim_positions(world, types.SimpleNamespace(target_idx=0), pl)
        kin = kin_positions(world, types.SimpleNamespace(target_idx=0, ped_x=getattr(sc4, "ped_x", None),
                                                         goal_kind="tile", objects=sc4.objects), pl, c)
        worst = max(worst, abs(sim[2] - kin[2]), abs(sim[3] - kin[3]))
    assert worst < 1e-6, worst
    print(f"kin gripper path vs simulator over 20 random open-grip plans: max |diff| {worst:.2e}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--k", type=int, required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--threads", type=int, required=True)
    r.add_argument("--start", type=int, required=True, help="first scene index")
    r.add_argument("--limit", required=True, help="number of scenes from --start, or 'all'")
    r.add_argument("--forecast", required=True,
                   help="sim | kin | oracle:<ckpt.pt> | wm:<ckpt.pt> | ens:<ckpt>,<ckpt>,<ckpt>")
    r.add_argument("--horizon", type=int, required=True, choices=(8, 16),
                   help="steps of each candidate forecast before positions are read")
    r.add_argument("--suite", required=True,
                   help="suite JSON (before #44 always suites/suite_f5_heldout_v1.json)")
    G.add_scene_args(r)
    r.add_argument("--debug", type=int, required=True, help="1: assert scoring leaves the live world unchanged")
    r.add_argument("--out", required=True)
    d = sub.add_parser("read")
    d.add_argument("--run", required=True, help="DIR or DIR,DIR,... (scene-range parts in order)")
    d.add_argument("--streams", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--sim-h8", default="", help="optional: SIM at 8 steps (run dir(s)); adds the share of its gain")
    d.add_argument("--against", default="", help="optional: another arm's run dir(s), for a scene-for-scene McNemar")
    sub.add_parser("selfcheck")
    b = sub.add_parser("arranged")
    b.add_argument("--base", required=True)
    b.add_argument("--kinds", required=True)
    b.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": run, "read": read, "selfcheck": selfcheck, "arranged": arranged}[a.cmd](a)


if __name__ == "__main__":
    main()
