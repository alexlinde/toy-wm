"""The chooser: the pixel world model picks among the policy's own plans
(the page's "World model" switch; R9 design amendments #20, #27, #28, #44).

At every re-plan the checkpoint policy draws K candidate 16-step plans in one
batched DDIM call (candidate 0 = the draw of record, candidate j > 0 from the
noise stream salted `/cand{j}`). Each candidate's first --horizon steps are
forecast; the candidate with the best score is kept and its first
EXEC_HORIZON steps are executed, as the policy always does.

--forecast says where the positions after those steps come from:
  wm:<ckpt>  the pixel world model (toy_wm/wm/model.py), rolled from what the
             policy sees at the re-plan: rendered frames t and t-1 and
             proprioception. No simulator state enters it.
  sim        a deep copy of the live world, executed (the perfect forecast:
             an evaluation reference, never a model of record). With --k 1
             this is the policy with no chooser.
The simulator's copy is always computed alongside as the reference for the
logged forecast error and never touches a `wm` choice.

A forecast is six numbers per plan, (obj_x, obj_z, eff_x, eff_z, base_x,
base_z): the instructed object, the gripper, the other object. The score is
the distance from the instructed object to its resting point, rounded to
CAND_SIZE, with the gripper-to-object distance as the tie. A tile or the
pedestal has a fixed resting point (the base entries are not read); a stack's
is on top of the base where THIS forecast puts it (`goal_at`).

  uv run python -m toy_wm.wm.chooser --k 8 --device cpu --threads 1 \\
      --start 0 --limit all --forecast wm:RUN/ckpt.pt --horizon 8 \\
      --suite suites/suite_f5_stack_v1.json --arrange none --disturb on \\
      --policy POLICY.pt --debug 0 --out runs/DIR

wraps the collector's own `main` (so --out is an ordinary collection) and
adds chooser.json: per re-plan the chosen index, every candidate's score and
the forecast errors. The web twin is web/lib/wm.ts.
"""

import argparse
import copy
import json
import math
import os
import pickle
import sys
import tempfile
import time

import numpy as np
import torch

import toy_wm.data.collect as collect
import toy_wm.data.rollout as rollout
from toy_wm.train.dataset import norm_pixels, norm_proprio
from toy_wm.train.model import DDIM_STEPS, EXEC_HORIZON
from toy_wm.train.policy import MASK63, CheckpointPolicy
from toy_wm.wm.evaluate import encode_np, roll_readout
from toy_wm.wm.model import load_checkpoint
from toy_wm.wm.state import STATE_OBJ, denorm_pos
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.rng import seed_from_path
from toy_wm.world.scenes import object_half_width

CAND_SIZE = 0.25     # score rounding, world units (#20)
N_POS = 6            # (obj_x, obj_z, eff_x, eff_z, base_x, base_z) per plan (#44)
ARRANGE = ("none", "wall", "top", "under", "occupied", "onped", "ontile",
           "parked")
# the collector flags of --disturb on (the disturbed census's, verbatim)
DISTURB = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60",
           "--perturb-bursts", "2", "--perturb-len", "4",
           "--perturb-motion", "0.8", "--perturb-grip-prob", "0.3",
           "--perturb-window", "60"]

LIVE = {}            # the live World of the episode being rolled out
LOG = {}             # scene seed_path -> list of {"chosen", "scores", ...}


# ------------------------------------------------------------------- score

def goal_of(scene, c):
    """The delivered resting point (x, z) of the instructed object's centre,
    for a tile or the pedestal (a fixed point of the scene). A stack's
    resting point moves with the base: it refuses here (use goal_at with a
    forecast)."""
    half = object_half_width(scene.objects[scene.target_idx].shape, c)
    if scene.goal_kind == "tile":
        return scene.goal_x, c.ground_z + half
    if scene.goal_kind == "ped":
        return scene.ped_x, c.ground_z + c.ped_height + half
    if scene.goal_kind == "obj":
        raise ValueError("goal_of: a stack's resting point moves with the "
                         "base; it is goal_at(pos, ...) on a forecast that "
                         "carries the base")
    raise ValueError(f"unsupported goal kind {scene.goal_kind!r}")


def stack_goal(base_x, base_z, scene, c):
    """The resting point of the target's centre on top of a base at (base_x,
    base_z): (base_x, base_z + half_base + half_target), truth.rests_on's
    geometry. The base of a bound stack instruction is a block (scenes4
    refuses anything else; checked again)."""
    base = scene.objects[scene.base_idx]
    if base.shape != "block":
        raise ValueError(f"stack_goal: the base is a {base.shape!r}, "
                         f"not a block")
    half_t = object_half_width(scene.objects[scene.target_idx].shape, c)
    half_b = object_half_width(base.shape, c)
    return base_x, base_z + half_b + half_t


def goal_at(pos, scene, c):
    """The resting point the score measures to, from one plan's positions pos
    (N_POS numbers): goal_of for a tile or the pedestal (pos[4:6] not read);
    for a stack, the resting point on top of the base where THIS forecast
    puts it (pos[4], pos[5])."""
    if len(pos) != N_POS:
        raise ValueError(f"goal_at: {len(pos)} positions, expected {N_POS} "
                         f"(obj_x, obj_z, eff_x, eff_z, base_x, base_z)")
    if scene.goal_kind == "obj":
        return stack_goal(pos[4], pos[5], scene, c)
    return goal_of(scene, c)


def raw_dg(pos, scene, c):
    """(unrounded object-to-resting-point distance, gripper-to-object
    distance) from one plan's N_POS positions."""
    gx, gz = goal_at(pos, scene, c)
    return (math.hypot(pos[0] - gx, pos[1] - gz),
            math.hypot(pos[2] - pos[0], pos[3] - pos[1]))


def score_of(pos, scene, c):
    """The score tuple of one plan's N_POS positions: smaller is better."""
    d, g = raw_dg(pos, scene, c)
    return round(d / CAND_SIZE) * CAND_SIZE, g


def best_of(scores) -> int:
    """The chosen index: the smallest score, ties to the lower index."""
    return min(range(len(scores)), key=lambda j: (*scores[j], j))


# --------------------------------------------------------------- forecasts

def binarised(plan):
    """The plan with the grip binarised at 0.5, float32 [H, 3] (as the
    policy does)."""
    out = plan.astype("float32").copy()
    out[:, 2] = (out[:, 2] > 0.5).astype("float32")
    return out


def sim_positions(world, scene, plan):
    """Execute `plan` ([H,3]) in a deep copy of `world`; its N_POS positions
    after the last step. The real world is not touched."""
    w = copy.deepcopy(world)
    for a in binarised(plan):
        w.step(a)
    b = w.engine.bodies[scene.target_idx]
    o = w.engine.bodies[1 - scene.target_idx]
    return (b.x, b.z, w.engine.eff_x, w.engine.eff_z, o.x, o.z)


def read_columns(scene) -> list:
    """The read-out columns (toy_wm/wm/state.py layout) of a forecast's N_POS
    positions: the instructed object's colour slot, the effector, the other
    object's colour slot."""
    col = scene.objects[scene.target_idx].color_idx
    oth = scene.objects[1 - scene.target_idx].color_idx
    return [2 * col, 2 * col + 1, STATE_OBJ, STATE_OBJ + 1,
            2 * oth, 2 * oth + 1]


def wm_positions(model, frame, prev, proprio, scene, plans, device):
    """The world model's forecast of every candidate from what the policy
    sees at the re-plan: frames t and t-1 (uint8 [H, W, 3]; t-1 = t at an
    episode's first step, as the evaluator) and raw proprio [4]; each
    candidate's binarised steps rolled -> [K, N_POS] in world units."""
    k = plans.shape[0]
    acts = np.stack([binarised(plans[j]) for j in range(k)])
    with torch.no_grad():
        z = encode_np(model, np.asarray(frame)[None], np.asarray(prev)[None],
                      np.asarray(proprio, dtype=np.float32)[None], device, 1)
        r = roll_readout(model, z.expand(k, -1).contiguous(), acts, device,
                         k)[:, -1]
    return denorm_pos(r[:, read_columns(scene)])


def parse_forecast(spec: str) -> tuple:
    """-> ("sim", None) or ("wm", ckpt path)."""
    if spec == "sim":
        return "sim", None
    if spec.startswith("wm:") and len(spec) > 3:
        return "wm", spec[3:]
    raise SystemExit("--forecast must be sim or wm:<ckpt.pt>")


# --------------------------------------------------------------------- run

def collect_flags(arrange: str, disturb: str) -> list:
    """The collector flags that --arrange and --disturb stand for."""
    return (DISTURB if disturb == "on" else []) + \
        ([] if arrange == "none" else ["--arrange", arrange])


def _fingerprint(world) -> bytes:
    """All mutable state of the world, byte for byte."""
    return pickle.dumps((world.engine, world.grip_cmd_prev,
                         world._prev_snapshot))


def draw_candidates(policy, frame, proprio) -> np.ndarray:
    """policy.k candidate plans [K, 16, 3] at this re-plan, one batched DDIM
    call."""
    dev = policy.device
    prev = policy.prev_frame if policy.prev_frame is not None else frame
    obs_t = norm_pixels(torch.from_numpy(frame[None]).to(dev))
    obs_tm1 = norm_pixels(torch.from_numpy(prev[None]).to(dev))
    prop = norm_proprio(torch.from_numpy(proprio[None]).to(dev))
    head = policy.model.head
    xs = []
    for j in range(policy.k):
        sp = policy.seed_path + (f"/cand{j}" if j > 0 else "")
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed_from_path(f"sample/{sp}/{policy.replan_count}")
                        & MASK63)
        xs.append(torch.randn((1, head.act_dim, head.horizon), generator=gen,
                              device=dev))
    with torch.no_grad():
        cond = policy.model.encode(obs_t, obs_tm1, prop,
                                   policy.instr)["head_cond"]
        chunks = head._ddim_loop(
            torch.cat(xs),
            cond.expand(policy.k, *cond.shape[1:]).contiguous(), DDIM_STEPS)
    return chunks.cpu().numpy()


class Chooser(CheckpointPolicy):
    """The checkpoint policy with the choice at every re-plan. run() turns
    the collector's policy into one and sets `k` (candidates), `steps` (the
    forecast horizon), `wm` (the world model, None = the simulator's copy)
    and `check` (assert that scoring leaves the live world unchanged)."""

    def _replan(self, frame, proprio):
        prev = self.prev_frame if self.prev_frame is not None else frame
        chunks = draw_candidates(self, frame, proprio)
        plans = chunks[:, :self.steps]
        world = LIVE["world"]
        scene = world.scene
        before = _fingerprint(world) if self.check else None
        sim = [sim_positions(world, scene, p) for p in plans]
        rec = {}
        if self.wm is None:
            pos = sim
        else:
            pos = [tuple(x) for x in wm_positions(
                self.wm, frame, prev, proprio, scene, plans, self.device)]
            rec["err_obj"] = [round(math.hypot(p[0] - s[0], p[1] - s[1]), 4)
                              for p, s in zip(pos, sim)]
            if scene.goal_kind == "obj":    # the base's forecast is scored
                rec["err_base"] = [
                    round(math.hypot(p[4] - s[4], p[5] - s[5]), 4)
                    for p, s in zip(pos, sim)]
        if self.check:
            if _fingerprint(world) != before:
                raise SystemExit("scoring changed the real world")
            LIVE["checked"] += 1
        scores = [score_of(p, scene, CONSTANTS) for p in pos]
        best = best_of(scores)
        LOG.setdefault(self.seed_path, []).append(
            {"chosen": best,
             "scores": [[s[0], round(s[1], 4)] for s in scores], **rec})
        self.replan_count += 1
        self.buffer = [chunks[best, i] for i in range(EXEC_HORIZON)]


class LiveWorld(rollout.World):
    """A World that registers itself as the live one when it is built."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        LIVE["world"] = self


def run(a) -> None:
    """One chooser run over scenes [start, start + limit) of the suite,
    through the collector's `main`."""
    if os.path.exists(os.path.join(a.out, "index.json")):
        raise SystemExit(f"{a.out} holds a collection already")
    if a.k < 1:
        raise SystemExit("--k must be >= 1")
    torch.set_num_threads(a.threads)
    kind, path = parse_forecast(a.forecast)
    wm = load_checkpoint(path, a.device)[0] if kind == "wm" else None
    LIVE["checked"] = 0
    suite, tmp = a.suite, None
    if a.limit != "all" or a.start != 0:
        with open(a.suite) as f:
            s = json.load(f)
        stop = len(s["scenes"]) if a.limit == "all" \
            else a.start + int(a.limit)
        s["scenes"] = s["scenes"][a.start:stop]
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(s, tmp)
        tmp.close()
        suite = tmp.name
    orig_make, orig_world = collect.make_policy, rollout.World

    def make_policy(name, seed_path, device):
        p = orig_make(name, seed_path, device)
        if name.startswith("ckpt:"):
            p.__class__ = Chooser
            p.k, p.steps, p.wm, p.check = a.k, a.horizon, wm, bool(a.debug)
        return p

    saved = sys.argv
    collect.make_policy, rollout.World = make_policy, LiveWorld
    sys.argv = [collect.__file__, "--mode", "suite", "--suite", suite,
                "--policy", "ckpt:" + a.policy, "--action-noise", "0.0",
                "--out", a.out, "--device", a.device,
                *collect_flags(a.arrange, a.disturb)]
    t0 = time.time()
    try:
        collect.main()
    finally:
        collect.make_policy, rollout.World = orig_make, orig_world
        sys.argv = saved
        if tmp is not None:
            os.unlink(tmp.name)
    dt = time.time() - t0
    with open(os.path.join(a.out, "chooser.json"), "w") as f:
        json.dump({"k": a.k, "policy": a.policy, "forecast": a.forecast,
                   "horizon": a.horizon, "suite": a.suite,
                   "arrange": a.arrange, "disturb": a.disturb,
                   "start": a.start, "limit": a.limit,
                   "debug": bool(a.debug),
                   "debug_scorings_checked": LIVE["checked"],
                   "wall_seconds": dt, "replans": LOG}, f)
    print(f"k={a.k}: {dt:.1f} s, debug scorings checked {LIVE['checked']}",
          flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="world-model chooser runs")
    p.add_argument("--k", type=int, required=True, help="candidate plans")
    p.add_argument("--device", required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--start", type=int, required=True,
                   help="first scene index")
    p.add_argument("--limit", required=True,
                   help="number of scenes from --start, or 'all'")
    p.add_argument("--forecast", required=True, help="sim | wm:<ckpt.pt>")
    p.add_argument("--horizon", type=int, required=True, choices=(8, 16),
                   help="steps of each candidate before positions are read")
    p.add_argument("--suite", required=True, help="suite JSON")
    p.add_argument("--arrange", required=True, choices=ARRANGE)
    p.add_argument("--disturb", required=True, choices=("on", "off"))
    p.add_argument("--policy", required=True, help="policy checkpoint (.pt)")
    p.add_argument("--debug", type=int, required=True,
                   help="1: assert scoring leaves the live world unchanged")
    p.add_argument("--out", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
