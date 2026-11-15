"""Web export: the viewer's one instruction model and every cross-language
fixture the web tests read. The checkpoint is an argument (it may be
swapped later); everything else is derived from the surviving lab code.

  uv run python scripts/export_web.py \\
      --ckpt runs/r7c/p0b/filmg_j_s0/ckpt_285000.pt --arm-id filmg_j_s0 \\
      --heldout-note "<one line on what the lab measured for this arm>" \\
      --n-batch 4 --out-model-dir web/public/model \\
      --out-fixtures-dir web/fixtures

web/public/model/ (stale *.onnx there are removed first)
  manifest.json        the arm, its tasks, the DDIM-10 schedule the TS
                       sampler needs, the instruction vocabulary,
                       checkpoint provenance (path, step, sha256, weights)
                       and the parity gate results
  <arm>_cond.onnx      obs_t, obs_tm1 float32 [1,OBS_PX,OBS_PX,3] (raw
                       0-255; OBS_PX = 128 at world v4),
                       proprio float32 [1,4] (raw), instr int64 [1,4]
                       ([obj1, goal1, obj2, goal2]) -> cond [1, 192]: the
                       diffusion head's conditioning vector
                       (PolicyModel.encode(...)["head_cond"]),
                       normalisation inside
  <arm>_eps.onnx       x [B,3,16], t int64 [B], cond [B,192] -> eps
                       (dynamic batch axis B)

web/fixtures/
  rng.json             PCG32 u32 vectors + seed-path hashes
  scenes4.json         F4 generation + instruction binding (one and two
                       instructions), the instruction ids the policy gets
                       (dataset.instr_ids), and the legal ordered
                       two-instruction cells (INSTRUCTIONS4X2)
  scenes4_rec.json     near-miss starts, incl. infeasible triples
  frames4.json         byte-exact OBS_PX x OBS_PX obs: t=0 and mid-episode
                       frames
  engine_goldens.json  teacher episodes at the engine interface (exact
                       doubles; bit-exact contract) + the truth tracker's
                       outcome per episode (eval/truth.py make_tracker:
                       success step, per-instruction completion step,
                       distances at checkpoints)
  policy_io.json       cond + batched eps goldens, and pinned-noise DDIM-10
                       chunks from the lab's own sampler

Gates (the export fails loudly): ORT vs torch on cond and eps < 1e-4; the
numpy twin of the TS DDIM loop on the ORT graphs vs the lab's DDIM-10
chunk (PolicyModel.sample_chunk, sampler ddim10) < 1e-3. The browser's
sampling noise is its own stream (non-contract): eps parity is the gate,
not rollout parity.
"""

import argparse
import base64
import glob
import hashlib
import json
import math
import os

import numpy as np
import torch

from toy_wm.data.collect import _POLICY_SCENE, make_policy
from toy_wm.data.rollout import rollout
from toy_wm.eval.truth import make_tracker
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
from toy_wm.train.dataset import (DEST_NULL, OBJ_NULL, instr_ids,
                                  norm_pixels, norm_proprio)
from toy_wm.train.model import EXEC_HORIZON, PolicyModel, config_from_dict
from toy_wm.train.policy import MASK63
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.raster import OBS_PX
from toy_wm.world.rng import SceneRandom, rng_for, seed_from_path
from toy_wm.world.scenes4 import (GOALS4, INSTRUCTIONS4, NEVER_TRAINED,
                                  INSTRUCTIONS4X2,
                                  RecoveryInfeasible, bind_instruction,
                                  bind_instructions2, cell2_label,
                                  generate_scene4, recovery_scene4,
                                  scene4_to_dict)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_DDIM = 10
TASKS = ("commanded", "commanded2")
C = CONSTANTS


# ------------------------------------------------------------------ model

class CondGraph(torch.nn.Module):
    """Raw obs/proprio + instruction ids -> the head's conditioning vector,
    normalisation inside (dataset.norm_pixels / norm_proprio)."""

    def __init__(self, model: PolicyModel):
        super().__init__()
        self.model = model
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def forward(self, obs_t, obs_tm1, proprio, instr):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        return self.model.encode(pt, ptm1, prop, instr)["head_cond"]


class EpsGraph(torch.nn.Module):
    def __init__(self, model: PolicyModel):
        super().__init__()
        self.net = model.head.net

    def forward(self, x, t, cond):
        return self.net(x, t, cond)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_model(ckpt_path: str) -> tuple:
    """-> (model eval on CPU, ckpt dict, weights key). Same weights as the
    lab's CheckpointPolicy: the EMA state when the checkpoint has one."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    model = PolicyModel(cfg)
    key = "ema_state" if ckpt.get("ema_state") is not None else "model_state"
    model.load_state_dict(ckpt[key])
    model.eval()
    return model, ckpt, key


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def feeds_of(row: tuple) -> dict:
    obs_t, obs_tm1, prop, ids = row
    return {"obs_t": obs_t[None].astype(np.float32),
            "obs_tm1": obs_tm1[None].astype(np.float32),
            "proprio": prop[None].astype(np.float32),
            "instr": ids[None].astype(np.int64)}


# --------------------------------------------------------------- scenes

def teacher_for(scene):
    """The lab's v2 demonstrators, bound to the scene (collect.make_policy)."""
    _POLICY_SCENE["scene"] = scene
    name = "teacher:auto4x2_v2" if hasattr(scene, "pairs") \
        else "teacher:auto4_v2"
    return make_policy(name, scene.seed_path, "")


def bind(base, pairs: tuple):
    if len(pairs) == 1:
        return bind_instruction(base, pairs[0][0], pairs[0][1])
    return bind_instructions2(base, pairs)


def policy_inputs() -> list:
    """Mid-episode (obs_t, obs_tm1, proprio, instr ids) rows from teacher
    episodes: two single-instruction and two two-instruction scenes."""
    picks = [(((0, "tile_a"),), 31), (((1, "ped"),), 47),
             (((0, "ped"), (1, "tile_b")), 63),
             (((1, "tile_a"), (0, "tile_b")), 140)]
    out = []
    for i, (pairs, t_want) in enumerate(picks):
        sc = bind(generate_scene4(f"webio/{i}", C), pairs)
        res = rollout(sc, teacher_for(sc), C, 0.0, sc.seed_path, True, None,
                      None)
        t = min(t_want, res.T - 1)
        out.append((res.obs[t], res.obs[max(t - 1, 0)], res.proprio[t],
                    instr_ids(scene4_to_dict(sc))))
    return out


def schedule_of(model) -> dict:
    head = model.head
    return {"n_steps": head.n_steps,
            "abar": [float(v) for v in head.abar]}


def export_graphs(model, out_dir: str, arm: str, ex: list,
                  n_batch: int) -> tuple:
    """cond graph (batch 1) + eps graph (dynamic batch); ORT vs torch
    parity gated on every example row, eps at batch n_batch."""
    import onnxruntime as ort
    cond_net = CondGraph(model).eval()
    eps_net = EpsGraph(model).eval()
    cond_path = os.path.join(out_dir, f"{arm}_cond.onnx")
    eps_path = os.path.join(out_dir, f"{arm}_eps.onnx")
    names = ("obs_t", "obs_tm1", "proprio", "instr")
    f0 = feeds_of(ex[0])
    args0 = tuple(torch.from_numpy(f0[k]) for k in names)
    torch.onnx.export(cond_net, args0, cond_path, input_names=list(names),
                      output_names=["cond"], opset_version=17, dynamo=False)
    with torch.no_grad():
        cond_dim = cond_net(*args0).shape[-1]
    h = model.cfg.horizon
    torch.onnx.export(eps_net, (torch.zeros(2, 3, h),
                                torch.tensor([50, 50], dtype=torch.long),
                                torch.zeros(2, cond_dim)), eps_path,
                      input_names=["x", "t", "cond"], output_names=["eps"],
                      dynamic_axes={"x": {0: "B"}, "t": {0: "B"},
                                    "cond": {0: "B"}, "eps": {0: "B"}},
                      opset_version=17, dynamo=False)
    sc = ort.InferenceSession(cond_path)
    se = ort.InferenceSession(eps_path)
    rows, max_c, max_e = [], 0.0, 0.0
    rng = np.random.default_rng(23)
    for row in ex:
        f = feeds_of(row)
        cond = sc.run(["cond"], f)[0]
        with torch.no_grad():
            c_t = cond_net(*(torch.from_numpy(f[k]) for k in names)).numpy()
        max_c = max(max_c, float(np.abs(cond - c_t).max()))
        x = rng.standard_normal((n_batch, 3, h)).astype(np.float32)
        cb = np.repeat(cond, n_batch, axis=0)
        eps = None
        for k in (99, 50, 3):
            tk = np.full((n_batch,), k, dtype=np.int64)
            eps = se.run(["eps"], {"x": x, "t": tk, "cond": cb})[0]
            with torch.no_grad():
                e_t = eps_net(torch.from_numpy(x), torch.from_numpy(tk),
                              torch.from_numpy(cb)).numpy()
            max_e = max(max_e, float(np.abs(eps - e_t).max()))
        rows.append({"obs_t_b64": b64(row[0]), "obs_tm1_b64": b64(row[1]),
                     "proprio": row[2].tolist(), "instr": row[3].tolist(),
                     "cond": cond[0].tolist(), "n": n_batch, "k": 3,
                     "x_b64": b64(x), "eps_b64": b64(eps.astype(np.float32))})
    if max(max_c, max_e) >= 1e-4:
        raise SystemExit(f"PARITY FAIL: cond {max_c} eps {max_e}")
    print(f"onnx parity ok (cond {max_c:.2e}, eps@B={n_batch} {max_e:.2e})")
    return sc, se, rows, {"cond": max_c, "eps": max_e}, int(cond_dim)


def ts_ddim_chunk(se, cond: np.ndarray, x_t: np.ndarray, abar: list,
                  n_steps: int, n_ddim: int) -> np.ndarray:
    """numpy twin of PolicyRunner.sampleChunk (web/lib/policy.ts): double
    arithmetic per element, stored back to float32 each step; x_t [1,3,H]
    -> chunk [H,3], clipped."""
    taus = [math.floor(j * (n_steps - 1) / (n_ddim - 1) + 0.5)
            for j in range(n_ddim - 1, -1, -1)]
    x = x_t.astype(np.float32)
    for j, k in enumerate(taus):
        last = j + 1 >= len(taus)
        ab = abar[k]
        ab_next = 1.0 if last else abar[taus[j + 1]]
        eps = se.run(["eps"], {"x": x, "t": np.full((1,), k, dtype=np.int64),
                               "cond": cond})[0].astype(np.float64)
        x0 = np.clip((x.astype(np.float64) - math.sqrt(1 - ab) * eps)
                     / math.sqrt(ab), -1.0, 1.0)
        nxt = x0 if last else math.sqrt(ab_next) * x0 \
            + math.sqrt(1 - ab_next) * eps
        x = nxt.astype(np.float32)
    return np.clip(x[0].T, -1.0, 1.0).copy()


def ddim_golden(model, sc, se, ex: list) -> tuple:
    """The lab's DDIM-10 draw (PolicyModel.sample_chunk, the deploy path of
    CheckpointPolicy) on a pinned torch generator vs the TS twin on the
    ORT graphs from the same x_T (sample_ddim's first and only draw)."""
    sched = schedule_of(model)
    h = model.cfg.horizon
    rows, worst = [], 0.0
    for i, row in enumerate(ex):
        obs_t, obs_tm1, prop, ids = row
        seed = seed_from_path(f"webio/ddim/{i}") & MASK63
        noise = torch.randn((1, 3, h),
                            generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            lab = model.sample_chunk(
                norm_pixels(torch.from_numpy(obs_t[None])),
                norm_pixels(torch.from_numpy(obs_tm1[None])),
                norm_proprio(torch.from_numpy(prop[None])),
                torch.from_numpy(ids[None]),
                torch.Generator().manual_seed(seed), "ddim10")[0].numpy()
        cond = sc.run(["cond"], feeds_of(row))[0]
        ts = ts_ddim_chunk(se, cond, noise.numpy(), sched["abar"],
                           sched["n_steps"], N_DDIM)
        worst = max(worst, float(np.abs(ts - lab).max()))
        rows.append({"obs_t_b64": b64(obs_t), "obs_tm1_b64": b64(obs_tm1),
                     "proprio": prop.tolist(), "instr": ids.tolist(),
                     "ddim_steps": N_DDIM, "noise_b64": b64(noise.numpy()),
                     "chunk_b64": b64(lab.astype(np.float32))})
    if worst >= 1e-3:
        raise SystemExit(f"DDIM chunk parity fail: {worst}")
    print(f"ddim chunk parity ok ({worst:.2e})")
    return rows, worst


# ------------------------------------------------------------- fixtures

def fixture_rng(out_dir: str) -> None:
    golden = {}
    for seed in (0, 54, 123456789):
        r = SceneRandom(seed)
        golden[str(seed)] = [r.next_u32() for _ in range(8)]
    paths = ["suite/dev_v1/A/0", "web/1234/B/0", "demos/r1/v1/C/7"]
    with open(os.path.join(out_dir, "rng.json"), "w") as f:
        json.dump({"u32": golden,
                   "seed64": {p: str(seed_from_path(p)) for p in paths}}, f,
                  indent=1)


def fixture_scenes4(out_dir: str) -> None:
    """Every single instruction on 4 base scenes and every ordered
    two-instruction cell on 3, with the policy's instruction ids."""
    rows = []
    for i in range(4):
        base = generate_scene4(f"webfix4/{i}", C)
        for o, g in INSTRUCTIONS4:
            t = bind_instruction(base, o, g)
            rows.append({"seed_path": t.seed_path, "pairs": [[o, g]],
                         "instr_ids": instr_ids(scene4_to_dict(t)).tolist(),
                         "scene": scene4_to_dict(t)})
    for i in range(3):
        base = generate_scene4(f"webfix4x2/{i}", C)
        for pairs in INSTRUCTIONS4X2:
            t = bind_instructions2(base, pairs)
            rows.append({"seed_path": t.seed_path,
                         "pairs": [[o, g] for o, g in pairs],
                         "instr_ids": instr_ids(scene4_to_dict(t)).tolist(),
                         "scene": scene4_to_dict(t)})
    out = {"cells2": [[[o, g] for o, g in p] for p in INSTRUCTIONS4X2],
           "cells2_labels": [cell2_label(p) for p in INSTRUCTIONS4X2],
           "never_trained": [list(p) for p in NEVER_TRAINED],
           "goals": list(GOALS4),
           "obj_null": OBJ_NULL, "goal_null": DEST_NULL, "rows": rows}
    with open(os.path.join(out_dir, "scenes4.json"), "w") as f:
        json.dump(out, f, indent=1)


def fixture_scenes4_rec(out_dir: str) -> None:
    """recovery_scene4 goldens: tile, pedestal-on and pedestal-beside
    starts plus infeasible triples recorded as such."""
    want = {"tile_a": 3, "tile_b": 3, "ped_on": 3, "ped_beside": 3,
            "infeasible": 2}
    got = {k: 0 for k in want}
    rows = []
    for i in range(60):
        sp = f"webfix4r/{i}"
        mode = "beside"          # world v5: the "on" mode is retired
        for o, g in INSTRUCTIONS4:
            try:
                sc = recovery_scene4(sp, o, g, C)
                ok = True
            except RecoveryInfeasible:
                sc, ok = None, False
            cat = "infeasible" if not ok else (
                g if g != "ped" else f"ped_{mode}")
            if got[cat] >= want[cat]:
                continue
            got[cat] += 1
            rows.append({"seed_path": sp, "obj_slot": o, "goal_slot": g,
                         "ped_mode": mode, "feasible": ok,
                         "scene": scene4_to_dict(sc) if ok else None})
    if got != want:
        raise SystemExit(f"recovery fixture coverage short: {got}")
    with open(os.path.join(out_dir, "scenes4_rec.json"), "w") as f:
        json.dump(rows, f, indent=1)


def engine_spec(world: World) -> dict:
    """The engine's construction inputs, read back from the World (so the
    near-miss pedestal spawn height is whatever World.__init__ chose)."""
    e = world.engine
    return {"objects": [[b.shape, b.half, b.mass, b.x, b.z]
                        for b in e.bodies],
            "eff_x0": e.eff_x, "eff_z0": e.eff_z, "ped_x": e.ped_x}


def engine_state(world: World) -> list:
    e = world.engine
    out = [e.eff_x, e.eff_z]
    for b in e.bodies:
        out.extend([b.x, b.z, b.vx, b.vz])
    return out


def draw_state(world: World) -> dict:
    e = world.engine
    return {"eff_x": e.eff_x, "eff_z": e.eff_z,
            "grip": world.grip_cmd_prev > 0.5,
            "bodies": [[b.x, b.z] for b in e.bodies]}


FRAME_TS = (0, 24, 57, 130)


def run_scenario(name: str, scene, ref: dict) -> tuple:
    """A teacher episode at the engine interface, stopped as the lab's
    rollout stops it (tracker fires, or t_max). Records the control
    inputs as exact doubles, engine state every 10 steps, the tracker's
    outcome and a few byte-exact frames."""
    world = World(scene, C)
    policy = teacher_for(scene)
    tracker = make_tracker(C, scene)
    t_max = C.t_max_two_stage if len(scene.goals) > 1 else C.t_max
    spec = engine_spec(world)
    inputs, checks, dists = [], {"0": engine_state(world)}, {}
    frames = []
    t_success = -1
    for t in range(t_max):
        if t in FRAME_TS:
            frames.append({"scenario": name, **ref, "t": t,
                           "state": draw_state(world),
                           "obs_b64": b64(world.render_obs())})
        a = np.asarray(policy.act(world.observable_state())[0],
                       dtype=np.float32)
        dx_u = float(np.clip(a[0], -1.0, 1.0)) * C.max_step
        dz_u = float(np.clip(a[1], -1.0, 1.0)) * C.max_step
        grip = bool(a[2] > 0.5)
        inputs.append([dx_u, dz_u, 1 if grip else 0])
        world.step(a)
        done = tracker.update(world.priv_state())
        if (t + 1) % 10 == 0 or done or t == t_max - 1:
            checks[str(t + 1)] = engine_state(world)
            dists[str(t + 1)] = [float(d) for d in
                                 tracker.dists(world.priv_state())]
        if done:
            t_success = t
            break
    stage = getattr(tracker, "stage_done_t", None)
    row = {"scene": ref, "spec": spec, "inputs": inputs, "checks": checks,
           "truth": {"t_success": t_success, "t_max": t_max,
                     "stage_done_t": list(stage) if stage else None,
                     "dists": dists}}
    return row, frames


def pick_scenarios() -> list:
    """First index (namespace golden/f4/<i>) meeting each criterion,
    teacher success required: a push to a tile, a carry to a tile (the
    other object blocks the push corridor), a pedestal placement, near-miss
    starts (on the pedestal top; at a tile) and two two-instruction
    episodes (pedestal then tile; tile then tile)."""
    def single(i, o, g, near):
        sp = f"golden/f4/{i}"
        base = recovery_scene4(sp, o, g, C) if near else \
            generate_scene4(sp, C)
        return bind_instruction(base, o, g)

    def blocked(sc):
        tgt = sc.objects[sc.target_idx]
        return auto4_corridor_blocked(tgt.x0, sc.goal_x, tuple(
            ob.x0 for k, ob in enumerate(sc.objects) if k != sc.target_idx))

    def ok(sc):
        res = rollout(sc, teacher_for(sc), C, 0.0, sc.seed_path, False,
                      None, None)
        return res.success

    def ped_on(sp):
        return False             # world v5: the "on" mode is retired

    want = [
        ("f4_push", ((0, "tile_a"),), False, lambda sc: not blocked(sc)),
        ("f4_carry", ((1, "tile_a"),), False, blocked),
        ("f4_place", ((0, "ped"),), False, lambda sc: True),
        ("f4_nearmiss_ped_on", ((1, "ped"),), True,
         lambda sc: ped_on(sc.seed_path)),
        ("f4_nearmiss_tile", ((0, "tile_b"),), True, lambda sc: True),
        ("f4x2_ped_tile", ((0, "ped"), (1, "tile_a")), False,
         lambda sc: True),
        ("f4x2_tile_tile", ((1, "tile_a"), (0, "tile_b")), False,
         lambda sc: True),
    ]
    out = []
    for name, pairs, near, crit in want:
        for i in range(200):
            if len(pairs) == 1:
                try:
                    sc = single(i, pairs[0][0], pairs[0][1], near)
                except RecoveryInfeasible:
                    continue
            else:
                sc = bind_instructions2(generate_scene4(f"golden/f4/{i}", C),
                                        pairs)
            if crit(sc) and ok(sc):
                ref = {"seed_path": sc.seed_path,
                       "pairs": [list(p) for p in pairs], "near_miss": near}
                out.append((name, sc, ref))
                break
        else:
            raise SystemExit(f"no golden scenario found for {name}")
    return out


def fixture_engine_frames(out_dir: str) -> None:
    rows, frames = {}, []
    for i in range(3):        # t=0 frames of plain bound scenes
        for pairs in (((0, "tile_a"),), ((1, "ped"),),
                      ((0, "tile_b"), (1, "ped"))):
            sc = bind(generate_scene4(f"webfix4/{i}", C), pairs)
            frames.append({"scenario": None, "seed_path": sc.seed_path,
                           "pairs": [list(p) for p in pairs],
                           "near_miss": False, "t": 0,
                           "state": draw_state(World(sc, C)),
                           "obs_b64": b64(World(sc, C).render_obs())})
    for name, sc, ref in pick_scenarios():
        row, fr = run_scenario(name, sc, ref)
        rows[name] = row
        frames.extend(fr)
    with open(os.path.join(out_dir, "engine_goldens.json"), "w") as f:
        json.dump(rows, f)
    with open(os.path.join(out_dir, "frames4.json"), "w") as f:
        json.dump(frames, f, indent=1)
    print("engine goldens:", {k: (len(v["inputs"]), v["truth"]["t_success"])
                              for k, v in rows.items()},
          f"frames: {len(frames)}")


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description="web viewer export")
    p.add_argument("--ckpt", required=True,
                   help="instruction-policy checkpoint (instr film|filmg)")
    p.add_argument("--arm-id", required=True,
                   help="short id; prefixes the ONNX file names")
    p.add_argument("--heldout-note", required=True,
                   help="one line on what the lab measured for this arm "
                        "(stored in the manifest as provenance)")
    p.add_argument("--n-batch", type=int, required=True,
                   help="batch size of the eps parity gate")
    p.add_argument("--out-model-dir", required=True)
    p.add_argument("--out-fixtures-dir", required=True)
    a = p.parse_args()

    os.makedirs(a.out_model_dir, exist_ok=True)
    os.makedirs(a.out_fixtures_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(a.out_model_dir, "*.onnx")):
        os.remove(stale)

    model, ckpt, weights = load_model(a.ckpt)
    ex = policy_inputs()
    sc, se, eps_rows, gate, cond_dim = export_graphs(
        model, a.out_model_dir, a.arm_id, ex, a.n_batch)
    ddim_rows, ddim_worst = ddim_golden(model, sc, se, ex[:2] + ex[2:3])
    with open(os.path.join(a.out_fixtures_dir, "policy_io.json"), "w") as f:
        json.dump({"eps": eps_rows, "ddim": ddim_rows}, f)

    ck = os.path.abspath(a.ckpt)
    manifest = {
        "arm": a.arm_id,
        "tasks": list(TASKS),
        "cond_file": f"{a.arm_id}_cond.onnx",
        "eps_file": f"{a.arm_id}_eps.onnx",
        "cond_dim": cond_dim,
        "instr_mode": model.cfg.instr,
        "instr": {"len": 4, "layout": ["obj1", "goal1", "obj2", "goal2"],
                  "objects": [0, 1], "obj_null": OBJ_NULL,
                  "goals": list(GOALS4), "goal_null": DEST_NULL},
        "never_trained": [list(p) for p in NEVER_TRAINED],
        "horizon": model.cfg.horizon, "exec_horizon": EXEC_HORIZON,
        "sampler": {"kind": "ddim", "steps": N_DDIM, "eta": 0.0},
        "schedule": schedule_of(model),
        "ckpt": {"path": os.path.relpath(ck, REPO)
                 if ck.startswith(REPO + os.sep) else ck,
                 "sha256": sha256_file(a.ckpt), "step": ckpt.get("step"),
                 "weights": weights},
        "heldout": a.heldout_note,
        "world_version": WORLD_VERSION, "constants_hash": CONSTANTS_HASH,
        "obs_px": OBS_PX,
        "torch": torch.__version__,
        "parity": {**gate, "ddim_chunk": ddim_worst},
    }
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    fixture_rng(a.out_fixtures_dir)
    fixture_scenes4(a.out_fixtures_dir)
    fixture_scenes4_rec(a.out_fixtures_dir)
    fixture_engine_frames(a.out_fixtures_dir)
    print(f"exported {a.arm_id} -> {a.out_model_dir}")


if __name__ == "__main__":
    main()
