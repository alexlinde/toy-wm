"""Web export (world v5): the viewer's instruction policy and the world /
policy cross-language fixtures the web tests read. The checkpoint is an
argument (it may be swapped later); everything else is derived from the
surviving lab code. The language layer (System 2) has its own exporter,
scripts/export_lang_web.py (web/public/model/lang/, fixtures lang_io.json
and lang_loop.json); this script does not touch those.

  uv run python scripts/export_web.py \\
      --ckpt runs/<arm>/ckpt_<step>.pt --arm-id <arm> \\
      --heldout-note "<one line on what the lab measured for this arm>" \\
      --n-batch 4 --out-model-dir web/public/model \\
      --out-fixtures-dir web/fixtures

web/public/model/ (stale *.onnx directly in it are removed first; the
lang/ subdirectory is left alone)
  manifest.json        the arm, its task, the DDIM-10 schedule the TS
                       sampler needs, the instruction vocabulary (object
                       colour and destination names, NULL ids, the
                       rows of the checkpoint's destination table
                       (instr.n_dest_ids), the never-trained pairings),
                       checkpoint provenance
                       (path, step, sha256, weights) and the parity gate
                       results
  <arm>_cond.onnx      obs_t, obs_tm1 float32 [1,OBS_PX,OBS_PX,3] (raw
                       0-255; OBS_PX = 128), proprio float32 [1,4] (raw),
                       instr int64 [1,2] ([object colour id, destination
                       id], train/dataset.py instr_ids) -> cond [1, D]:
                       the diffusion head's conditioning vector
                       (PolicyModel.encode(...)["head_cond"]),
                       normalisation inside
  <arm>_eps.onnx       x [B,3,16], t int64 [B], cond [B,D] -> eps
                       (dynamic batch axis B)

web/fixtures/
  constants.json       every Python constant the TS twin mirrors (physics
                       and truth constants, palette, raster geometry, the
                       scene generator's constants, the colour vocabulary
                       and never-trained pairings, instruction ids);
                       web/tests/constants.test.ts compares them
  rng.json             PCG32 u32 vectors + seed-path hashes
  scenes4.json         generate_scene4 + bind_instruction on scenes that
                       together show all 4 object colours, all 4 tile
                       colours, both shapes and the pedestal on either
                       side (all 6 slot instructions each, with the
                       policy's instruction ids, pairing label and
                       held-out flag), plus a seed that needs more than
                       v4's 300 attempts (the 2,000 attempt cap)
  scenes4_rec.json     near-miss starts (tile and pedestal goals) and
                       infeasible (scene, instruction) pairs
  frames4.json         byte-exact OBS_PX x OBS_PX obs: t=0 frames of the
                       scenes4.json coverage scenes and mid-episode frames
  engine_goldens.json  teacher episodes at the engine interface (exact
                       doubles; bit-exact contract) + the truth tracker's
                       outcome per episode (eval/truth.py make_tracker:
                       success step, distances at checkpoints), incl. one
                       accepted only by the 5 u finish rule
  policy_io.json       cond + batched eps goldens, and pinned-noise DDIM-10
                       chunks from the lab's own sampler

Gates (the export fails loudly): ORT vs torch on cond and eps < 1e-4; the
numpy twin of the TS DDIM loop on the ORT graphs vs the lab's DDIM-10
chunk (PolicyModel.sample_chunk, DDIM-10) < 1e-3. The browser's
sampling noise is its own stream (non-contract): eps parity is the gate,
not rollout parity.
"""

import argparse
import base64
import dataclasses
import glob
import hashlib
import json
import math
import os

import numpy as np
import torch

import toy_wm.world.scenes4 as scenes4
from toy_wm.data.collect import _POLICY_SCENE, make_policy
from toy_wm.data.rollout import rollout
from toy_wm.eval.truth import make_tracker
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
from toy_wm.train.dataset import (DEST_NULL, INSTR_LEN, OBJ_NULL, instr_ids,
                                  norm_pixels, norm_proprio)
from toy_wm.train.model import (DDIM_STEPS, EXEC_HORIZON, PolicyModel,
                                config_from_dict)
from toy_wm.train.policy import MASK63
from toy_wm.world import raster
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.raster import OBS_PX
from toy_wm.world.rng import SceneRandom, seed_from_path
from toy_wm.world.scenes4 import (DEST_NAMES, DEST_OBJ, DEST_PED, GOALS4,
                                  INSTRUCTIONS4, INSTRUCTIONS4_STACK,
                                  NEVER_TRAINED, PLACE_GOALS4,
                                  OBJ_COLOR_NAMES, PAIR_LABELS,
                                  TILE_COLOR_NAMES, RecoveryInfeasible,
                                  bind_instruction, generate_scene4,
                                  pair_label, recovery_scene4,
                                  scene4_to_dict)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_DDIM = DDIM_STEPS
TASKS = ("commanded",)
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
    """The lab's v2 demonstrator, bound to the scene (collect.make_policy)."""
    _POLICY_SCENE["scene"] = scene
    return make_policy("teacher:auto4_v2", scene.seed_path, "")


def ref_of(t, near_miss: bool) -> dict:
    """How the web tests rebuild a bound task (web/tests/helpers.ts)."""
    return {"seed_path": t.seed_path, "obj_slot": t.obj_slot,
            "goal_slot": t.goal_slot, "near_miss": near_miss}


def policy_inputs() -> list:
    """Mid-episode (obs_t, obs_tm1, proprio, instr ids) rows from teacher
    episodes on four single-instruction scenes (a tile and a pedestal goal
    among them)."""
    picks = [((0, "tile_a"), 31), ((1, "ped"), 47), ((0, "tile_b"), 63),
             ((1, "tile_a"), 20)]
    out = []
    for i, ((o, g), t_want) in enumerate(picks):
        sc = bind_instruction(generate_scene4(f"webio/{i}", C), o, g)
        res = rollout(sc, teacher_for(sc), C, 0.0, sc.seed_path, True, None,
                      None, None)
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
                torch.Generator().manual_seed(seed))[0].numpy()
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

def fixture_constants(out_dir: str) -> None:
    """Every Python constant the TS twin mirrors, read from the modules
    themselves (web/tests/constants.test.ts compares them)."""
    out = {
        "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH,
        "physics": {k: (list(map(list, v)) if k == "tile_colors" else v)
                    for k, v in dataclasses.asdict(C).items()},
        "raster": {"arena_u": raster.ARENA_U, "obs_px": raster.OBS_PX,
                   "ss": raster.SS, "hi": raster.HI,
                   "color_bg": list(raster.COLOR_BG),
                   "color_ground": list(raster.COLOR_GROUND),
                   "color_effector": list(raster.COLOR_EFFECTOR),
                   "color_effector_grip": list(raster.COLOR_EFFECTOR_GRIP),
                   "object_colors": [list(c) for c in raster.OBJECT_COLORS]},
        "scenes4": {
            "tile_min_sep": scenes4.TILE_MIN_SEP,
            "tile_ped_sep": scenes4.TILE_PED_SEP,
            "ped_flank": list(scenes4.PED_FLANK),
            "obj_x_lo": scenes4.OBJ_X_LO, "obj_x_hi": scenes4.OBJ_X_HI,
            "obj_tile_clear": scenes4.OBJ_TILE_CLEAR,
            "obj_ped_clear": scenes4.OBJ_PED_CLEAR,
            "obj_mutual_gap": scenes4.OBJ_MUTUAL_GAP,
            "gen4_max_attempts": scenes4.GEN4_MAX_ATTEMPTS,
            "rec4_offset": list(scenes4.REC4_OFFSET),
            "scene_dict_v": scenes4.SCENE_DICT_V,
            "goals": list(GOALS4),
            "place_goals": list(PLACE_GOALS4),
            "instructions": [[o, g] for o, g in INSTRUCTIONS4],
            "instructions_stack": [[o, g] for o, g in INSTRUCTIONS4_STACK],
            "obj_color_names": list(OBJ_COLOR_NAMES),
            "tile_color_names": list(TILE_COLOR_NAMES),
            "dest_ped": DEST_PED, "dest_obj": DEST_OBJ,
            "dest_names": list(DEST_NAMES),
            "never_trained": [list(p) for p in NEVER_TRAINED],
            "pair_labels": list(PAIR_LABELS)},
        "instr": {"len": INSTR_LEN, "obj_null": OBJ_NULL,
                  "dest_null": DEST_NULL},
        "policy": {"exec_horizon": EXEC_HORIZON, "ddim_steps": N_DDIM},
    }
    with open(os.path.join(out_dir, "constants.json"), "w") as f:
        json.dump(out, f, indent=1)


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


def coverage_scenes() -> list:
    """The first webfix4/<i> base scenes (at least 4) that together show
    every object colour, every tile colour, both shapes, the pedestal on
    either side and at least one never-trained pairing."""
    need_o, need_t, need_s, need_side = set(range(4)), set(range(4)), \
        {"ball", "block"}, {"left", "right"}
    heldout = False
    out = []
    for i in range(200):
        s = generate_scene4(f"webfix4/{i}", C)
        out.append(s)
        need_o -= {o.color_idx for o in s.objects}
        need_t -= set(s.tile_colors)
        need_s -= {o.shape for o in s.objects}
        need_side -= {"left" if s.ped_x < 32.0 else "right"}
        heldout = heldout or any(bind_instruction(s, o, g).heldout
                                 for o, g in INSTRUCTIONS4)
        if len(out) >= 4 and not (need_o or need_t or need_s or need_side) \
                and heldout:
            return out
    raise SystemExit("scenes4 coverage not reached in 200 seeds")


def high_attempt_seed() -> str:
    """A seed path that v4's 300-attempt cap could not generate and the
    2,000 cap does (pins GEN4_MAX_ATTEMPTS and the rejection loop)."""
    cap = scenes4.GEN4_MAX_ATTEMPTS
    try:
        for i in range(20000):
            sp = f"webfix4cap/{i}"
            scenes4.GEN4_MAX_ATTEMPTS = 300
            try:
                generate_scene4(sp, C)
            except RuntimeError:
                return sp
    finally:
        scenes4.GEN4_MAX_ATTEMPTS = cap
    raise SystemExit("no seed beyond 300 attempts in 20000")


def fixture_scenes4(out_dir: str, bases: list) -> None:
    """Every slot instruction on each coverage scene and on the
    high-attempt scene, with the policy's instruction ids, the colour
    pairing, its label and the held-out flag."""
    bases = bases + [generate_scene4(high_attempt_seed(), C)]
    rows = []
    for k, base in enumerate(bases):
        for o, g in INSTRUCTIONS4:
            t = bind_instruction(base, o, g)
            rows.append({"seed_path": t.seed_path, "obj_slot": o,
                         "goal_slot": g, "high_attempts": k == len(bases) - 1,
                         "instr_ids": instr_ids(scene4_to_dict(t)).tolist(),
                         "pair": list(t.pair), "band": t.band,
                         "heldout": t.heldout, "scene": scene4_to_dict(t)})
    with open(os.path.join(out_dir, "scenes4.json"), "w") as f:
        json.dump({"rows": rows}, f, indent=1)


def fixture_scenes4_rec(out_dir: str) -> None:
    """recovery_scene4 goldens: tile and pedestal (beside) starts plus
    infeasible pairs (tile and pedestal goals) recorded as such."""
    want = {"tile_a": 3, "tile_b": 3, "ped": 3, "infeasible_tile": 2,
            "infeasible_ped": 1}
    got = {k: 0 for k in want}
    rows = []
    for i in range(200):
        sp = f"webfix4r/{i}"
        for o, g in INSTRUCTIONS4:
            try:
                sc = recovery_scene4(sp, o, g, C)
                ok = True
            except RecoveryInfeasible:
                sc, ok = None, False
            cat = g if ok else ("infeasible_ped" if g == "ped"
                                else "infeasible_tile")
            if got[cat] >= want[cat]:
                continue
            got[cat] += 1
            rows.append({"seed_path": sp, "obj_slot": o, "goal_slot": g,
                         "feasible": ok,
                         "scene": scene4_to_dict(sc) if ok else None})
        if got == want:
            break
    if got != want:
        raise SystemExit(f"recovery fixture coverage short: {got}")
    with open(os.path.join(out_dir, "scenes4_rec.json"), "w") as f:
        json.dump(rows, f, indent=1)


def engine_spec(world: World) -> dict:
    """The engine's construction inputs, read back from the World."""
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
    t_max = C.t_max
    spec = engine_spec(world)
    inputs, checks, dists = [], {"0": engine_state(world)}, {}
    frames = []
    t_success = -1
    final = None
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
        final = float(tracker.dist(world.priv_state()))
        if (t + 1) % 10 == 0 or done or t == t_max - 1:
            checks[str(t + 1)] = engine_state(world)
            dists[str(t + 1)] = final
        if done:
            t_success = t
            break
    row = {"scene": ref, "spec": spec, "inputs": inputs, "checks": checks,
           "truth": {"t_success": t_success, "t_max": t_max,
                     "final_dist": final, "dists": dists}}
    return row, frames


def pick_scenarios() -> list:
    """First index (namespace golden/f5/<i>) meeting each criterion,
    teacher success required: a push to a tile, a carry to a tile (the
    other object blocks the push corridor), a pedestal placement, near-miss
    starts (beside the pedestal; at a tile), and a push the 5 u finish rule
    accepts with the object more than 3 u (v4's tolerance) from the tile
    centre."""
    def blocked(sc):
        tgt = sc.objects[sc.target_idx]
        return auto4_corridor_blocked(tgt.x0, sc.goal_x, tuple(
            ob.x0 for k, ob in enumerate(sc.objects) if k != sc.target_idx))

    def run(sc):
        return rollout(sc, teacher_for(sc), C, 0.0, sc.seed_path, False,
                       None, None, None)

    want = [
        ("f5_push", (0, "tile_a"), False, lambda sc, r: not blocked(sc)),
        ("f5_carry", (1, "tile_a"), False, lambda sc, r: blocked(sc)),
        ("f5_place", (0, "ped"), False, lambda sc, r: True),
        ("f5_nearmiss_ped", (1, "ped"), True, lambda sc, r: True),
        ("f5_nearmiss_tile", (0, "tile_b"), True, lambda sc, r: True),
        ("f5_wide_finish", None, False,
         lambda sc, r: sc.goal_kind == "tile" and r.final_dist > 3.0),
    ]
    out = []
    for name, cell, near, crit in want:
        found = None
        for i in range(600):
            sp = f"golden/f5/{i}"
            for o, g in ([cell] if cell else INSTRUCTIONS4):
                try:
                    base = recovery_scene4(sp, o, g, C) if near \
                        else generate_scene4(sp, C)
                except RecoveryInfeasible:
                    continue
                sc = bind_instruction(base, o, g)
                res = run(sc)
                if res.success and crit(sc, res):
                    found = sc
                    break
            if found is not None:
                break
        if found is None:
            raise SystemExit(f"no golden scenario found for {name}")
        out.append((name, found, ref_of(found, near)))
    return out


def fixture_engine_frames(out_dir: str, bases: list) -> None:
    rows, frames = {}, []
    # t=0 frames of the coverage scenes (every object and tile colour)
    for k, base in enumerate(bases):
        o, g = INSTRUCTIONS4[k % len(INSTRUCTIONS4)]
        sc = bind_instruction(base, o, g)
        w = World(sc, C)
        frames.append({"scenario": None, **ref_of(sc, False), "t": 0,
                       "state": draw_state(w),
                       "obs_b64": b64(w.render_obs())})
    for name, sc, ref in pick_scenarios():
        row, fr = run_scenario(name, sc, ref)
        rows[name] = row
        frames.extend(fr)
    with open(os.path.join(out_dir, "engine_goldens.json"), "w") as f:
        json.dump(rows, f)
    with open(os.path.join(out_dir, "frames4.json"), "w") as f:
        json.dump(frames, f, indent=1)
    print("engine goldens:", {k: (len(v["inputs"]), v["truth"]["t_success"],
                                  round(v["truth"]["final_dist"], 2))
                              for k, v in rows.items()},
          f"frames: {len(frames)}")


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description="web viewer export")
    p.add_argument("--ckpt", required=True,
                   help="instruction-policy checkpoint")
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
    ddim_rows, ddim_worst = ddim_golden(model, sc, se, ex[:3])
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
        "instr": {"len": INSTR_LEN, "layout": ["obj", "dest"],
                  "obj_names": list(OBJ_COLOR_NAMES), "obj_null": OBJ_NULL,
                  "dest_names": list(DEST_NAMES), "dest_null": DEST_NULL,
                  # rows of the checkpoint's own destination table (the
                  # viewer requires dest_null + 1: every destination id
                  # plus the NULL row)
                  "n_dest_ids": int(
                      model.instr_enc.dest_emb.num_embeddings)},
        "never_trained": [pair_label(p) for p in NEVER_TRAINED],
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

    bases = coverage_scenes()
    fixture_constants(a.out_fixtures_dir)
    fixture_rng(a.out_fixtures_dir)
    fixture_scenes4(a.out_fixtures_dir, bases)
    fixture_scenes4_rec(a.out_fixtures_dir)
    fixture_engine_frames(a.out_fixtures_dir, bases)
    print(f"exported {a.arm_id} -> {a.out_model_dir}")


if __name__ == "__main__":
    main()
