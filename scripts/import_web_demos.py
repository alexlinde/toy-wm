"""Import "demonstrate" recordings from the web page as training episodes.

The page records, for a person who took over the gripper, the exact action
triples it fed to its (bit-exact) engine twin plus the full engine state at
the start. This script replays every recording in the Python world, REFUSES
any demo whose replay does not reproduce the recorded states (max abs
difference > 1e-9 at every checkpoint and at the end), renders the frames,
and writes ordinary schema-v2 episodes in the layout of the takeover
corpora (only the human segment is stored; policy_id "human:web"), plus an
index.json in the collector's format, so `--demos name:DIR` works in the
trainer.

BY DESIGN this script constructs states the scene generator cannot: the
recorded start state (effector, grip, latch, every body's x/z/vx/vz; a user
may have dragged an object) is written straight into the freshly built
World. It is the one place that does so; nothing here feeds privileged
state to a model (priv_state is stored as the usual eval/label array).

The lab rule, as the page applies it after Finish: over the `settle_steps`
still steps (zero motion, grip command unchanged, as lang/loop.py steps its
still period) a FRESH make_tracker must fire, i.e. its condition (target at
its goal within tol, settled, and on the pedestal for a pedestal goal) must
hold for hold_steps consecutive still steps. The page counts in
`settle_steps` both its settle and its check steps and starts its tracker
once the world is at rest; a tracker started at the first still step fires
no later, since "settled" is part of its condition. That is `verified`; the
episode's `success` flag is that recomputed verdict. The trainer keeps
only success episodes, so a flagged unverified demo kept by `--include all`
is excluded there, by name and count.
"""

import argparse
import datetime
import json
import math
import os
import sys
from dataclasses import dataclass, replace

import numpy as np

from toy_wm.data.collect import any_scene_from_dict, task_family_of
from toy_wm.data.schema import SCHEMA_VERSION, write_episode
from toy_wm.eval.truth import aggregate, make_tracker, scene_row
from toy_wm.teachers.base import PHASE_NONE
from toy_wm.util import dep_versions, git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.scenes4 import (OBJ_COLOR_NAMES, TILE_COLOR_NAMES,
                                  bind_instruction, scene4_hash,
                                  scene4_to_dict)
from toy_wm.world.world import World

FORMAT = "toy-wm-demo/1"
TOL = 1e-9
STAGE_NONE = 255
POLICY_ID = "human:web"
PEDESTAL_WORDS = ("pedestal", "ped")
STATE_KEYS = ("eff_x", "eff_z", "grip_cmd_prev", "latched_idx", "latch_dx",
              "latch_dz", "bodies")
SCENE_BIND_KEYS = ("obj_slot", "goal_slot", "pairs", "band", "heldout")
DEMO_KEYS = ("id", "recorded_at", "seed", "seed_path", "scene", "words",
             "meant", "grounded", "pair", "policy_steps_before", "edited",
             "start", "actions", "checkpoints", "end", "settle_steps",
             "verified")
PAGE_KEYS = ("policy", "policy_sha256", "lang")


class Refused(Exception):
    """A demo (or the file) that must not be imported."""


# ------------------------------------------------------------- validation

def _num(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(v):
        raise Refused(f"{what}: not a finite number: {v!r}")
    return float(v)


def _int(v, what: str, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise Refused(f"{what}: not an int >= {lo}: {v!r}")
    return v


def _str(v, what: str) -> str:
    if not isinstance(v, str) or not v:
        raise Refused(f"{what}: not a non-empty string: {v!r}")
    return v


def _keys(d, want: tuple, what: str) -> None:
    if not isinstance(d, dict):
        raise Refused(f"{what}: not an object")
    if set(d) != set(want):
        raise Refused(f"{what}: keys {sorted(d)} != {sorted(want)}")


def _pair(v, what: str) -> tuple:
    if not isinstance(v, list) or len(v) != 2:
        raise Refused(f"{what}: not a [colour, destination] pair: {v!r}")
    return (_str(v[0], what), _str(v[1], what))


def _state(s, n_obj: int, what: str) -> None:
    _keys(s, STATE_KEYS, what)
    for k in ("eff_x", "eff_z", "latch_dx", "latch_dz"):
        _num(s[k], f"{what}.{k}")
    if s["grip_cmd_prev"] not in (0, 1) or isinstance(s["grip_cmd_prev"],
                                                      bool):
        raise Refused(f"{what}.grip_cmd_prev: not 0|1")
    li = s["latched_idx"]
    if li is not None:
        _int(li, f"{what}.latched_idx", 0)
        if li >= n_obj:
            raise Refused(f"{what}.latched_idx {li} >= body count {n_obj}")
    if not isinstance(s["bodies"], list) or len(s["bodies"]) != n_obj:
        raise Refused(f"{what}: body count "
                      f"{len(s['bodies']) if isinstance(s['bodies'], list) else '?'}"
                      f" != scene object count {n_obj}")
    for i, b in enumerate(s["bodies"]):
        _keys(b, ("x", "z", "vx", "vz"), f"{what}.bodies[{i}]")
        for k in b:
            _num(b[k], f"{what}.bodies[{i}].{k}")


def validate_demo(d: dict, where: str) -> int:
    """Strict structure/type/length check of one demo; returns its scene's
    object count. Raises Refused."""
    _keys(d, DEMO_KEYS, where)
    _str(d["id"], f"{where}.id")
    for k in ("recorded_at", "seed", "seed_path"):
        _str(d[k], f"{where}.{k}")
    if not isinstance(d["scene"], dict) or "objects" not in d["scene"]:
        raise Refused(f"{where}.scene: not a scene dict")
    n_obj = len(d["scene"]["objects"])
    if not isinstance(d["words"], list) or not d["words"]:
        raise Refused(f"{where}.words: not a non-empty list")
    for w in d["words"]:
        _str(w, f"{where}.words[]")
    for key in ("grounded", "meant"):
        v = d[key]
        if key == "meant" and v is None:
            continue
        if not isinstance(v, list):
            raise Refused(f"{where}.{key}: not a list of pairs")
        for p in v:
            _pair(p, f"{where}.{key}[]")
    _pair(d["pair"], f"{where}.pair")
    _int(d["policy_steps_before"], f"{where}.policy_steps_before", 0)
    if not isinstance(d["edited"], bool):
        raise Refused(f"{where}.edited: not a bool")
    if d["verified"] is not None and not isinstance(d["verified"], bool):
        raise Refused(f"{where}.verified: not bool|null")
    _int(d["settle_steps"], f"{where}.settle_steps", 1)
    _state(d["start"], n_obj, f"{where}.start")
    _state(d["end"], n_obj, f"{where}.end")
    acts = d["actions"]
    if not isinstance(acts, list) or not acts:
        raise Refused(f"{where}.actions: empty or not a list")
    for i, a in enumerate(acts):
        if not isinstance(a, list) or len(a) != 3:
            raise Refused(f"{where}.actions[{i}]: not a triple")
        for j in range(2):
            if not -1.0 <= _num(a[j], f"{where}.actions[{i}]") <= 1.0:
                raise Refused(f"{where}.actions[{i}]: {a[j]} outside [-1,1]")
        if not 0.0 <= _num(a[2], f"{where}.actions[{i}]") <= 1.0:
            raise Refused(f"{where}.actions[{i}]: grip {a[2]} outside [0,1]")
        for v in a:
            # the page records float32 values, so the stored (float32)
            # episode replays exactly like the recording
            if float(np.float32(v)) != float(v):
                raise Refused(f"{where}.actions[{i}]: {v} is not a float32 "
                              f"value")
    n = len(acts)
    want_t = sorted(set(range(8, n + 1, 8)) | {n})
    cps = d["checkpoints"]
    if not isinstance(cps, list) or [
            c.get("t") if isinstance(c, dict) else None
            for c in cps] != want_t:
        raise Refused(f"{where}.checkpoints: t values must be {want_t}")
    for c in cps:
        _keys(c, ("t", "eff", "bodies"), f"{where}.checkpoints[]")
        if not isinstance(c["eff"], list) or len(c["eff"]) != 2:
            raise Refused(f"{where}.checkpoints[].eff: not [x, z]")
        for v in c["eff"]:
            _num(v, f"{where}.checkpoints[].eff")
        if not isinstance(c["bodies"], list) or len(c["bodies"]) != n_obj:
            raise Refused(f"{where}.checkpoints[].bodies: count != {n_obj}")
        for b in c["bodies"]:
            if not isinstance(b, list) or len(b) != 2:
                raise Refused(f"{where}.checkpoints[].bodies: not [x, z]")
            for v in b:
                _num(v, f"{where}.checkpoints[].bodies")
    return n_obj


def validate_export(doc) -> list:
    """Whole-file check; returns the demos list. Raises Refused."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise Refused(f"format is not {FORMAT!r}: "
                      f"{doc.get('format') if isinstance(doc, dict) else doc!r}")
    _keys(doc, ("format", "saved_at", "page", "demos"), "file")
    _str(doc["saved_at"], "saved_at")
    _keys(doc["page"], PAGE_KEYS, "page")
    for k in PAGE_KEYS:
        _str(doc["page"][k], f"page.{k}")
    demos = doc["demos"]
    if not isinstance(demos, list):
        raise Refused("demos: not a list")
    ids = [d.get("id") if isinstance(d, dict) else None for d in demos]
    if len(set(ids)) != len(ids):
        raise Refused(f"demo ids are not unique: {ids}")
    return demos


# ------------------------------------------------------------ scene / world

def bind_pair(scene_dict: dict, pair: tuple):
    """The scene bound to the demonstrated (object colour, destination)
    pair: any existing binding in the dict is dropped first. Refuses a pair
    the scene does not contain."""
    base = {k: v for k, v in scene_dict.items() if k not in SCENE_BIND_KEYS}
    base["scene_id"] = str(base["scene_id"]).split("__")[0]
    try:
        scene = any_scene_from_dict(base)
    except (KeyError, ValueError, TypeError) as e:
        raise Refused(f"scene dict does not load: {e!r}")
    obj_name, dest_name = pair
    if obj_name not in OBJ_COLOR_NAMES:
        raise Refused(f"pair: unknown object colour {obj_name!r}")
    oc = OBJ_COLOR_NAMES.index(obj_name)
    slots = [i for i, o in enumerate(scene.objects) if o.color_idx == oc]
    if len(slots) != 1:
        raise Refused(f"pair: scene has no {obj_name} object")
    if dest_name in PEDESTAL_WORDS:
        goal = "ped"
    elif dest_name in TILE_COLOR_NAMES:
        tc = TILE_COLOR_NAMES.index(dest_name)
        if tc not in scene.tile_colors:
            raise Refused(f"pair: scene has no {dest_name} tile")
        goal = ("tile_a", "tile_b")[scene.tile_colors.index(tc)]
    else:
        raise Refused(f"pair: unknown destination {dest_name!r}")
    return bind_instruction(scene, slots[0], goal)


def restore_state(world: World, s: dict) -> None:
    """Write a recorded engine state into a fresh World (constructs states
    the generator cannot, by design)."""
    eng = world.engine
    eng.eff_x = float(s["eff_x"])
    eng.eff_z = float(s["eff_z"])
    eng.latched_idx = s["latched_idx"]
    eng.latch_dx = float(s["latch_dx"])
    eng.latch_dz = float(s["latch_dz"])
    for b, rb in zip(eng.bodies, s["bodies"]):
        b.x, b.z = float(rb["x"]), float(rb["z"])
        b.vx, b.vz = float(rb["vx"]), float(rb["vz"])
    world.grip_cmd_prev = float(s["grip_cmd_prev"])


def _full_diff(world: World, s: dict) -> float:
    """Max abs difference of the full recorded state (inf on any
    latch-index / grip mismatch)."""
    eng = world.engine
    if eng.latched_idx != s["latched_idx"] \
            or world.grip_cmd_prev != float(s["grip_cmd_prev"]):
        return math.inf
    diffs = [abs(eng.eff_x - s["eff_x"]), abs(eng.eff_z - s["eff_z"])]
    if eng.latched_idx is not None:
        diffs += [abs(eng.latch_dx - s["latch_dx"]),
                  abs(eng.latch_dz - s["latch_dz"])]
    for b, rb in zip(eng.bodies, s["bodies"]):
        diffs += [abs(b.x - rb["x"]), abs(b.z - rb["z"]),
                  abs(b.vx - rb["vx"]), abs(b.vz - rb["vz"])]
    return max(diffs)


def _cp_diff(world: World, cp: dict) -> float:
    eng = world.engine
    diffs = [abs(eng.eff_x - cp["eff"][0]), abs(eng.eff_z - cp["eff"][1])]
    for b, (x, z) in zip(eng.bodies, cp["bodies"]):
        diffs += [abs(b.x - x), abs(b.z - z)]
    return max(diffs)


# ------------------------------------------------------------------- replay

@dataclass
class Replay:
    arrays: dict
    scene: object
    max_diff: float
    lab_verified: bool
    t_success: int
    initial_dist: float
    final_dist: float
    progress: float
    margin: float


def replay_demo(d: dict, name: str, k: int) -> Replay:
    """Replay one validated demo; arrays are the episode arrays."""
    c = CONSTANTS
    scene = bind_pair(d["scene"], tuple(d["pair"]))
    scene = replace(scene, seed_path=f"human/{name}/{k}")
    world = World(scene, c)
    restore_state(world, d["start"])
    tracker = make_tracker(c, scene)
    obs, prop, priv = [world.render_obs()], [world.proprio()], \
        [world.priv_state()]
    max_diff = _full_diff(world, d["start"])
    cps = {cp["t"]: cp for cp in d["checkpoints"]}
    t_success = -1
    for t, a in enumerate(d["actions"]):
        world.step(np.asarray(a, dtype=np.float32))
        obs.append(world.render_obs())
        prop.append(world.proprio())
        priv.append(world.priv_state())
        if tracker.update(priv[-1]) and t_success < 0:
            t_success = t
        if t + 1 in cps:
            max_diff = max(max_diff, _cp_diff(world, cps[t + 1]))
    max_diff = max(max_diff, _full_diff(world, d["end"]))
    initial = make_tracker(c, scene).dists(priv[0])
    final = tracker.dists(priv[-1])
    prog = [float(np.clip(1.0 - f / i, 0.0, 1.0)) if i > 0 else 1.0
            for f, i in zip(final, initial)]
    # lab still period: zero motion, grip command unchanged, fresh tracker
    grip = float(d["actions"][-1][2])
    hold = make_tracker(c, scene)
    verified = False
    for _ in range(d["settle_steps"]):
        world.step(np.array([0.0, 0.0, grip], dtype=np.float32))
        verified = hold.update(world.priv_state()) or verified
    n = len(d["actions"])
    arrays = {
        "obs": np.stack(obs),
        "proprio": np.stack(prop).astype(np.float32),
        "actions": np.asarray(d["actions"], dtype=np.float32),
        "phase": np.full(n, PHASE_NONE, dtype=np.uint8),
        "stage": np.full(n, STAGE_NONE, dtype=np.uint8),
        "priv_state": np.stack(priv).astype(np.float32),
    }
    return Replay(arrays, scene, max_diff, bool(verified), t_success,
                  float(max(initial)), float(max(final)),
                  float(np.mean(prog)), float(c.tol_success - max(final)))


def episode_meta(d: dict, r: Replay, args_name: str, source: str,
                 page: dict, repo_root: str) -> dict:
    scene = r.scene
    n = len(d["actions"])
    return {
        "schema_version": SCHEMA_VERSION,
        "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH,
        "code_git_sha": git_sha(repo_root),
        "versions": dep_versions(),
        "task_family": task_family_of(scene),
        "scene": scene4_to_dict(scene),
        "scene_hash": scene4_hash(scene),
        "band": scene.band,
        "heldout": scene.heldout,
        "policy_id": POLICY_ID,
        "action_noise": 0.0,
        "seed_path": scene.seed_path,
        "T": n,
        "termination": ("human_verified" if r.lab_verified
                        else "human_unverified"),
        "success": r.lab_verified,
        "t_success": r.t_success if r.lab_verified else -1,
        "final_dist": round(r.final_dist, 6),
        "initial_dist": round(r.initial_dist, 6),
        "progress": round(r.progress, 6),
        "t_stage1": -1,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "web_source_file": source,
        "web_demo_id": d["id"],
        "web_seed": d["seed"],
        "web_seed_path": d["seed_path"],
        "web_recorded_at": d["recorded_at"],
        "web_page": page,
        "edited": d["edited"],
        "policy_steps_before": d["policy_steps_before"],
        "words": d["words"],
        "meant": d["meant"],
        "grounded": d["grounded"],
        "pair": d["pair"],
        "page_verified": d["verified"],
        "lab_verified": r.lab_verified,
        "settle_steps": d["settle_steps"],
        "start_state_restored": True,
        "max_state_diff": r.max_diff,
    }


# ---------------------------------------------------------------------- main

def import_file(path: str, out_dir: str, name: str, include: str) -> int:
    """Import `path` into `out_dir`; returns the process exit code (1 when
    any demo was refused for a replay mismatch or a bad structure)."""
    if not name or "/" in name or name == "suite":
        raise SystemExit(f"--name {name!r} must be a plain label (no '/', "
                         "not 'suite')")
    if include not in ("verified", "all"):
        raise SystemExit(f"--include {include!r}: verified | all")
    if os.path.exists(os.path.join(out_dir, "index.json")):
        raise SystemExit(f"{out_dir} already has an index.json")
    with open(path) as f:
        doc = json.load(f)
    try:
        demos = validate_export(doc)
    except Refused as e:
        raise SystemExit(f"{path}: {e}")
    os.makedirs(out_dir, exist_ok=True)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = os.path.basename(path)
    rows, truth_rows, report, refused = [], [], [], []
    for k, d in enumerate(demos):
        did = d.get("id") if isinstance(d, dict) else None
        try:
            validate_demo(d, f"demos[{k}]")
            r = replay_demo(d, name, k)
        except Refused as e:
            refused.append((k, did, str(e)))
            report.append((k, did, None, None, d.get("verified")
                           if isinstance(d, dict) else None, None,
                           f"REFUSED ({e})"))
            continue
        if r.max_diff > TOL:
            msg = f"replay differs by {r.max_diff:.3g} (> {TOL:g})"
            refused.append((k, did, msg))
            report.append((k, did, len(d["actions"]), r.max_diff,
                           d["verified"], r.lab_verified,
                           "REFUSED (replay mismatch)"))
            continue
        if d["verified"] is not None and d["verified"] != r.lab_verified:
            print(f"WARNING demos[{k}] {did}: page verified="
                  f"{d['verified']} but lab rule says {r.lab_verified} "
                  "(positions agree)", file=sys.stderr)
        if include == "verified" and not r.lab_verified:
            report.append((k, did, len(d["actions"]), r.max_diff,
                           d["verified"], r.lab_verified,
                           "dropped (not verified)"))
            continue
        meta = episode_meta(d, r, name, source, doc["page"], repo_root)
        ep_id, _ = write_episode(out_dir, r.arrays, meta)
        rows.append({"episode_id": ep_id, "seed_path": meta["seed_path"],
                     "scene_hash": meta["scene_hash"], "band": meta["band"],
                     "heldout": meta["heldout"], "success": meta["success"],
                     "termination": meta["termination"], "T": meta["T"],
                     "web_demo_id": d["id"], "edited": d["edited"],
                     "lab_verified": r.lab_verified,
                     "page_verified": d["verified"],
                     "flag": None if r.lab_verified else "unverified"})
        truth_rows.append(scene_row(meta["scene"], meta["scene_hash"],
                                    _Res(meta, r)))
        report.append((k, did, len(d["actions"]), r.max_diff, d["verified"],
                       r.lab_verified, "kept"))
    index = {
        "argv": sys.argv, "mode": "human_demos", "suite": None,
        "seed_namespace": f"human/{name}", "policy_id": POLICY_ID,
        "action_noise": 0.0, "constants_hash": CONSTANTS_HASH,
        "source_file": source, "include": include, "page": doc["page"],
        "start_state_restored": True,
        "episodes": rows,
        "counts": {"total": len(rows),
                   "successes": sum(1 for r_ in rows if r_["success"]),
                   "unverified": sum(1 for r_ in rows
                                     if not r_["lab_verified"]),
                   "refused": len(refused),
                   "dropped_unverified": sum(
                       1 for x in report if x[6].startswith("dropped"))},
        "bands": None,
        "truth": {"rows": truth_rows, "aggregate": aggregate(truth_rows)},
    }
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    _print_table(report, index["counts"], len(demos))
    for k, did, msg in refused:
        print(f"REFUSED demos[{k}] {did}: {msg}", file=sys.stderr)
    return 1 if refused else 0


@dataclass
class _Res:
    """The scene_row view of an imported demo."""
    success: bool
    termination: str
    t_success: int
    T: int
    initial_dist: float
    final_dist: float
    progress: float
    margin: float
    t_stage1: int

    def __init__(self, meta: dict, r: Replay):
        self.success = meta["success"]
        self.termination = meta["termination"]
        self.t_success = meta["t_success"]
        self.T = meta["T"]
        self.initial_dist = r.initial_dist
        self.final_dist = r.final_dist
        self.progress = r.progress
        self.margin = r.margin
        self.t_stage1 = -1


def _print_table(report: list, counts: dict, n_demos: int) -> None:
    print(f"{'k':>3} {'id':<24} {'steps':>5} {'max diff':>10} "
          f"{'page':>6} {'lab':>6}  result")
    for k, did, steps, diff, page, lab, res in report:
        print(f"{k:>3} {str(did)[:24]:<24} "
              f"{'-' if steps is None else steps:>5} "
              f"{'-' if diff is None else format(diff, '.3g'):>10} "
              f"{str(page):>6} {str(lab):>6}  {res}")
    print(f"demos {n_demos}: kept {counts['total']} "
          f"(lab-verified {counts['total'] - counts['unverified']}, "
          f"flagged unverified {counts['unverified']}), "
          f"dropped unverified {counts['dropped_unverified']}, "
          f"refused {counts['refused']}")


def main():
    p = argparse.ArgumentParser(description="import web demonstrate "
                                "recordings as training episodes")
    p.add_argument("--in", dest="infile", required=True,
                   help="the toy-wm-demo/1 export (JSON)")
    p.add_argument("--out", required=True, help="new episode directory")
    p.add_argument("--name", required=True,
                   help="corpus label; seed paths are human/<name>/<k>")
    p.add_argument("--include", required=True, choices=["verified", "all"],
                   help="keep only lab-verified demos, or every "
                        "replay-exact demo (unverified ones flagged)")
    a = p.parse_args()
    sys.exit(import_file(a.infile, a.out, a.name, a.include))


if __name__ == "__main__":
    main()
