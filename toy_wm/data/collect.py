"""Collector CLI (design §5, §6). All value-bearing args are required.

Modes:
  suite — roll the policy over every scene of a committed suite
  demos — roll over generator scenes from a non-suite seed namespace

Failures are recorded, never dropped: success-only filtering is a named
downstream choice (LEARNINGS A9).
"""

import argparse
import datetime
import json
import os
import sys

from dataclasses import dataclass

from toy_wm.data.rollout import (PerturbSpec, ShakeSpec, rollout, rollout_takeover)
from toy_wm.data.schema import SCHEMA_VERSION, write_episode
from toy_wm.eval.truth import aggregate, scene_row
from toy_wm.teachers.push import STOP_FRAC_V1, STOP_FRAC_V2, PushTeacher
from toy_wm.teachers.push2 import (REOPEN_FRAC_V1, REOPEN_FRAC_V2,
                                   Push2Teacher)
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
from toy_wm.util import dep_versions, git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.scenes import (BANDS, demo_scene, load_suite, scene_from_dict,
                                 scene_hash, scene_to_dict)
from toy_wm.world.scenes2 import (BANDS2, demo_scene2, scene2_from_dict,
                                  scene2_hash, scene2_to_dict)
from toy_wm.world.scenes3 import (BANDS3, demo_scene3, scene3_from_dict,
                                  scene3_hash, scene3_to_dict)
from toy_wm.world.scenes4 import (INSTRUCTIONS4, INSTRUCTIONS4X2,
                                  RecoveryInfeasible, bind_instruction,
                                  bind_instructions2, cell2_from_label,
                                  cell2_label,
                                  demo_recovery4, demo_scene4,
                                  scene4_from_dict, scene4_hash,
                                  scene4_to_dict)
from toy_wm.world.scenes6 import (BAND6, demo_scene6, scene6_from_dict,
                                  scene6_hash, scene6_to_dict)

# F4 instruction cells, as the demos-mode "bands" vocabulary
CELLS4 = tuple(f"o{o}_{g}" for o, g in INSTRUCTIONS4)
# F4x2 ordered two-pair cells (e.g. "o0_tile_a+o1_ped"), all 12
CELLS4X2 = tuple(cell2_label(p) for p in INSTRUCTIONS4X2)


def scene_dict_of(scene) -> dict:
    if hasattr(scene, "tf_kind"):
        return scene6_to_dict(scene)
    if hasattr(scene, "tile_xa"):
        return scene4_to_dict(scene)
    if hasattr(scene, "ped_x"):
        return scene3_to_dict(scene)
    if hasattr(scene, "goals"):
        return scene2_to_dict(scene)
    return scene_to_dict(scene)


def scene_hash_of(scene) -> str:
    if hasattr(scene, "tf_kind"):
        return scene6_hash(scene)
    if hasattr(scene, "tile_xa"):
        return scene4_hash(scene)
    if hasattr(scene, "ped_x"):
        return scene3_hash(scene)
    if hasattr(scene, "goals"):
        return scene2_hash(scene)
    return scene_hash(scene)


def any_scene_from_dict(d: dict):
    if d.get("v") == 6:
        return scene6_from_dict(d)
    if d.get("v") == 4:
        return scene4_from_dict(d)
    if d.get("v") == 3:
        return scene3_from_dict(d)
    if d.get("v") == 2:
        return scene2_from_dict(d)
    return scene_from_dict(d)

def task_family_of(scene) -> str:
    if hasattr(scene, "tf_kind"):
        return scene.tf_kind
    if hasattr(scene, "pairs"):
        return "commanded2_v1"
    if hasattr(scene, "tile_xa"):
        return "commanded_v1"
    if hasattr(scene, "ped_x"):
        return "pick_place_v1"
    if hasattr(scene, "goals") and len(scene.goals) > 1:
        return "push_push_v1"
    return "push_to_goal"


def _auto4_policy(stop_frac: float):
    # F4 (world v3): per-scene dispatch by the bound instruction —
    # ped goal -> place; tile goal -> push, EXCEPT when the other
    # object blocks the push corridor (train delivery is unreliable
    # near tolerance: solver spring-back), where the demonstrator
    # CARRIES to the tile. Method is a pure function of initial
    # geometry — no demonstrator ambiguity is introduced.
    from toy_wm.teachers.pick_place import PickPlaceTeacher
    scene = _POLICY_SCENE.get("scene")
    if scene is None or not hasattr(scene, "goal_kind"):
        raise ValueError("teacher:auto4[_v2] requires a bound F4 scene")
    if scene.goal_kind == "ped":
        return PickPlaceTeacher(CONSTANTS,
                                CONSTANTS.ground_z + CONSTANTS.ped_height)
    tgt = scene.objects[scene.target_idx]
    blocked = auto4_corridor_blocked(
        tgt.x0, scene.goal_x, tuple(o.x0 for i, o in enumerate(scene.objects)
                                    if i != scene.target_idx))
    return PickPlaceTeacher(CONSTANTS, CONSTANTS.ground_z) if blocked \
        else PushTeacher(CONSTANTS, stop_frac)


def _auto4x2_policy():
    # F4x2: sequential composition, per-pair method fixed from the bound
    # scene's geometry (toy_wm/teachers/seq4x2.py)
    from toy_wm.teachers.seq4x2 import Seq4x2Teacher, plan_methods
    scene = _POLICY_SCENE.get("scene")
    if scene is None or not hasattr(scene, "pairs"):
        raise ValueError("teacher:auto4x2_v2 requires a bound F4x2 scene")
    return Seq4x2Teacher(CONSTANTS, scene.pairs,
                         plan_methods(scene, CONSTANTS))


def parse_rl_spec(name: str) -> tuple:
    """'rl:PATH' -> (PATH, None: scale from the checkpoint);
    'rl:PATH@S' -> (PATH, float(S)) when the suffix after the LAST '@'
    parses as a float (a path containing '@' otherwise stays whole)."""
    rest = name.split(":", 1)[1]
    head, sep, tail = rest.rpartition("@")
    if sep:
        try:
            return head, float(tail)
        except ValueError:
            pass
    return rest, None


def make_policy(name: str, seed_path: str, device: str):
    if name == "teacher:push_v1":
        return PushTeacher(CONSTANTS, STOP_FRAC_V1)
    if name == "teacher:push_v2":
        return PushTeacher(CONSTANTS, STOP_FRAC_V2)
    if name == "teacher:push2_color":
        return Push2Teacher(CONSTANTS, "color", seed_path,
                            STOP_FRAC_V1, REOPEN_FRAC_V1)
    if name == "teacher:push2_color_v2":
        return Push2Teacher(CONSTANTS, "color", seed_path,
                            STOP_FRAC_V2, REOPEN_FRAC_V2)
    if name == "teacher:pick_place":
        from toy_wm.teachers.pick_place import PickPlaceTeacher
        return PickPlaceTeacher(CONSTANTS,
                                CONSTANTS.ground_z + CONSTANTS.ped_height)
    if name == "teacher:auto4":
        return _auto4_policy(STOP_FRAC_V1)
    if name == "teacher:auto4_v2":
        return _auto4_policy(STOP_FRAC_V2)
    if name == "teacher:auto4x2_v2":
        return _auto4x2_policy()
    if name.startswith("ckpt:"):
        if not device:
            raise ValueError("ckpt policies require an explicit --device")
        from toy_wm.train.dataset import instr_ids
        from toy_wm.train.policy import CheckpointPolicy
        # the scene's instruction ids, computed once per policy (= per
        # scene); instr != "none" checkpoints need them, others ignore
        # them. No scene bound -> None (instruction models then raise).
        scene = _POLICY_SCENE.get("scene")
        instr = instr_ids(scene_dict_of(scene)) if scene is not None \
            else None
        return CheckpointPolicy.from_file(name.split(":", 1)[1], device,
                                          seed_path, _POLICY_SCENE["sampler"],
                                          _POLICY_SCENE["noise_salt"], instr)
    if name.startswith("rl:"):
        # R6 RL checkpoint (toy_wm/rl/policy.py): frozen base + critic +
        # edit actor, OTF argmax, mean edit. Its draw scheme is DDIM-10.
        if not device:
            raise ValueError("rl policies require an explicit --device")
        if _POLICY_SCENE["sampler"] != "ddim10":
            raise ValueError("rl: policies require --sampler ddim10, got "
                             f"{_POLICY_SCENE['sampler']!r}")
        from toy_wm.rl.policy import RLPolicy
        path, scale = parse_rl_spec(name)
        return RLPolicy.from_file(path, device, seed_path,
                                  _POLICY_SCENE["noise_salt"], scale)
    raise ValueError(f"unknown policy {name!r}")


_POLICY_SCENE = {}


@dataclass
class TakeoverSpec:
    """Intervention-style demos: `driver` (a make_policy spec) acts for
    t_star ~ U[lo, hi] steps, then the collection policy takes over."""
    driver: str
    lo: int
    hi: int


def collect_scene(scene, policy_name: str, action_noise: float, out_dir: str,
                  record_obs: bool, device: str, perturb, takeover, shake):
    """perturb: PerturbSpec | None; takeover: TakeoverSpec | None. Returns
    (episode_id, scene_hash, result); for a takeover scene the driver
    solved, nothing is written and (None, scene_hash, None) is returned."""
    _POLICY_SCENE["scene"] = scene
    extra_meta = {}
    extra_arrays = {}
    if takeover is None:
        policy = make_policy(policy_name, scene.seed_path, device)
        res = rollout(scene, policy, CONSTANTS, action_noise,
                      scene.seed_path, record_obs, perturb, shake)
        if shake is not None:
            extra_meta["shake"] = {"spec": shake.to_dict(),
                                   "schedule": res.shake_schedule}
        if perturb is not None:
            extra_meta["perturb"] = {"spec": perturb.to_dict(),
                                     "schedule": res.perturb_schedule}
            extra_arrays["exec_actions"] = res.exec_actions
    else:
        if action_noise > 0.0:
            raise ValueError("takeover demos require --action-noise 0.0")
        driver = make_policy(takeover.driver, scene.seed_path, device)
        _POLICY_SCENE["scene"] = scene
        policy = make_policy(policy_name, scene.seed_path, device)
        out = rollout_takeover(scene, driver, policy, CONSTANTS,
                               scene.seed_path, record_obs, takeover.lo,
                               takeover.hi, perturb, shake)
        if out.driver_solved:
            return None, scene_hash_of(scene), None
        res = out.res
        extra_meta["takeover_t"] = out.t_star
        extra_meta["driver_policy_id"] = takeover.driver
        extra_meta["takeover_range"] = [takeover.lo, takeover.hi]
        if shake is not None:
            extra_meta["shake"] = {"spec": shake.to_dict(),
                                   "schedule": out.driver_shake,
                                   "phase": "driver"}
        if perturb is not None:
            extra_meta["perturb"] = {"spec": perturb.to_dict(),
                                     "schedule": out.driver_perturb,
                                     "phase": "driver"}
    sh = scene_hash_of(scene)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH,
        "code_git_sha": git_sha(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))),
        "versions": dep_versions(),
        "task_family": task_family_of(scene),
        "scene": scene_dict_of(scene),
        "scene_hash": sh,
        "band": scene.band,
        "policy_id": policy_name,
        "action_noise": action_noise,
        "seed_path": scene.seed_path,
        "T": res.T,
        "termination": res.termination,
        "success": res.success,
        "t_success": res.t_success,
        "final_dist": round(res.final_dist, 6),
        "initial_dist": round(res.initial_dist, 6),
        "progress": round(res.progress, 6),
        "t_stage1": res.t_stage1,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    meta.update(extra_meta)
    arrays = {"obs": res.obs, "proprio": res.proprio, "actions": res.actions,
              "phase": res.phase, "stage": res.stage,
              "priv_state": res.priv_state}
    arrays.update(extra_arrays)
    ep_id, path = write_episode(out_dir, arrays, meta)
    return ep_id, sh, res


def run_collection(mode: str, suite_path: str, episodes: int, namespace: str,
                   bands: list, policy_name: str, action_noise: float,
                   out_dir: str, device: str, task: str, marker: int,
                   sampler: str, noise_salt: str, perturb,
                   takeover, shake) -> dict:
    if takeover is not None and mode != "demos":
        raise ValueError("takeover demos are demos-mode only")
    # takeover: scenes the driver solves yield no episode, so generate a
    # pool of candidate scenes and stop once `episodes` are produced
    n_scenes = episodes if takeover is None else 4 * episodes + 50
    _POLICY_SCENE["sampler"] = sampler
    _POLICY_SCENE["noise_salt"] = noise_salt
    os.makedirs(out_dir, exist_ok=True)
    scenes = []
    if mode == "suite":
        suite = load_suite(suite_path)
        for rec in suite["scenes"]:
            scenes.append(any_scene_from_dict(rec["scene"]))
        suite_hashes = frozenset(r["scene_hash"] for r in suite["scenes"])
    else:
        committed = set()
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        suites_dir = os.path.join(repo_root, "suites")
        if os.path.isdir(suites_dir):
            for sp in sorted(os.listdir(suites_dir)):
                if sp.endswith(".json"):
                    with open(os.path.join(suites_dir, sp)) as f:
                        committed.update(
                            r["scene_hash"] for r in json.load(f)["scenes"])
        suite_hashes = frozenset(committed)
        if task == "commanded":
            # "bands" entries are instruction cells (CELLS4 vocabulary)
            for i in range(n_scenes):
                cell = bands[i % len(bands)]
                slot, goal = int(cell[1]), cell[3:]
                base = demo_scene4(namespace, i, CONSTANTS, suite_hashes)
                scenes.append(bind_instruction(base, slot, goal,
                                               bool(marker)))
        elif task == "commanded2":
            # F4x2: "bands" entries are ordered two-pair cells (CELLS4X2);
            # marker-free only (bind_instructions2 enforces it too)
            if marker:
                raise ValueError("task commanded2 is marker-free: "
                                 "--marker must be 0")
            for i in range(n_scenes):
                pairs = cell2_from_label(bands[i % len(bands)])
                base = demo_scene4(namespace, i, CONSTANTS, suite_hashes)
                scenes.append(bind_instructions2(base, pairs, False))
        elif task == "commanded_rec":
            # R7 amendment #12: F4 near-miss starts, same cell vocabulary.
            # An index with no legal near-miss (RecoveryInfeasible, ~4%)
            # is skipped; cells cycle over the scenes actually produced.
            i = 0
            while len(scenes) < n_scenes:
                if i >= 4 * n_scenes + 50:
                    raise RuntimeError("commanded_rec: too many infeasible "
                                       f"indices in {namespace}")
                cell = bands[len(scenes) % len(bands)]
                slot, goal = int(cell[1]), cell[3:]
                try:
                    base = demo_recovery4(namespace, i, slot, goal,
                                          CONSTANTS, suite_hashes)
                except RecoveryInfeasible:
                    i += 1
                    continue
                i += 1
                scenes.append(bind_instruction(base, slot, goal,
                                               bool(marker)))
        elif task in ("tf1", "tf2"):
            # R6 teacher-free families (R7 footholds/distil rollouts): the
            # single band "T"; same generator as the RL registry
            for i in range(n_scenes):
                scenes.append(demo_scene6(task, namespace, i, CONSTANTS,
                                          suite_hashes))
        else:
            from toy_wm.world.scenes2 import recovery_scene2
            gen = {"push": demo_scene, "push2": demo_scene2,
                   "pick": demo_scene3, "recovery2": recovery_scene2}[task]
            for i in range(n_scenes):
                band = bands[i % len(bands)]
                scenes.append(gen(namespace, i, band, CONSTANTS,
                                  suite_hashes))

    index_rows, truth_rows = [], []
    n_driver_solved = 0
    for scene in scenes:
        if takeover is not None and len(index_rows) >= episodes:
            break
        ep_id, sh, res = collect_scene(scene, policy_name, action_noise,
                                       out_dir, True, device, perturb,
                                       takeover, shake)
        if res is None:
            n_driver_solved += 1
            continue
        index_rows.append({
            "episode_id": ep_id, "seed_path": scene.seed_path,
            "scene_hash": sh, "band": scene.band, "success": res.success,
            "termination": res.termination, "T": res.T,
        })
        truth_rows.append(scene_row(scene_dict_of(scene), sh, res))

    if takeover is not None and len(index_rows) < episodes:
        raise RuntimeError(f"takeover: only {len(index_rows)}/{episodes} "
                           f"episodes from {n_scenes} candidate scenes "
                           f"({n_driver_solved} driver-solved)")
    index = {
        "argv": sys.argv,
        "mode": mode,
        "suite": suite_path if mode == "suite" else None,
        "seed_namespace": namespace if mode == "demos" else None,
        "policy_id": policy_name,
        "action_noise": action_noise,
        "sampler": _POLICY_SCENE["sampler"],
        "noise_salt": _POLICY_SCENE["noise_salt"],
        "constants_hash": CONSTANTS_HASH,
        "episodes": index_rows,
        "counts": {"total": len(index_rows),
                   "successes": sum(1 for r in index_rows if r["success"])},
        "truth": {"rows": truth_rows, "aggregate": aggregate(truth_rows)},
    }
    if perturb is not None:
        index["perturb"] = perturb.to_dict()
    if shake is not None:
        index["shake"] = shake.to_dict()
    if takeover is not None:
        index["takeover"] = {"driver": takeover.driver, "lo": takeover.lo,
                             "hi": takeover.hi}
        index["counts"]["driver_solved"] = n_driver_solved
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    return index


def main():
    p = argparse.ArgumentParser(description="toy-wm episode collector")
    p.add_argument("--mode", required=True, choices=["suite", "demos"])
    p.add_argument("--suite", required=False, help="suite JSON (mode=suite)")
    p.add_argument("--episodes", type=int, required=False, help="mode=demos")
    p.add_argument("--seed-namespace", required=False, help="mode=demos")
    p.add_argument("--bands", required=False,
                   help="comma-separated bands, mode=demos")
    p.add_argument("--policy", required=True)
    p.add_argument("--action-noise", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="",
                   help="required for ckpt: policies (e.g. cpu, cuda:0)")
    p.add_argument("--task", default="push",
                   choices=["push", "push2", "pick", "commanded",
                            "commanded2", "commanded_rec", "recovery2",
                            "tf1", "tf2"],
                   help="demos-mode scene generator (suite mode auto-detects)")
    p.add_argument("--marker", type=int, default=0, choices=[0, 1],
                   help="task=commanded demos: render the goal marker "
                        "(goal-in-pixels corpora) or not (world-only; no "
                        "policy input carries the instruction without it)")
    p.add_argument("--sampler", default="ddpm100",
                   choices=["ddpm100", "ddim10"],
                   help="dp-head sampler for ckpt: policies (ddim10 = DDIM "
                        "eta=0, 10 steps)")
    p.add_argument("--noise-salt", default="",
                   help="eval-only salt for the sampler noise stream; '' = "
                        "legacy seeds (bit-exact)")
    p.add_argument("--perturb-bursts", type=int, default=None,
                   help="burst perturbation (group: all five or none): "
                        "number of bursts")
    p.add_argument("--perturb-len", type=int, default=None,
                   help="steps per burst")
    p.add_argument("--perturb-motion", type=float, default=None,
                   help="motion offset magnitude (action units)")
    p.add_argument("--perturb-grip-prob", type=float, default=None,
                   help="probability a burst also flips the grip command")
    p.add_argument("--perturb-window", type=int, default=None,
                   help="burst starts are uniform integers in [0, window)")
    p.add_argument("--shake-count", type=int, default=None,
                   help="scene shake (group: all three or none): number "
                        "of shakes")
    p.add_argument("--shake-speed", type=float, default=None,
                   help="impulse scale in Body.vx units (u/s)")
    p.add_argument("--shake-window", type=int, default=None,
                   help="shake steps are uniform integers in [0, window)")
    p.add_argument("--takeover-driver", default=None,
                   help="takeover demos (group: all three or none; demos "
                        "mode): driver policy spec")
    p.add_argument("--takeover-lo", type=int, default=None,
                   help="takeover step t_star ~ U[lo, hi]: lo")
    p.add_argument("--takeover-hi", type=int, default=None, help="hi")
    a = p.parse_args()

    pf = ("perturb_bursts", "perturb_len", "perturb_motion",
          "perturb_grip_prob", "perturb_window")
    if any(getattr(a, k) is not None for k in pf):
        if any(getattr(a, k) is None for k in pf):
            p.error("--perturb-* flags are all-or-none")
        perturb = PerturbSpec(a.perturb_bursts, a.perturb_len,
                              a.perturb_motion, a.perturb_grip_prob,
                              a.perturb_window)
        try:
            perturb.validate()
        except ValueError as e:
            p.error(str(e))
        if a.action_noise > 0.0:
            p.error("--perturb-* and --action-noise > 0 are exclusive")
    else:
        perturb = None
    sf = ("shake_count", "shake_speed", "shake_window")
    if any(getattr(a, k) is not None for k in sf):
        if any(getattr(a, k) is None for k in sf):
            p.error("--shake-* flags are all-or-none")
        shake = ShakeSpec(a.shake_count, a.shake_speed, a.shake_window)
        try:
            shake.validate()
        except ValueError as e:
            p.error(str(e))
        if a.action_noise > 0.0:
            p.error("--shake-* and --action-noise > 0 are exclusive")
    else:
        shake = None
    tf = ("takeover_driver", "takeover_lo", "takeover_hi")
    if any(getattr(a, k) is not None for k in tf):
        if any(getattr(a, k) is None for k in tf):
            p.error("--takeover-* flags are all-or-none")
        if a.mode != "demos":
            p.error("--takeover-* requires --mode demos")
        if a.action_noise > 0.0:
            p.error("--takeover-* requires --action-noise 0.0")
        if a.takeover_lo < 0 or a.takeover_hi < a.takeover_lo:
            p.error("--takeover-lo/hi must satisfy 0 <= lo <= hi")
        takeover = TakeoverSpec(a.takeover_driver, a.takeover_lo,
                                a.takeover_hi)
    else:
        takeover = None

    if a.task == "commanded2" and a.marker != 0:
        p.error("--task commanded2 is marker-free: --marker must be 0")
    if a.mode == "suite" and not a.suite:
        p.error("--suite is required in mode=suite")
    if a.mode == "demos":
        for arg in ("episodes", "seed_namespace", "bands"):
            if getattr(a, arg) is None:
                p.error(f"--{arg.replace('_', '-')} is required in mode=demos")
        bands = a.bands.split(",")
        valid = {"push": BANDS, "push2": BANDS2, "pick": BANDS3,
                 "commanded": CELLS4, "commanded_rec": CELLS4,
                 "commanded2": CELLS4X2,
                 "recovery2": BANDS2,
                 "tf1": (BAND6,), "tf2": (BAND6,)}[a.task]
        for b in bands:
            if b not in valid:
                p.error(f"unknown band {b!r}")
    else:
        bands = []

    index = run_collection(a.mode, a.suite, a.episodes or 0,
                           a.seed_namespace or "", bands, a.policy,
                           a.action_noise, a.out, a.device, a.task, a.marker,
                           a.sampler, a.noise_salt, perturb, takeover,
                           shake)
    c = index["counts"]
    extra = (f", {c['driver_solved']} driver-solved scenes skipped"
             if "driver_solved" in c else "")
    print(f"collected {c['total']} episodes ({c['successes']} successes"
          f"{extra}) -> {a.out}")


if __name__ == "__main__":
    main()
