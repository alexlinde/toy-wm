"""Collector CLI (design §5, §6). All value-bearing args are required.

Modes:
  suite — roll the policy over every scene of a committed suite
  demos — roll over generator scenes from a non-suite seed namespace
          (tasks: commanded = F4, commanded2 = F4x2, commanded_rec = F4
          near-miss starts). --bands selects colour pairings: trained,
          heldout, all, or an explicit comma list of pairing labels
          (commanded / commanded_rec: e.g. red-cyan,green-ped;
          commanded2: cell labels e.g. red-cyan+green-ped). Episode i
          uses scene <namespace>/<i> with the instruction
          allowed[i % len(allowed)] among that scene's allowed ones; an
          index with none (or, for commanded_rec, an infeasible
          near-miss) is skipped and counted.
          Stacking (R9 design #44): `trained`, `heldout` and `all` keep
          their placement-only meanings exactly (the same instruction
          sequence for a namespace as before stacking). The keyword
          `stack` selects a scene's LEGAL stack instructions (the base a
          block; 0-2 per scene; the four <colour>-obj pairings; for
          commanded2 its legal stack cells "A on a tile or the pedestal,
          then B on A", A a block, labelled e.g. red-ped+green-obj);
          explicit labels may name stack pairings / cells. Every episode
          a legal stack instruction: --task commanded --bands stack
          (scenes without one are skipped and counted). commanded_rec
          has no stack instructions.

Failures are recorded, never dropped: success-only filtering is a named
downstream choice (LEARNINGS A9).
"""

import argparse
import datetime
import json
import os
import sys

from dataclasses import dataclass

from toy_wm.data.rollout import (ARRANGE_KINDS, ArrangeSpec,
                                 ArrangementInfeasible, PerturbSpec,
                                 ShakeSpec, rollout, rollout_takeover)
from toy_wm.data.schema import SCHEMA_VERSION, write_episode
from toy_wm.eval.truth import aggregate, scene_row
from toy_wm.teachers.push import STOP_FRAC_V1, STOP_FRAC_V2, PushTeacher
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
from toy_wm.util import dep_versions, git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.scenes import load_suite
from toy_wm.world.scenes4 import (DEST_OBJ, INSTRUCTIONS4X2,
                                  INSTRUCTIONS4X2_STACK, SCENE_DICT_V,
                                  RecoveryInfeasible, bind_instruction,
                                  bind_instructions2, cell2_label,
                                  cell2_pairings, demo_recovery4,
                                  demo_scene4, is_heldout, pair_from_label,
                                  pair_label, scene4_from_dict, scene4_hash,
                                  scene4_to_dict, scene_pairings,
                                  scene_stack_pairings, stack2_legal)

# demos-mode --bands keywords (each used alone). trained / heldout / all:
# placement instructions only (meanings unchanged by stacking); stack: the
# scene's legal stack instructions (R9 design #44)
BAND_KEYWORDS = ("trained", "heldout", "all", "stack")


def check_bands(task: str, bands: list) -> None:
    """Validate a demos-mode --bands list for `task`; raises ValueError.
    A keyword stands alone; otherwise every entry is a pairing label
    (commanded, commanded_rec) or a two-pairing cell label with distinct
    object colours and distinct destinations (commanded2)."""
    if task not in ("commanded", "commanded_rec", "commanded2"):
        raise ValueError(f"unknown task {task!r}")
    if not bands:
        raise ValueError("--bands is empty")
    if any(b in BAND_KEYWORDS for b in bands):
        if len(bands) != 1:
            raise ValueError(f"a --bands keyword stands alone: {bands}")
        if bands == ["stack"] and task == "commanded_rec":
            raise ValueError("commanded_rec has no stack instructions")
        return
    for b in bands:
        parts = b.split("+")
        if len(parts) != (2 if task == "commanded2" else 1):
            raise ValueError(f"band {b!r} is not a "
                             f"{'cell' if task == 'commanded2' else 'pairing'}"
                             f" label for task {task}")
        pairs = [pair_from_label(x) for x in parts]
        if len(pairs) == 2 and (pairs[0][0] == pairs[1][0]
                                or pairs[0][1] == pairs[1][1]):
            raise ValueError(f"band {b!r}: objects and destinations must "
                             "be distinct")
        if len(pairs) == 2 and pairs[0][1] == DEST_OBJ:
            raise ValueError(f"band {b!r}: a stack clause comes second")
        if task == "commanded_rec" and pairs[0][1] == DEST_OBJ:
            raise ValueError(f"band {b!r}: commanded_rec has no stack "
                             "instructions")


def _band_allows(bands: list, label: str, heldout: bool) -> bool:
    """For a PLACEMENT candidate under a keyword, or any candidate under
    explicit labels (stack candidates under `stack`: _stack_allowed)."""
    if bands == ["stack"]:
        return False
    if bands == ["trained"]:
        return not heldout
    if bands == ["heldout"]:
        return heldout
    if bands == ["all"]:
        return True
    return label in bands


def _stack_allowed(bands: list, label: str) -> bool:
    """A legal stack candidate: under `stack`, or named explicitly; never
    under trained / heldout / all."""
    if bands == ["stack"]:
        return True
    if bands[0] in BAND_KEYWORDS:
        return False
    return label in bands


def allowed_instructions(scene, bands: list, with_stack: bool) -> list:
    """The scene's six placement slot-instructions (INSTRUCTIONS4 order)
    whose pairing --bands allows, then, with_stack, its legal stack
    instructions (INSTRUCTIONS4_STACK order) that `stack` or an explicit
    label selects."""
    out = [inst for inst, pair in scene_pairings(scene)
           if _band_allows(bands, pair_label(pair), is_heldout(pair))]
    if with_stack:
        out += [inst for inst, pair in scene_stack_pairings(scene)
                if _stack_allowed(bands, pair_label(pair))]
    return out


def allowed_cells(scene, bands: list) -> list:
    """The scene's twelve ordered placement cells (INSTRUCTIONS4X2 order)
    whose two pairings --bands allows (held out iff either pairing is),
    then its legal stack cells (INSTRUCTIONS4X2_STACK order) that `stack`
    or an explicit cell label selects."""
    out = []
    for pairs in INSTRUCTIONS4X2:
        prs = cell2_pairings(scene, pairs)
        if _band_allows(bands, cell2_label(prs),
                        any(is_heldout(p) for p in prs)):
            out.append(pairs)
    for pairs in INSTRUCTIONS4X2_STACK:
        if stack2_legal(scene, pairs) and _stack_allowed(
                bands, cell2_label(cell2_pairings(scene, pairs))):
            out.append(pairs)
    return out


def scene_dict_of(scene) -> dict:
    return scene4_to_dict(scene)


def scene_hash_of(scene) -> str:
    return scene4_hash(scene)


def any_scene_from_dict(d: dict):
    if d.get("v") != SCENE_DICT_V:
        raise ValueError(f"unsupported scene dict (v={d.get('v')!r}): only "
                         f"world-v5 F4 / F4x2 scenes (v={SCENE_DICT_V}) are "
                         "supported")
    return scene4_from_dict(d)


def task_family_of(scene) -> str:
    if hasattr(scene, "pairs"):
        return "commanded2_v1"
    return "commanded_v1"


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
    if scene.goal_kind == "obj":
        from toy_wm.teachers.stack import StackTeacher
        return StackTeacher(CONSTANTS)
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
    return Seq4x2Teacher(CONSTANTS,
                         tuple(scene.objects[o].color_idx
                               for o, _g in scene.pairs),
                         plan_methods(scene, CONSTANTS))


def make_policy(name: str, seed_path: str, device: str):
    if name == "teacher:push_v1":
        return PushTeacher(CONSTANTS, STOP_FRAC_V1)
    if name == "teacher:push_v2":
        return PushTeacher(CONSTANTS, STOP_FRAC_V2)
    if name == "teacher:pick_place":
        from toy_wm.teachers.pick_place import PickPlaceTeacher
        return PickPlaceTeacher(CONSTANTS,
                                CONSTANTS.ground_z + CONSTANTS.ped_height)
    if name == "teacher:auto4":
        return _auto4_policy(STOP_FRAC_V1)
    if name == "teacher:auto4_v2":
        return _auto4_policy(STOP_FRAC_V2)
    if name == "teacher:auto4_v3":
        # R9 amendment #34: push-or-carry re-derived every step from what
        # is observed, plus the push from the pedestal top
        # (toy_wm/teachers/auto4.py)
        # A stack instruction (R9 design #44) is served by stack_v1.
        from toy_wm.teachers.auto4 import Auto4V3Teacher
        scene = _POLICY_SCENE.get("scene")
        if scene is None or not hasattr(scene, "goal_kind"):
            raise ValueError("teacher:auto4_v3 requires a bound F4 scene")
        if scene.goal_kind == "obj":
            from toy_wm.teachers.stack import StackTeacher
            return StackTeacher(CONSTANTS)
        return Auto4V3Teacher(CONSTANTS, CONSTANTS.ground_z
                              + (CONSTANTS.ped_height
                                 if scene.goal_kind == "ped" else 0.0))
    if name == "teacher:auto4x2_v2":
        return _auto4x2_policy()
    if name == "teacher:stack_v1":
        # R9 design #44: stack instructions only
        from toy_wm.teachers.stack import StackTeacher
        scene = _POLICY_SCENE.get("scene")
        if scene is None or getattr(scene, "goal_kind", None) != "obj":
            raise ValueError("teacher:stack_v1 requires a bound stack "
                             "scene")
        return StackTeacher(CONSTANTS)
    if name == "teacher:carry4_v2":
        # R9 amendment #22: carry for every destination, plus the
        # clear-the-stack rule (toy_wm/teachers/carry4.py)
        from toy_wm.teachers.carry4 import Carry4Teacher
        scene = _POLICY_SCENE.get("scene")
        if scene is None or not hasattr(scene, "goal_kind"):
            raise ValueError("teacher:carry4_v2 requires a bound F4 scene")
        return Carry4Teacher(CONSTANTS, CONSTANTS.ground_z
                             + (CONSTANTS.ped_height
                                if scene.goal_kind == "ped" else 0.0))
    if name == "play:v1":
        # R9 amendment #5: seeded task-free play (never imitated)
        from toy_wm.data.play import PlayPolicy
        return PlayPolicy(CONSTANTS, seed_path)
    if name.startswith("ckpt:"):
        if not device:
            raise ValueError("ckpt policies require an explicit --device")
        from toy_wm.train.dataset import instr_ids
        from toy_wm.train.policy import CheckpointPolicy
        # the scene's instruction ids, computed once per policy (= per
        # scene). No scene bound -> None (the policy then raises).
        scene = _POLICY_SCENE.get("scene")
        instr = instr_ids(scene_dict_of(scene)) if scene is not None \
            else None
        return CheckpointPolicy.from_file(name.split(":", 1)[1], device,
                                          seed_path, instr)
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
                  record_obs: bool, device: str, perturb, takeover, shake,
                  arrange):
    """perturb: PerturbSpec | None; takeover: TakeoverSpec | None;
    arrange: ArrangeSpec | None (raises ArrangementInfeasible, nothing
    written, when the arrangement does not apply or does not hold). Returns
    (episode_id, scene_hash, result); for a takeover scene the driver
    solved, nothing is written and (None, scene_hash, None) is returned."""
    _POLICY_SCENE["scene"] = scene
    extra_meta = {}
    extra_arrays = {}
    if arrange is not None and takeover is not None:
        raise ValueError("--arrange and takeover are mutually exclusive")
    if takeover is None:
        policy = make_policy(policy_name, scene.seed_path, device)
        res = rollout(scene, policy, CONSTANTS, action_noise,
                      scene.seed_path, record_obs, perturb, shake, arrange)
        if arrange is not None:
            extra_meta["arrange"] = res.arrange_meta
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
        "heldout": scene.heldout,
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


def demo_scenes(task: str, namespace: str, n_scenes: int, bands: list,
                suite_hashes: frozenset) -> tuple:
    """The first n_scenes demo scenes of `task` under --bands: index i
    uses scene <namespace>/<i> bound to allowed[i % len(allowed)] (the
    scene's allowed slot-instructions, or ordered cells for commanded2);
    an index with none allowed, or (commanded_rec) no legal near-miss for
    the pick, is skipped and counted. -> (scenes, skipped counts)."""
    check_bands(task, bands)
    skipped = {"no_allowed": 0, "infeasible": 0}
    scenes = []
    cap = 50 * n_scenes + 100
    i = 0
    while len(scenes) < n_scenes:
        if i >= cap:
            raise RuntimeError(
                f"{task}: only {len(scenes)}/{n_scenes} scenes from "
                f"{cap} indices of {namespace} (bands {bands})")
        base = demo_scene4(namespace, i, CONSTANTS, suite_hashes)
        allowed = allowed_cells(base, bands) if task == "commanded2" \
            else allowed_instructions(base, bands, task == "commanded")
        if not allowed:
            skipped["no_allowed"] += 1
            i += 1
            continue
        pick = allowed[i % len(allowed)]
        if task == "commanded":
            scenes.append(bind_instruction(base, *pick))
        elif task == "commanded2":
            scenes.append(bind_instructions2(base, pick))
        else:
            # R7 amendment #12: near-miss start for the picked instruction
            try:
                rec = demo_recovery4(namespace, i, pick[0], pick[1],
                                     CONSTANTS, suite_hashes)
            except RecoveryInfeasible:
                skipped["infeasible"] += 1
                i += 1
                continue
            scenes.append(bind_instruction(rec, *pick))
        i += 1
    return scenes, skipped


def run_collection(mode: str, suite_path: str, episodes: int, namespace: str,
                   bands: list, policy_name: str, action_noise: float,
                   out_dir: str, device: str, task: str, perturb,
                   takeover, shake, arrange) -> dict:
    if takeover is not None and mode != "demos":
        raise ValueError("takeover demos are demos-mode only")
    if arrange is not None and takeover is not None:
        raise ValueError("--arrange and takeover are mutually exclusive")
    # takeover: scenes the driver solves yield no episode, so generate a
    # pool of candidate scenes and stop once `episodes` are produced.
    # arrange (demos): an index whose arrangement is infeasible or does
    # not hold is skipped and counted; the pool is likewise oversized and
    # collection stops at `episodes` (fewer is an error).
    pooled = takeover is not None or arrange is not None
    n_scenes = episodes if not pooled else 4 * episodes + 50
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
        scenes, skipped = demo_scenes(task, namespace, n_scenes, bands,
                                      suite_hashes)

    index_rows, truth_rows = [], []
    n_driver_solved = 0
    arr_skipped = {"arrange_infeasible": 0, "arrange_not_held": 0}
    for scene in scenes:
        if pooled and mode == "demos" and len(index_rows) >= episodes:
            break
        try:
            ep_id, sh, res = collect_scene(
                scene, policy_name, action_noise, out_dir, True, device,
                perturb, takeover, shake, arrange)
        except ArrangementInfeasible as e:
            arr_skipped["arrange_" + e.reason] += 1
            continue
        if res is None:
            n_driver_solved += 1
            continue
        index_rows.append({
            "episode_id": ep_id, "seed_path": scene.seed_path,
            "scene_hash": sh, "band": scene.band,
            "heldout": scene.heldout, "success": res.success,
            "termination": res.termination, "T": res.T,
        })
        truth_rows.append(scene_row(scene_dict_of(scene), sh, res))

    if arrange is not None and mode == "demos" and len(index_rows) < episodes:
        raise RuntimeError(f"arrange {arrange.kind}: only {len(index_rows)}/"
                           f"{episodes} episodes from {n_scenes} candidate "
                           f"scenes ({arr_skipped})")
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
        "constants_hash": CONSTANTS_HASH,
        "episodes": index_rows,
        "counts": {"total": len(index_rows),
                   "successes": sum(1 for r in index_rows if r["success"])},
        "bands": bands if mode == "demos" else None,
        "truth": {"rows": truth_rows, "aggregate": aggregate(truth_rows)},
    }
    if mode == "demos":
        index["counts"]["skipped_indices"] = skipped
    if perturb is not None:
        index["perturb"] = perturb.to_dict()
    if shake is not None:
        index["shake"] = shake.to_dict()
    if arrange is not None:
        index["arrange"] = arrange.to_dict()
        index["counts"]["skipped_arrange"] = arr_skipped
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
                   help="mode=demos: trained | heldout | all (placements "
                        "only) | stack (legal stack instructions), or a "
                        "comma list of pairing labels (red-cyan,green-ped,"
                        "red-obj; commanded2: red-cyan+green-ped)")
    p.add_argument("--policy", required=True)
    p.add_argument("--action-noise", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="",
                   help="required for ckpt: policies (e.g. cpu, cuda:0)")
    p.add_argument("--task", default="commanded",
                   choices=["commanded", "commanded2", "commanded_rec"],
                   help="demos-mode scene generator (suite mode auto-detects)")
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
    p.add_argument("--arrange", default=None, choices=list(ARRANGE_KINDS),
                   help="start arrangement (single kind; omitted = off): "
                        "wall | top | under | occupied (R9 amendment #22)")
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
    if a.arrange is not None:
        arrange = ArrangeSpec(a.arrange)
        arrange.validate()
        if a.takeover_driver is not None:
            p.error("--arrange and --takeover-* are exclusive")
    else:
        arrange = None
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

    if a.mode == "suite" and not a.suite:
        p.error("--suite is required in mode=suite")
    if a.mode == "demos":
        for arg in ("episodes", "seed_namespace", "bands"):
            if getattr(a, arg) is None:
                p.error(f"--{arg.replace('_', '-')} is required in mode=demos")
        bands = a.bands.split(",")
        try:
            check_bands(a.task, bands)
        except ValueError as e:
            p.error(str(e))
    else:
        bands = []

    index = run_collection(a.mode, a.suite, a.episodes or 0,
                                    a.seed_namespace or "", bands, a.policy,
                                    a.action_noise, a.out, a.device, a.task,
                                    perturb, takeover, shake, arrange)
    c = index["counts"]
    extra = (f", {c['driver_solved']} driver-solved scenes skipped"
             if "driver_solved" in c else "")
    if "skipped_indices" in c:
        sk = c["skipped_indices"]
        extra += (f", indices skipped: {sk['no_allowed']} with no allowed "
                  f"instruction, {sk['infeasible']} infeasible near-miss")
    if "skipped_arrange" in c:
        extra += f", arrangement skips: {c['skipped_arrange']}"
    print(f"collected {c['total']} episodes ({c['successes']} successes"
          f"{extra}) -> {a.out}")


if __name__ == "__main__":
    main()
