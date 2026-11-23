"""System 2 drives the policy (R8 amendment #11 as revised by the
coordinator: parse once, then monitor; nothing else is hand-written).

  t = 0      grounding(words, frame) -> one or two pairs (`none`,
             `cannot` (a stack that is not allowed, amendment #44) or an
             answer that is not one or two pairs: refusal). A pair's
             destination is a tile colour, `pedestal`, or an object colour
             (on that object: the policy's DEST_OBJ). The pairs are
             written into the fixed canonical template
             `<colour> on <dest>` [`then <colour> on <dest>`]
             (tasks.canonical_prompt); every what-now call from here on
             asks with that string, never with the user's words.
             what_now(canonical, frame) -> a pair: it becomes the
             policy's 2-id instruction and the policy acts;
  every `cadence` control steps (the policy's re-plan boundary, 8):
             done(pair, frame) -> yes / no; a done call COUNTS after
             K_DONE (2) consecutive yes answers; when it counts:
             what_now(canonical, frame) -> a pair (continue: a different
             pair starts a fresh plan from the current observation; the
             same pair continues the current one), or `done` -> the still
             period (below);
  `none` / `cannot` (or a malformed answer) at a what-now call ends the
  episode as a refusal; reaching t_max (150 single / 300 two-instruction)
  first ends it as a timeout.

Still period and system success (truth): after the final `done` the
effector holds still (zero motion, grip command unchanged) and the scene's
standard tracker (make_tracker: tol_success, settled, hold_steps
consecutive steps; StackTracker for a stack row; Commanded2Tracker for
two-instruction rows), fresh at
the declaration, is stepped on each still step. The episode ends when it
fires (success) or after 2 x hold_steps still steps without firing (false
done).

What each model sees. System 2: the current observation frame and a
prompt (the user's words once, then the canonical string or `is <colour>
on <destination>`), nothing else; the policy: its frames, proprio and the
2-id instruction (CheckpointLow). The loop maps System 2's closed-
vocabulary answers to pairs and ids by table lookup and fills a fixed
template; it never parses, splits or orders the user's words. Truth (true
pairs, the single-frame rules, trackers) is computed from the live world
for BOOKKEEPING only and never reaches a model input; the two test
stand-ins that do read it are named as such (OracleSystem2 reads true
frame facts; TeacherLow is a teacher and receives ObservableState, as
teachers always do).
"""

import dataclasses

import numpy as np
import torch

from toy_wm.eval.truth import make_tracker
from toy_wm.lang import tasks
from toy_wm.lang.facts import (PEDESTAL, delivered, finished, frame_facts,
                               is_stack_dest, scene_info)
from toy_wm.lang.model import predict
from toy_wm.teachers.base import PHASE_NONE
from toy_wm.world.rng import rng_for
from toy_wm.world.scenes4 import (DEST_OBJ, DEST_PED, OBJ_COLOR_NAMES,
                                  TILE_COLOR_NAMES, Scene4Spec,
                                  bind_instruction, scene4_to_dict,
                                  stack_legal)
from toy_wm.world.world import ObsGoal, World

TERM_DONE = "done"
TERM_REFUSED = "refused"
TERM_TIMEOUT = "timeout"
TERMINATIONS = (TERM_DONE, TERM_REFUSED, TERM_TIMEOUT)
# a done call COUNTS after this many consecutive yes answers (amendment
# #11; the one-call rule lost 17 rows and none gained, #22). The web
# exporter writes it into the language manifest (`k_done`).
K_DONE = 2
# missed done: the single-frame done rule (finished, every true pair) held
# this many consecutive frames and no `done` came by the time limit
# (amendment #11, S-ii)
MISSED_DONE_RUN = 16
# the still period ends unfired (false done) after this many x hold_steps
STILL_CAP_FACTOR = 2
MAX_ANSWER = 6             # answer tokens decoded at most (answers <= 5)
STAGE_NONE = 255
GOAL_SLOT_OF_CODE = ("tile_a", "tile_b", "ped", "obj")
# a suite row's words come from rng_for(WORDS_STREAM + scene id): one draw
# per row, the same under either reference split
WORDS_STREAM = "lang/system_words/"


# ---- words, pairs and ids -------------------------------------------------------

def pair_ids(pair: tuple) -> np.ndarray:
    """(object colour, destination word) -> the policy's int64 [2] ids
    [object colour id, destination id] (DEST_PED for `pedestal`, DEST_OBJ
    for an object colour: on the other object)."""
    oc, dw = pair
    if dw == PEDESTAL:
        d = DEST_PED
    elif is_stack_dest(dw):
        d = DEST_OBJ
    else:
        d = TILE_COLOR_NAMES.index(dw)
    return np.array([OBJ_COLOR_NAMES.index(oc), d], dtype=np.int64)


def classify_whatnow(answer: tuple) -> tuple:
    """A what-now answer -> ("pair", (colour, dest)) | ("done", None) |
    ("none", None) | ("cannot", None) | ("malformed", None)."""
    answer = tuple(answer)
    if answer == (tasks.DONE,):
        return "done", None
    if answer == (tasks.NONE,):
        return "none", None
    if answer == (tasks.CANNOT,):
        return "cannot", None
    if len(answer) == 2 and _is_pair(*answer):
        return "pair", answer
    return "malformed", None


def _is_pair(oc, dw) -> bool:
    return oc in tasks.OBJ_COLOURS and (
        dw in tasks.TILE_COLOURS or dw == PEDESTAL
        or (dw in tasks.OBJ_COLOURS and dw != oc))


def classify_grounding(answer: tuple) -> tuple:
    """A grounding answer -> ("pairs", [pair, ...]) for `<c> <d>` or
    `<c> <d> then <c> <d>` | ("none", None) | ("cannot", None) |
    ("malformed", None)."""
    answer = tuple(answer)
    if answer == (tasks.NONE,):
        return "none", None
    if answer == (tasks.CANNOT,):
        return "cannot", None
    if len(answer) == 2 and _is_pair(*answer):
        return "pairs", [answer]
    if len(answer) == 5 and answer[2] == tasks.THEN and _is_pair(
            *answer[:2]) and _is_pair(*answer[3:]):
        return "pairs", [answer[:2], answer[3:]]
    return "malformed", None


def true_pairs(scene) -> tuple:
    """The scene's bound instruction(s) as (object colour, destination
    word) pairs, in order."""
    slots = scene.pairs if hasattr(scene, "pairs") else (
        (scene.obj_slot, scene.goal_slot),)
    out = []
    for o, g in slots:
        oc = OBJ_COLOR_NAMES[scene.objects[o].color_idx]
        if g == "ped":
            dw = PEDESTAL
        elif g == "obj":
            dw = OBJ_COLOR_NAMES[scene.objects[1 - o].color_idx]
        else:
            dw = TILE_COLOR_NAMES[scene.tile_colors[0 if g == "tile_a"
                                                    else 1]]
        out.append((oc, dw))
    return tuple(out)


def world_facts(c, world: World, info):
    """True single-frame facts of the live world (bookkeeping / oracle)."""
    li = world.latched_idx
    return frame_facts(c, info, world.priv_state(),
                       bool(world.grip_cmd_prev > 0.5),
                       -1 if li is None else int(li))


def instruction_clauses(c, scene, split: str) -> list:
    """The words given to the system for a suite row: one clause per bound
    instruction (row order), built with the grounding phrasing generator
    (tasks.phrase_for_pair) from the row's scene at t = 0, reference kinds
    from the `split` combinations, seeded by the scene id. Raises
    tasks.Unphraseable when the split cannot refer to a pair (a pedestal
    destination under heldout_refs)."""
    info = scene_info(scene4_to_dict(scene))
    f0 = world_facts(c, World(scene, c), info)
    rng = rng_for(WORDS_STREAM + scene.scene_id)
    return [tasks.phrase_for_pair(f0, rng, split, p)
            for p in true_pairs(scene)]


# ---- System 2 -------------------------------------------------------------------

class LearnedSystem2:
    """A trained ToyVLM: greedy decoding on (frame, prompt words) only."""

    pixel = True              # reads the observation frame

    def __init__(self, model, tok, max_trace: int):
        self.model = model
        self.tok = tok
        self.max_trace = max_trace

    def begin(self, world, info) -> None:
        """The model never sees the world; nothing to bind."""

    def ask(self, kind: str, prompt: tuple, frame: np.ndarray) -> tuple:
        tr, an = predict(self.model, self.tok, frame, list(prompt),
                         self.max_trace, MAX_ANSWER)
        return tuple(tr), tuple(an)


class OracleSystem2:
    """TEST STAND-IN: answers every call from the TRUE frame facts of the
    live world with the task functions (tasks.oracle_grounding /
    oracle_whatnow / oracle_done); the frame argument is ignored."""

    pixel = False             # answers from the world, not the frame

    def __init__(self, c):
        self.c = c
        self.world = None
        self.info = None

    def begin(self, world, info) -> None:
        self.world, self.info = world, info

    def ask(self, kind: str, prompt: tuple, frame: np.ndarray) -> tuple:
        f = world_facts(self.c, self.world, self.info)
        if kind == "grounding":
            s = tasks.oracle_grounding(f, prompt)
        elif kind == "whatnow":
            s = tasks.oracle_whatnow(self.c, f, prompt)
        elif kind == "done":
            s = tasks.oracle_done(self.c, f, prompt)
        else:
            raise ValueError(f"unknown System 2 call {kind!r}")
        return tuple(s.trace or ()), tuple(s.answer)


# ---- low-level policies ---------------------------------------------------------

def load_policy_model(path: str, device: str):
    """A policy checkpoint's model (EMA weights when saved), as
    CheckpointPolicy.from_file loads it (strict config, world-version
    guard in config_from_dict)."""
    from toy_wm.train.model import PolicyModel, config_from_dict
    ck = torch.load(path, map_location=device, weights_only=False)
    model = PolicyModel(config_from_dict(ck["config"]))
    key = "ema_state" if ck.get("ema_state") is not None else "model_state"
    model.load_state_dict(ck[key])
    return model


class CheckpointLow:
    """A trained policy under the loop. One CheckpointPolicy per episode,
    seeded exactly as collect's suite mode seeds it (seed path = the
    scene's seed_path, re-plan counter from 0), so
    with one correct pair and no switch its actions are the token-fed
    run's. A pair switch keeps the episode's policy object (its re-plan
    counter, i.e. the noise stream, and its previous-frame memory carry
    on) and drops the plan state, the remaining chunk (`buffer`, always
    empty at a re-plan boundary), and swaps the instruction ids;
    CheckpointPolicy re-plans whenever its buffer is empty, so the next act
    is a fresh plan from the current observation under the new
    instruction."""

    pixel = True

    def __init__(self, model, device: str):
        self.model = model
        self.device = device
        self.policy = None
        self.seed_path = None

    def begin(self, scene) -> None:
        self.seed_path = scene.seed_path
        self.policy = None

    def set_pair(self, pair: tuple) -> None:
        from toy_wm.train.policy import CheckpointPolicy
        ids = pair_ids(pair)
        if self.policy is None:
            self.policy = CheckpointPolicy(self.model, self.device,
                                           self.seed_path, ids)
            return
        self.policy.buffer = []
        self.policy.instr = torch.from_numpy(ids.copy())[None].to(
            self.device)

    def act(self, frame: np.ndarray, proprio: np.ndarray) -> tuple:
        return self.policy.act_pixels(frame, proprio)


class TeacherLow:
    """TEST STAND-IN low level: the standard single-instruction teacher,
    instantiated by collect.make_policy on the row's scene re-bound to the
    issued pair (bind_instruction, as collect binds a demo / suite scene),
    fed ObservableState with `goals` = the issued pair's goal. A fresh
    teacher per issued pair (teachers are stateless). A pair the scene
    cannot bind (absent colour, a stack on a ball) leaves the effector
    still."""

    pixel = False

    def __init__(self, name: str):
        self.name = name
        self.base = None
        self.teacher = None
        self.goal = None
        self.unbindable = 0

    def begin(self, scene) -> None:
        self.base = Scene4Spec(
            scene_id=scene.scene_id, seed_path=scene.seed_path,
            objects=scene.objects, tile_xa=scene.tile_xa,
            tile_xb=scene.tile_xb, tile_colors=scene.tile_colors,
            ped_x=scene.ped_x, eff_x0=scene.eff_x0, eff_z0=scene.eff_z0)
        self.teacher = self.goal = None
        self.unbindable = 0

    def set_pair(self, pair: tuple) -> None:
        from toy_wm.data import collect
        oc, dw = pair
        cid = OBJ_COLOR_NAMES.index(oc)
        slot = next((i for i, o in enumerate(self.base.objects)
                     if o.color_idx == cid), None)
        if dw == PEDESTAL:
            goal = "ped"
        elif is_stack_dest(dw):
            bid = OBJ_COLOR_NAMES.index(dw)
            goal = "obj" if slot is not None and \
                self.base.objects[1 - slot].color_idx == bid and \
                stack_legal(self.base, slot) else None
        else:
            tid = TILE_COLOR_NAMES.index(dw)
            goal = next((GOAL_SLOT_OF_CODE[k] for k in (0, 1)
                         if self.base.tile_colors[k] == tid), None)
        if slot is None or goal is None:
            self.teacher = self.goal = None
            self.unbindable += 1
            return
        bound = bind_instruction(self.base, slot, goal)
        collect._POLICY_SCENE["scene"] = bound
        self.teacher = collect.make_policy(self.name, bound.seed_path, "")
        o = bound.objects[slot]
        self.goal = ObsGoal(goal_x=bound.goal_x, target_color_idx=o.color_idx,
                            marker_shape=o.shape)

    def act(self, obs) -> tuple:
        if self.teacher is None:
            return np.array([0.0, 0.0, obs.grip_cmd_prev],
                            dtype=np.float32), PHASE_NONE
        prev = obs.prev
        if prev is not None:
            prev = dataclasses.replace(prev, goals=(self.goal,))
        return self.teacher.act(dataclasses.replace(obs, goals=(self.goal,),
                                                    prev=prev))


# ---- the loop -------------------------------------------------------------------

def _max_run(flags: list) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def run_episode(c, scene, low, s2, clauses: list, cadence: int,
                record_obs: bool) -> tuple:
    """One system episode on a bound suite scene. clauses: the row's
    instruction clauses (instruction_clauses); System 2 is given only
    their words. -> (record dict, arrays dict for schema.write_episode)."""
    if cadence < 1:
        raise ValueError(f"cadence must be >= 1: {cadence}")
    words = tasks.clauses_prompt(clauses)
    tps = true_pairs(scene)
    two = len(tps) > 1
    t_max = c.t_max_two_stage if two else c.t_max
    world = World(scene, c)
    info = scene_info(scene4_to_dict(scene))
    s2.begin(world, info)
    low.begin(scene)
    ep_tracker = make_tracker(c, scene)     # bookkeeping: when TOK would end
    obs, props, privs, acts, phases, stages = [], [], [], [], [], []
    rule, calls, issues = [], [], []
    st = {"pair": None, "consec": 0, "term": None, "reason": None,
          "tracker_t": -1, "grounded": None, "canonical": None}

    def observe():
        # rendered whenever anything reads it: the recording, a pixel low
        # level, or a System 2 that reads frames (`pixel` on both)
        frame = world.render_obs() if (record_obs or low.pixel
                                       or s2.pixel) else None
        if record_obs:
            obs.append(frame)
        props.append(world.proprio())
        privs.append(world.priv_state())
        f = world_facts(c, world, info)
        rule.append(all(finished(c, f, next(o for o in f.objects
                                            if o.colour == oc), dw)
                        for oc, dw in tps))
        return frame, f

    def ask_grounding(t, frame, f):
        trace, ans = s2.ask("grounding", words, frame)
        true = tasks.grounding_from_clauses(f, clauses).answer
        calls.append({"t": t, "kind": "grounding", "prompt": " ".join(words),
                      "trace": " ".join(trace), "answer": " ".join(ans),
                      "true_answer": " ".join(true),
                      "correct": tuple(ans) == tuple(true)})
        kind, pairs = classify_grounding(ans)
        if kind != "pairs":
            st["term"], st["reason"] = TERM_REFUSED, f"grounding_{kind}"
            return
        st["grounded"] = [tuple(p) for p in pairs]
        st["canonical"] = tasks.canonical_prompt(st["grounded"])

    def ask_whatnow(t, frame, f):
        prompt = st["canonical"]
        trace, ans = s2.ask("whatnow", prompt, frame)
        true = tasks.whatnow_from_pairs(c, f, st["grounded"]).answer
        kind, pair = classify_whatnow(ans)
        calls.append({"t": t, "kind": "whatnow", "prompt": " ".join(prompt),
                      "trace": " ".join(trace), "answer": " ".join(ans),
                      "true_answer": " ".join(true),
                      "correct": tuple(ans) == tuple(true),
                      "off_grounded": kind == "pair"
                      and pair not in st["grounded"]})
        if kind == "done":
            st["term"] = TERM_DONE
        elif kind in ("none", "cannot", "malformed"):
            st["term"], st["reason"] = TERM_REFUSED, f"whatnow_{kind}"
        else:
            switch = pair != st["pair"]
            issues.append({"t": t, "pair": list(pair), "fresh_plan": switch})
            if switch:
                low.set_pair(pair)
                st["pair"] = pair
        st["consec"] = 0

    frame, f = observe()
    t = 0
    ask_grounding(t, frame, f)
    if st["term"] is None:
        ask_whatnow(t, frame, f)
    while st["term"] is None:
        if t >= t_max:
            st["term"] = TERM_TIMEOUT
            break
        if low.pixel:
            out = low.act(frame, props[-1])
        else:
            out = low.act(world.observable_state())
        action = np.asarray(out[0], dtype=np.float32).copy()
        action[0] = np.clip(action[0], -1.0, 1.0)
        action[1] = np.clip(action[1], -1.0, 1.0)
        acts.append(action)
        phases.append(out[1])
        stages.append(tps.index(st["pair"]) if st["pair"] in tps
                      else STAGE_NONE)
        world.step(action)
        if ep_tracker.update(world.priv_state()) and st["tracker_t"] < 0:
            st["tracker_t"] = t
        t += 1
        frame, f = observe()
        if t % cadence:
            continue
        oc, dw = st["pair"]
        prompt = ("is", oc, "on", dw)
        _tr, ans = s2.ask("done", prompt, frame)
        yes = tuple(ans) == ("yes",)
        st["consec"] = st["consec"] + 1 if yes else 0
        obj = next((o for o in f.objects if o.colour == oc), None)
        dest_ok = dw == PEDESTAL or any(u.colour == dw for u in f.tiles) \
            or any(o.colour == dw for o in f.objects)
        present = obj is not None and dest_ok
        truth = bool(present and finished(c, f, obj, dw))
        counted = st["consec"] >= K_DONE
        calls.append({"t": t, "kind": "done", "prompt": " ".join(prompt),
                      "answer": " ".join(ans), "finished": truth,
                      "delivered": bool(present
                                        and delivered(c, f, obj, dw)),
                      "consecutive_yes": st["consec"], "counted": counted})
        if counted:
            ask_whatnow(t, frame, f)
    steps = t
    rule_run = _max_run(rule)
    success = False
    still = 0
    if st["term"] == TERM_DONE:
        grip = float(acts[-1][2]) if acts else float(world.grip_cmd_prev)
        hold = make_tracker(c, scene)
        while still < STILL_CAP_FACTOR * c.hold_steps:
            a = np.array([0.0, 0.0, grip], dtype=np.float32)
            acts.append(a)
            phases.append(PHASE_NONE)
            stages.append(STAGE_NONE)
            world.step(a)
            fired = hold.update(world.priv_state())
            if ep_tracker.update(world.priv_state()) and st["tracker_t"] < 0:
                st["tracker_t"] = t
            t += 1
            still += 1
            observe()
            if fired:
                success = True
                break
    done_calls = [x for x in calls if x["kind"] == "done"]
    wn_calls = [x for x in calls if x["kind"] == "whatnow"]
    gr_calls = [x for x in calls if x["kind"] == "grounding"]
    grounded = st["grounded"]
    rec = {
        "scene_id": scene.scene_id, "band": scene.band,
        "heldout": bool(scene.heldout), "n_clauses": len(tps),
        "words": " ".join(words),
        "canonical": " ".join(st["canonical"]) if st["canonical"] else None,
        "combos": [f"{cl[1]}+{cl[4]}" for cl in clauses],
        "true_pairs": [list(p) for p in tps],
        "grounded_pairs": [list(p) for p in grounded] if grounded else None,
        "calls": calls, "issues": issues,
        "wrong_pair": grounded is not None and tuple(grounded) != tps,
        "whatnow_off_grounded": sum(x["off_grounded"] for x in wn_calls),
        "termination": st["term"], "refusal_reason": st["reason"],
        "success": bool(success),
        "false_done": st["term"] == TERM_DONE and not success,
        "missed_done": st["term"] == TERM_TIMEOUT
        and rule_run >= MISSED_DONE_RUN,
        "max_rule_run": rule_run, "steps": steps, "still_steps": still,
        "T": t, "t_max": t_max, "n_calls": len(calls),
        "n_done_calls": len(done_calls), "n_whatnow_calls": len(wn_calls),
        "grounding_correct": bool(gr_calls and gr_calls[0]["correct"]),
        "done_false_yes": sum(x["answer"] == "yes" and not x["finished"]
                              for x in done_calls),
        "done_false_no": sum(x["answer"] != "yes" and x["finished"]
                             for x in done_calls),
        "whatnow_wrong": sum(not x["correct"] for x in wn_calls),
        "tracker_fired_t": st["tracker_t"],
    }
    arrays = {
        "obs": np.stack(obs) if record_obs else np.empty((0,), np.uint8),
        "proprio": np.stack(props).astype(np.float32),
        "actions": (np.stack(acts).astype(np.float32) if acts
                    else np.zeros((0, 3), np.float32)),
        "phase": np.array(phases, dtype=np.uint8),
        "stage": np.array(stages, dtype=np.uint8),
        "priv_state": np.stack(privs).astype(np.float32),
    }
    return rec, arrays
