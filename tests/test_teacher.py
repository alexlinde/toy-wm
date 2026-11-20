import dataclasses

import numpy as np

from toy_wm.data.collect import _POLICY_SCENE, make_policy
from toy_wm.data.rollout import max_idle_run, rollout
from toy_wm.teachers.push import STOP_FRAC_V1, STOP_FRAC_V2, PushTeacher
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes4 import (INSTRUCTIONS4, bind_instruction,
                                  generate_scene4)
from toy_wm.world.world import (OBS_OBJECT_FIELDS, OBSERVABLE_STATE_FIELDS,
                                ObservableState, ObsObject)

# Measured on these scenes: the F4 teachers wait while gripping and
# settling, so their longest zero-motion run is 7-11 steps (push-only 8-11,
# auto4 7-8); an idle run beyond that means a stalled teacher.
MAX_IDLE = 12


def _idle_before_finish(r) -> int:
    """max_idle_run, excluding a successful episode's terminal idle run:
    there the teacher has retreated and waits while the object settles
    and the truth hold runs (by design; world v5's wider tolerance puts
    push_v1 into RETREAT earlier, so that wait reached 16 steps)."""
    a = r.actions
    if r.success:
        moving = np.flatnonzero(np.hypot(a[:, 0], a[:, 1]) >= 0.05)
        a = a[:moving[-1] + 1] if moving.size else a[:0]
    return max_idle_run(a)


def _auto4_episodes(name):
    out = []
    for i in range(4):
        base = generate_scene4(f"test/teacher/{i}", CONSTANTS)
        for o, g in INSTRUCTIONS4:
            sc = bind_instruction(base, o, g)
            _POLICY_SCENE["scene"] = sc
            out.append(rollout(sc, make_policy(name, sc.seed_path, ""),
                               CONSTANTS, 0.0, sc.seed_path, False, None,
                               None, None))
    return out


def _push_episodes(stop_frac):
    """PushTeacher on the tile-goal instructions whose push corridor is
    clear (the cells auto4 pushes rather than carries)."""
    out = []
    for i in range(12):
        base = generate_scene4(f"test/teacher/{i}", CONSTANTS)
        for o, g in ((0, "tile_a"), (0, "tile_b"), (1, "tile_a"),
                     (1, "tile_b")):
            sc = bind_instruction(base, o, g)
            others = [x.x0 for k, x in enumerate(sc.objects) if k != o]
            if auto4_corridor_blocked(sc.objects[o].x0, sc.goal_x, others):
                continue
            out.append(rollout(sc, PushTeacher(CONSTANTS, stop_frac),
                               CONSTANTS, 0.0, sc.seed_path, False, None,
                               None, None))
    return out


def test_teacher_success_and_no_idle():
    for name in ("teacher:auto4", "teacher:auto4_v2"):
        eps = _auto4_episodes(name)
        assert len(eps) == 24
        successes = sum(1 for r in eps if r.success)
        assert successes == 24, (name, [(r.termination, r.final_dist)
                                        for r in eps if not r.success])
        worst = max(_idle_before_finish(r) for r in eps)
        assert worst < MAX_IDLE, f"idle run of {worst} steps in {name} demos"


def test_push_v2_parks_near_goal_centre():
    v1 = _push_episodes(STOP_FRAC_V1)
    v2 = _push_episodes(STOP_FRAC_V2)
    assert len(v1) == len(v2) == 36          # v5 scenes (was 37 at v4)
    for eps in (v1, v2):
        assert all(r.success for r in eps), \
            [(r.termination, r.final_dist) for r in eps if not r.success]
        assert max(_idle_before_finish(r) for r in eps) < MAX_IDLE
    med2 = float(np.median([r.final_dist for r in v2]))
    med1 = float(np.median([r.final_dist for r in v1]))
    assert med2 < 1.5 and med2 < med1, (med2, med1)


def test_teacher_versions():
    assert PushTeacher(CONSTANTS, STOP_FRAC_V1).version == "push_v1"
    assert PushTeacher(CONSTANTS, STOP_FRAC_V2).version == "push_v2"


def test_observable_state_allowlist():
    """Design §4: field additions require an amendment. This test is the pin."""
    fields = tuple(f.name for f in dataclasses.fields(ObservableState))
    assert fields == OBSERVABLE_STATE_FIELDS
    ofields = tuple(f.name for f in dataclasses.fields(ObsObject))
    assert ofields == OBS_OBJECT_FIELDS
    banned = {"vx", "vz", "velocity", "force", "contact", "priv"}
    assert not (set(fields) | set(ofields)) & banned


# auto4_v2 action/phase/stage digest over the 24 _auto4_episodes, pinned
# when auto4_v3 was added (R9 amendment #34): v2 and the data made with it
# must not change.
AUTO4_V2_DIGEST = \
    "57250641823b59ff3b6b3a0953a72da1d4c3faa600e13a362a9afd41058f9d9a"


def test_auto4_v2_outputs_unchanged():
    import hashlib
    h = hashlib.sha256()
    for r in _auto4_episodes("teacher:auto4_v2"):
        h.update(np.ascontiguousarray(r.actions).tobytes())
        h.update(r.phase.tobytes())
        h.update(r.stage.tobytes())
    assert h.hexdigest() == AUTO4_V2_DIGEST
