import dataclasses

from toy_wm.teachers.push2 import (REOPEN_FRAC_V1, REOPEN_FRAC_V2,
                                   Push2Teacher)
from toy_wm.world.scenes2 import generate_scene2
from toy_wm.data.rollout import max_idle_run, rollout
from toy_wm.teachers.push import STOP_FRAC_V1, STOP_FRAC_V2, PushTeacher
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import generate_scene
from toy_wm.world.world import (OBS_OBJECT_FIELDS, OBSERVABLE_STATE_FIELDS,
                                ObservableState, ObsObject)


def _episodes(stop_frac=STOP_FRAC_V1):
    out = []
    for band in ("A", "B", "C"):
        for i in range(4):
            scene = generate_scene(f"test/teacher/{band}/{i}", band, CONSTANTS)
            res = rollout(scene, PushTeacher(CONSTANTS, stop_frac), CONSTANTS, 0.0,
                          scene.seed_path, False, None, None)
            out.append(res)
    return out


def test_teacher_success_and_no_idle():
    eps = _episodes()
    successes = sum(1 for r in eps if r.success)
    assert successes >= 11, [(r.termination, r.final_dist) for r in eps]
    worst = max(max_idle_run(r.actions) for r in eps)
    assert worst < 5, f"idle run of {worst} steps in teacher demos"


def test_push_v2_parks_near_goal_centre():
    import numpy as np
    v1 = [r for r in _episodes(STOP_FRAC_V1) if r.success]
    eps = _episodes(STOP_FRAC_V2)
    assert sum(1 for r in eps if r.success) >= 11, \
        [(r.termination, r.final_dist) for r in eps]
    assert max(max_idle_run(r.actions) for r in eps) < 5
    med2 = float(np.median([r.final_dist for r in eps if r.success]))
    med1 = float(np.median([r.final_dist for r in v1]))
    assert med2 < 1.5 and med2 < med1, (med2, med1)


def test_push2_v2_succeeds_on_f2_scenes():
    for band in ("A", "B", "C"):
        for i in range(2):
            sc = generate_scene2(f"test/teacher2/{band}/{i}", band, CONSTANTS)
            pol = Push2Teacher(CONSTANTS, "color", sc.seed_path,
                               STOP_FRAC_V2, REOPEN_FRAC_V2)
            res = rollout(sc, pol, CONSTANTS, 0.0, sc.seed_path, False, None, None)
            assert res.success, (band, i, res.termination, res.final_dist)


def test_teacher_versions():
    assert PushTeacher(CONSTANTS, STOP_FRAC_V1).version == "push_v1"
    assert PushTeacher(CONSTANTS, STOP_FRAC_V2).version == "push_v2"
    p1 = Push2Teacher(CONSTANTS, "color", "x", STOP_FRAC_V1, REOPEN_FRAC_V1)
    p2 = Push2Teacher(CONSTANTS, "color", "x", STOP_FRAC_V2, REOPEN_FRAC_V2)
    assert (p1.version, p2.version) == ("push2_v1", "push2_v2")


def test_observable_state_allowlist():
    """Design §4: field additions require an amendment. This test is the pin."""
    fields = tuple(f.name for f in dataclasses.fields(ObservableState))
    assert fields == OBSERVABLE_STATE_FIELDS
    ofields = tuple(f.name for f in dataclasses.fields(ObsObject))
    assert ofields == OBS_OBJECT_FIELDS
    banned = {"vx", "vz", "velocity", "force", "contact", "priv"}
    assert not (set(fields) | set(ofields)) & banned
