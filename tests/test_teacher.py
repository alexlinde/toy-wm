import dataclasses

from toy_wm.data.rollout import max_idle_run, rollout
from toy_wm.teachers.push import PushTeacher
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import generate_scene
from toy_wm.world.world import (OBS_OBJECT_FIELDS, OBSERVABLE_STATE_FIELDS,
                                ObservableState, ObsObject)


def _episodes():
    out = []
    for band in ("A", "B", "C"):
        for i in range(4):
            scene = generate_scene(f"test/teacher/{band}/{i}", band, CONSTANTS)
            res = rollout(scene, PushTeacher(CONSTANTS), CONSTANTS, 0.0,
                          scene.seed_path, False)
            out.append(res)
    return out


def test_teacher_success_and_no_idle():
    eps = _episodes()
    successes = sum(1 for r in eps if r.success)
    assert successes >= 11, [(r.termination, r.final_dist) for r in eps]
    worst = max(max_idle_run(r.actions) for r in eps)
    assert worst < 5, f"idle run of {worst} steps in teacher demos"


def test_observable_state_allowlist():
    """Design §4: field additions require an amendment. This test is the pin."""
    fields = tuple(f.name for f in dataclasses.fields(ObservableState))
    assert fields == OBSERVABLE_STATE_FIELDS
    ofields = tuple(f.name for f in dataclasses.fields(ObsObject))
    assert ofields == OBS_OBJECT_FIELDS
    banned = {"vx", "vz", "velocity", "force", "contact", "priv"}
    assert not (set(fields) | set(ofields)) & banned
