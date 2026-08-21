"""The one rollout engine (design §8): used by collector, evaluator, gate,
and video replay. Rendering is read-only and skippable for truth-only runs."""

import math
from dataclasses import dataclass

import numpy as np

from toy_wm.eval.truth import SuccessTracker
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import SceneRandom, rng_for
from toy_wm.world.scenes import SceneSpec
from toy_wm.world.world import World

TERM_SUCCESS = "success_hold"
TERM_TIMEOUT = "timeout"


def _gauss(rng: SceneRandom) -> float:
    """Box-Muller over PCG32 uniforms. Python-side determinism only (libm
    sqrt/log/cos): action noise is a training-data knob, not part of the
    cross-language scene contract."""
    u1 = rng.uniform01()
    u2 = rng.uniform01()
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


@dataclass
class RolloutResult:
    obs: np.ndarray        # uint8 [T+1,64,64,3] (empty if record_obs=False)
    proprio: np.ndarray    # float32 [T+1,4]
    actions: np.ndarray    # float32 [T,3]
    phase: np.ndarray      # uint8 [T]
    stage: np.ndarray      # uint8 [T] (pursued-target label; 255 = none)
    priv_state: np.ndarray # float32 [T+1, 2+5*n_obj]
    T: int
    termination: str
    success: bool
    t_success: int         # -1 if never
    initial_dist: float
    final_dist: float
    progress: float
    margin: float
    t_stage1: int          # first per-goal completion (conjunctive); -1


def oracle_stage(priv: np.ndarray, goals: tuple, c: PhysicsConstants) -> int:
    """Truth-derived stage for oracle-token eval rows (scripted eval logic,
    sanctioned): first target in color order not yet within 0.8*tol."""
    from toy_wm.eval.truth import target_slice
    for tidx, gx in goals:
        ix = target_slice(tidx)[0]
        if abs(float(priv[ix]) - gx) > 0.8 * c.tol_success:
            return tidx
    return goals[-1][0]


def rollout(scene, policy, c: PhysicsConstants, action_noise: float,
            noise_seed_path: str, record_obs: bool) -> RolloutResult:
    from toy_wm.eval.truth import make_tracker
    from toy_wm.world.scenes2 import goals_of
    world = World(scene, c)
    goals = goals_of(scene)
    tracker = make_tracker(c, scene)
    t_max = c.t_max_two_stage if len(goals) > 1 else c.t_max
    noise_rng = rng_for("noise/" + noise_seed_path) if action_noise > 0.0 else None

    obs_l, prop_l, priv_l, act_l, phase_l, stage_l = [], [], [], [], [], []
    initial_dists = [abs(scene.objects[t_].x0 - gx) for t_, gx in goals]
    termination = TERM_TIMEOUT
    t_success = -1

    from toy_wm.teachers.base import PixelPolicy
    is_pixel = isinstance(policy, PixelPolicy)

    for t in range(t_max):
        frame = world.render_obs() if (record_obs or is_pixel) else None
        if record_obs:
            obs_l.append(frame)
        prop_l.append(world.proprio())
        priv_l.append(world.priv_state())

        if is_pixel:
            osg = oracle_stage(priv_l[-1], goals, c)
            out = policy.act_pixels(frame, prop_l[-1], osg)
        else:
            out = policy.act(world.observable_state())
        if len(out) == 3:
            action, phase, stage = out
        else:
            action, phase = out
            stage = 255
        action = np.asarray(action, dtype=np.float32).copy()
        if noise_rng is not None:
            action[0] += action_noise * _gauss(noise_rng)
            action[1] += action_noise * _gauss(noise_rng)
        action[0] = np.clip(action[0], -1.0, 1.0)
        action[1] = np.clip(action[1], -1.0, 1.0)
        act_l.append(action)
        phase_l.append(phase)
        stage_l.append(stage)
        world.step(action)

        if tracker.update(world.priv_state()):
            termination = TERM_SUCCESS
            t_success = t
            break

    if record_obs:
        obs_l.append(world.render_obs())
    prop_l.append(world.proprio())
    priv_l.append(world.priv_state())

    priv = np.stack(priv_l).astype(np.float32)
    final_dists = tracker.dists(priv[-1])
    final_dist = max(final_dists)
    per_goal_prog = [float(np.clip(1.0 - f / i, 0.0, 1.0)) if i > 0 else 1.0
                     for f, i in zip(final_dists, initial_dists)]
    stage_done = getattr(tracker, "stage_done_t", [])
    done_ts = [x for x in stage_done if x >= 0]
    return RolloutResult(
        obs=np.stack(obs_l) if record_obs else np.empty((0,), dtype=np.uint8),
        proprio=np.stack(prop_l).astype(np.float32),
        actions=np.stack(act_l).astype(np.float32),
        phase=np.array(phase_l, dtype=np.uint8),
        stage=np.array(stage_l, dtype=np.uint8),
        priv_state=priv,
        T=len(act_l),
        termination=termination,
        success=termination == TERM_SUCCESS,
        t_success=t_success,
        initial_dist=float(max(initial_dists)),
        final_dist=float(final_dist),
        progress=float(np.mean(per_goal_prog)),
        margin=float(c.tol_success - final_dist),
        t_stage1=min(done_ts) if done_ts else -1,
    )


def replay_obs(scene: SceneSpec, actions: np.ndarray, c: PhysicsConstants) -> np.ndarray:
    """Re-simulate recorded actions; returns obs [T+1,64,64,3] (gate G2)."""
    world = World(scene, c)
    frames = [world.render_obs()]
    for a in actions:
        world.step(a)
        frames.append(world.render_obs())
    return np.stack(frames)


def max_idle_run(actions: np.ndarray) -> int:
    """Longest run of steps with ||(dx,dz)|| < 0.05 (anti-idle lint, §4)."""
    run = best = 0
    for a in actions:
        if float(np.hypot(a[0], a[1])) < 0.05:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best
