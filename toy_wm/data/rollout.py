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
    priv_state: np.ndarray # float32 [T+1, 2+5*n_obj]
    T: int
    termination: str
    success: bool
    t_success: int         # -1 if never
    initial_dist: float
    final_dist: float
    progress: float
    margin: float


def rollout(scene: SceneSpec, policy, c: PhysicsConstants, action_noise: float,
            noise_seed_path: str, record_obs: bool) -> RolloutResult:
    world = World(scene, c)
    tracker = SuccessTracker(c, scene.target_idx, scene.goal_x)
    noise_rng = rng_for("noise/" + noise_seed_path) if action_noise > 0.0 else None

    obs_l, prop_l, priv_l, act_l, phase_l = [], [], [], [], []
    initial_dist = abs(scene.objects[scene.target_idx].x0 - scene.goal_x)
    termination = TERM_TIMEOUT
    t_success = -1

    from toy_wm.teachers.base import PixelPolicy
    is_pixel = isinstance(policy, PixelPolicy)

    for t in range(c.t_max):
        frame = world.render_obs() if (record_obs or is_pixel) else None
        if record_obs:
            obs_l.append(frame)
        prop_l.append(world.proprio())
        priv_l.append(world.priv_state())

        if is_pixel:
            action, phase = policy.act_pixels(frame, prop_l[-1])
        else:
            action, phase = policy.act(world.observable_state())
        action = np.asarray(action, dtype=np.float32).copy()
        if noise_rng is not None:
            action[0] += action_noise * _gauss(noise_rng)
            action[1] += action_noise * _gauss(noise_rng)
        action[0] = np.clip(action[0], -1.0, 1.0)
        action[1] = np.clip(action[1], -1.0, 1.0)
        act_l.append(action)
        phase_l.append(phase)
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
    final_dist = tracker.dist(priv[-1])
    progress = float(np.clip(1.0 - final_dist / initial_dist, 0.0, 1.0)) \
        if initial_dist > 0 else 1.0
    return RolloutResult(
        obs=np.stack(obs_l) if record_obs else np.empty((0,), dtype=np.uint8),
        proprio=np.stack(prop_l).astype(np.float32),
        actions=np.stack(act_l).astype(np.float32),
        phase=np.array(phase_l, dtype=np.uint8),
        priv_state=priv,
        T=len(act_l),
        termination=termination,
        success=termination == TERM_SUCCESS,
        t_success=t_success,
        initial_dist=float(initial_dist),
        final_dist=float(final_dist),
        progress=progress,
        margin=float(c.tol_success - final_dist),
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
