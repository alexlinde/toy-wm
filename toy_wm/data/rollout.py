"""The one rollout engine (design §8): used by collector, evaluator, gate,
and video replay. Rendering is read-only and skippable for truth-only runs."""

import math
from dataclasses import dataclass

import numpy as np

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import SceneRandom, rng_for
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
    actions: np.ndarray    # float32 [T,3]  (the policy's CLEAN output)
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
    exec_actions: object   # float32 [T,3] executed actions under a
                           # perturbation, else None
    perturb_schedule: object  # drawn burst schedule (list of dicts) or None
    shake_schedule: object    # drawn shake events (list of dicts) or None


@dataclass
class PerturbSpec:
    """Burst perturbation of the EXECUTED action (DART-style): `bursts`
    bursts of `length` consecutive steps, starts uniform in [0, window)."""
    bursts: int
    length: int
    motion: float
    grip_prob: float
    window: int

    def validate(self) -> None:
        if self.bursts < 1 or self.length < 1 or self.window < 1:
            raise ValueError(f"perturb: bursts/length/window must be >= 1: {self}")
        if self.motion < 0.0 or not 0.0 <= self.grip_prob <= 1.0:
            raise ValueError(f"perturb: bad motion/grip_prob: {self}")

    def to_dict(self) -> dict:
        return {"bursts": self.bursts, "length": self.length,
                "motion": self.motion, "grip_prob": self.grip_prob,
                "window": self.window}


@dataclass
class ShakeSpec:
    """Scene shake: at `count` steps (uniform integers in [0, window)) every
    free body gets a velocity impulse (units of Body.vx, u/s; one control
    step is substeps*dt = 1/15 s) before world.step."""
    count: int
    speed: float
    window: int

    def validate(self) -> None:
        if self.count < 1 or self.window < 1 or self.speed <= 0.0:
            raise ValueError(f"shake: count/window >= 1, speed > 0: {self}")

    def to_dict(self) -> dict:
        return {"count": self.count, "speed": self.speed,
                "window": self.window}


def draw_shake_schedule(spec: ShakeSpec, noise_seed_path: str,
                        n_bodies: int) -> list:
    """rng_for('shake/'+path): all `count` times first (randbelow(window)),
    then per event, per body in index order: kx = speed*randint(-4,4)/4,
    kz = speed*randint(0,4)/4 (upward only)."""
    spec.validate()
    rng = rng_for("shake/" + noise_seed_path)
    times = [int(rng.randbelow(spec.window)) for _ in range(spec.count)]
    out = []
    for t in times:
        imp = []
        for _ in range(n_bodies):
            kx = spec.speed * rng.randint(-4, 4) / 4.0
            kz = spec.speed * rng.randint(0, 4) / 4.0
            imp.append([float(kx), float(kz)])
        out.append({"t": t, "impulses": imp})
    return out


def _apply_shake(world: World, shake: list, t: int) -> None:
    eng = world.engine
    for ev in shake:
        if ev["t"] != t:
            continue
        for i, (kx, kz) in enumerate(ev["impulses"]):
            if i == eng.latched_idx:
                continue
            eng.bodies[i].vx += kx
            eng.bodies[i].vz += kz


_S2 = math.sqrt(0.5)
# 8 compass directions as unit vectors (draw 0..7); |offset| == motion
COMPASS8 = ((1.0, 0.0), (_S2, _S2), (0.0, 1.0), (-_S2, _S2),
            (-1.0, 0.0), (-_S2, -_S2), (0.0, -1.0), (_S2, -_S2))


def draw_perturb_schedule(spec: PerturbSpec, noise_seed_path: str) -> list:
    """Per-episode burst schedule from rng_for('perturb/'+path). Draw order
    per burst: start (randbelow(window)), compass direction (randbelow(8)),
    grip draw (randbelow(1000) < round(grip_prob*1000))."""
    spec.validate()
    rng = rng_for("perturb/" + noise_seed_path)
    thresh = int(round(spec.grip_prob * 1000))
    out = []
    for _ in range(spec.bursts):
        start = rng.randbelow(spec.window)
        d = rng.randbelow(8)
        grip = rng.randbelow(1000) < thresh
        out.append({"start": int(start), "length": spec.length,
                    "dir": int(d),
                    "dx": float(spec.motion * COMPASS8[d][0]),
                    "dz": float(spec.motion * COMPASS8[d][1]),
                    "grip": bool(grip)})
    return out


def _burst_at(schedule: list, t: int):
    """The active burst at step t (the one with the latest start wins;
    ties go to the later-drawn burst), or None."""
    best = None
    for b in schedule:
        if b["start"] <= t < b["start"] + b["length"]:
            if best is None or b["start"] >= best["start"]:
                best = b
    return best


@dataclass
class _Steps:
    obs: list
    prop: list
    priv: list
    act: list
    exec_act: list
    phase: list
    stage: list
    termination: str
    t_success: int


def _run_steps(world: World, policy, tracker, n_steps: int,
               record_obs: bool, noise_rng, action_noise: float,
               schedule, shake) -> _Steps:
    """The shared step loop. Runs at most n_steps; stops early when the
    tracker fires, except under the play policy (R9 amendment #5: it has
    no task, so a finish is an accident; it always runs n_steps and is
    never recorded as a success). Does NOT append the final (post-loop)
    frame/state."""
    from toy_wm.data.play import PlayPolicy
    from toy_wm.teachers.base import PixelPolicy
    is_pixel = isinstance(policy, PixelPolicy)
    task_free = isinstance(policy, PlayPolicy)
    st = _Steps([], [], [], [], [], [], [], TERM_TIMEOUT, -1)
    for t in range(n_steps):
        frame = world.render_obs() if (record_obs or is_pixel) else None
        if record_obs:
            st.obs.append(frame)
        st.prop.append(world.proprio())
        st.priv.append(world.priv_state())

        if is_pixel:
            out = policy.act_pixels(frame, st.prop[-1])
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
        executed = action
        if schedule is not None:
            executed = action.copy()
            b = _burst_at(schedule, t)
            if b is not None:
                executed[0] = np.clip(action[0] + b["dx"], -1.0, 1.0)
                executed[1] = np.clip(action[1] + b["dz"], -1.0, 1.0)
                if b["grip"]:
                    executed[2] = 0.0 if action[2] > 0.5 else 1.0
            st.exec_act.append(executed)
        st.act.append(action)
        st.phase.append(phase)
        st.stage.append(stage)
        if shake is not None:
            _apply_shake(world, shake, t)
        world.step(executed)

        if tracker.update(world.priv_state()) and not task_free:
            st.termination = TERM_SUCCESS
            st.t_success = t
            break
    return st


def _finish(world, tracker, c, st: _Steps, record_obs: bool, initial_dists,
            perturbed: bool, schedule, shake) -> RolloutResult:
    if record_obs:
        st.obs.append(world.render_obs())
    st.prop.append(world.proprio())
    st.priv.append(world.priv_state())

    priv = np.stack(st.priv).astype(np.float32)
    final_dists = tracker.dists(priv[-1])
    final_dist = max(final_dists)
    per_goal_prog = [float(np.clip(1.0 - f / i, 0.0, 1.0)) if i > 0 else 1.0
                     for f, i in zip(final_dists, initial_dists)]
    stage_done = getattr(tracker, "stage_done_t", [])
    done_ts = [x for x in stage_done if x >= 0]
    return RolloutResult(
        obs=np.stack(st.obs) if record_obs else np.empty((0,), dtype=np.uint8),
        proprio=np.stack(st.prop).astype(np.float32),
        actions=np.stack(st.act).astype(np.float32),
        phase=np.array(st.phase, dtype=np.uint8),
        stage=np.array(st.stage, dtype=np.uint8),
        priv_state=priv,
        T=len(st.act),
        termination=st.termination,
        success=st.termination == TERM_SUCCESS,
        t_success=st.t_success,
        initial_dist=float(max(initial_dists)),
        final_dist=float(final_dist),
        progress=float(np.mean(per_goal_prog)),
        margin=float(c.tol_success - final_dist),
        t_stage1=min(done_ts) if done_ts else -1,
        exec_actions=(np.stack(st.exec_act).astype(np.float32)
                      if perturbed else None),
        perturb_schedule=schedule if perturbed else None,
        shake_schedule=shake,
    )


def _check_perturb(action_noise: float, perturb, shake):
    if (perturb is not None or shake is not None) and action_noise > 0.0:
        raise ValueError("perturbation/shake and action_noise are mutually "
                         "exclusive")


def rollout(scene, policy, c: PhysicsConstants, action_noise: float,
            noise_seed_path: str, record_obs: bool,
            perturb, shake) -> RolloutResult:
    """perturb: a PerturbSpec or None; shake: a ShakeSpec or None (both
    None = byte-identical to the unperturbed behaviour)."""
    from toy_wm.eval.truth import make_tracker
    _check_perturb(action_noise, perturb, shake)
    world = World(scene, c)
    goals = scene.goals
    tracker = make_tracker(c, scene)
    t_max = c.t_max_two_stage if len(goals) > 1 else c.t_max
    noise_rng = rng_for("noise/" + noise_seed_path) if action_noise > 0.0 else None
    schedule = (draw_perturb_schedule(perturb, noise_seed_path)
                if perturb is not None else None)
    shk = (draw_shake_schedule(shake, noise_seed_path,
                               len(world.engine.bodies))
           if shake is not None else None)
    initial_dists = [abs(scene.objects[t_].x0 - gx) for t_, gx in goals]
    st = _run_steps(world, policy, tracker, t_max, record_obs, noise_rng,
                    action_noise, schedule, shk)
    return _finish(world, tracker, c, st, record_obs, initial_dists,
                   perturb is not None, schedule, shk)


@dataclass
class TakeoverOutcome:
    res: object            # RolloutResult of the takeover segment, or None
    t_star: int            # driver steps requested
    driver_solved: bool    # the driver's tracker fired within t_star
    driver_steps: int      # driver steps actually run
    driver_perturb: object # drawn schedule applied to the driver, or None
    driver_shake: object   # drawn shake events applied to the driver, or None


def draw_takeover_t(lo: int, hi: int, seed_path: str) -> int:
    if lo < 0 or hi < lo:
        raise ValueError(f"takeover range invalid: [{lo}, {hi}]")
    return rng_for("takeover/" + seed_path).randint(lo, hi)


def rollout_takeover(scene, driver, policy, c: PhysicsConstants,
                     noise_seed_path: str, record_obs: bool, t_lo: int,
                     t_hi: int, perturb, shake) -> TakeoverOutcome:
    """DRIVER acts for t_star ~ U[t_lo, t_hi] steps (optionally perturbed);
    then `policy` takes over from the live world state with a fresh tracker
    and a full t_max budget. Only the takeover segment is returned (obs,
    proprio, priv_state, actions start at the takeover state); no
    exec_actions (the segment is unperturbed)."""
    from toy_wm.eval.truth import make_tracker
    world = World(scene, c)
    goals = scene.goals
    t_max = c.t_max_two_stage if len(goals) > 1 else c.t_max
    t_star = draw_takeover_t(t_lo, t_hi, noise_seed_path)
    if t_star > t_max:
        raise ValueError(f"t_star {t_star} exceeds t_max {t_max}")
    schedule = (draw_perturb_schedule(perturb, noise_seed_path)
                if perturb is not None else None)
    shk = (draw_shake_schedule(shake, noise_seed_path,
                               len(world.engine.bodies))
           if shake is not None else None)
    drv_tracker = make_tracker(c, scene)
    dst = _run_steps(world, driver, drv_tracker, t_star, False, None, 0.0,
                     schedule, shk)
    if dst.termination == TERM_SUCCESS:
        return TakeoverOutcome(None, t_star, True, len(dst.act), schedule,
                               shk)
    tracker = make_tracker(c, scene)
    initial_dists = tracker.dists(world.priv_state())
    st = _run_steps(world, policy, tracker, t_max, record_obs, None, 0.0,
                    None, None)
    res = _finish(world, tracker, c, st, record_obs, initial_dists, False,
                  None, None)
    return TakeoverOutcome(res, t_star, False, len(dst.act), schedule, shk)


def replay_obs(scene, actions: np.ndarray, c: PhysicsConstants) -> np.ndarray:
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
