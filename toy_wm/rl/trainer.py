"""R6 online RL run (design §3 shared machinery, §4 phases; schedule = RT
VII-E4). Driven by scripts/r6_rl.py; tests call `run` directly.

Loop (synchronous, lockstep over E envs; d = 0):
  act    : OTF argmax per env over cached base draws (+ sampled edits)
  step   : every env executes its window (<= 8 steps) in the workers
  draws  : ONE batched base call for (a) s' of every non-terminal
           transition (continuing AND truncated: the cache needs them) and
           (b) s0 of every newly started episode
  store  : transitions with the draws at s' (terminal -> zeros, unread)
  learn  : one update call per K online transitions, from the moment
           >= start_episodes episodes have completed (calls due before
           that are skipped, not banked)
Budget = ENV STEPS (sum of executed k); the last tick may overshoot by
< E*8. Episode family: per-episode seeded draw from the mixture
(u = top 32 bits of seed_from_path(f"rl6/mix/{tag}/{episode_no}") / 2^32
against the cumulative weights in sorted family order); scene index = a
per-run per-family counter; namespace rl6/<family>/<tag>.
"""

import collections
import datetime
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from toy_wm.rl.act import act_batch
from toy_wm.rl.base import BaseProposer, draw_prefix, load_base_model
from toy_wm.rl.env import VecEnv
from toy_wm.rl.learner import Learner, cache_anchor_targets
from toy_wm.rl.nets import MASK63, Agent, exec_window, gen_from_path
from toy_wm.rl.replay import (Replay, load_memory, load_prior, memory_arrays,
                              memory_composition, memory_last_n_per_family,
                              save_memory)
from toy_wm.util import git_sha
from toy_wm.world import families
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.rng import seed_from_path

CKPT_KIND = "r6_rl"
CKPT_FORMAT = 1
SENT_DONE = "R6_RL_DONE"
SENT_FAILED = "R6_RL_FAILED"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass(frozen=True)
class RunConfig:
    base: str
    out: str
    run_tag: str
    device: str
    env_steps: int
    n_envs: int
    workers: int
    n_draws: int
    beta: float
    mix: tuple            # ((family, weight), ...) sorted by family
    demos: tuple          # ((family, dir), ...) or ()
    demo_episodes: int    # per corpus; -1 = all
    gamma: float
    tau: float
    lr: float
    batch: int
    utd: int
    update_every: int
    start_episodes: int
    alpha0: float
    target_entropy: float
    n_heads: int
    hidden: int
    layers: int
    save_every: int
    memory_episodes: int
    carry_from: str       # "" = no carry
    anchor_lambda: float
    log_every: int
    fine_timers: bool     # per-critic-step timing (2 GPU syncs per step)
    deploy_edit_scale: float  # stored in agent_meta; deploy-time only
    timeout_terminal: bool    # t_max cutoff stored terminal r=0, not truncated
    recovery_frac: float      # share of f2/f4 episodes from near-miss starts


class RunLog:
    """Log-sentinel contract (LEARNINGS B3): truncated at start, dated
    stage markers, unique terminal sentinel line."""

    def __init__(self, path: str, echo: bool):
        self.f = open(path, "w")
        self.echo = echo

    def event(self, kind: str, payload: dict) -> None:
        row = {"t": datetime.datetime.now(datetime.UTC).isoformat(),
               "kind": kind}
        row.update(payload)
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()
        if self.echo:
            print(json.dumps(row), flush=True)

    def stage(self, name: str) -> None:
        self.event("stage", {"stage": name})

    def sentinel(self, line: str) -> None:
        self.f.write(line + "\n")
        self.f.flush()
        if self.echo:
            print(line, flush=True)

    def close(self) -> None:
        self.f.close()


def parse_pairs(s: str, what: str) -> tuple:
    out = []
    for part in s.split(","):
        k, v = part.split(":", 1)
        if k not in families.FAMILIES:
            raise ValueError(f"unknown family {k!r} in {what}")
        out.append((k, v))
    return tuple(out)


def parse_mix(s: str) -> tuple:
    mix = tuple(sorted((k, float(v)) for k, v in parse_pairs(s, "--mix")))
    if len({k for k, _ in mix}) != len(mix):
        raise ValueError("--mix repeats a family")
    if abs(sum(v for _, v in mix) - 1.0) > 1e-9 or min(v for _, v in mix) < 0:
        raise ValueError(f"--mix weights must be >= 0 and sum to 1: {mix}")
    return mix


def pick_family(mix: tuple, tag: str, episode_no: int) -> str:
    u = (seed_from_path(f"rl6/mix/{tag}/{episode_no}") >> 32) / 4294967296.0
    acc = 0.0
    for fam, w in mix:
        acc += w
        if u < acc:
            return fam
    return [f for f, w in mix if w > 0][-1]


class Timers:
    """add(): synced, always recorded (coarse phases). fine(): per-critic-
    step breakdown, recorded (and synced) only when fine=True — the syncs
    cost ~2 forced GPU waits per critic step, so they are opt-in."""

    def __init__(self, device: str, fine: bool):
        self.cuda = device.startswith("cuda")
        self.fine_on = fine
        self.acc = collections.defaultdict(float)
        self.cnt = collections.defaultdict(int)

    def sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    def add(self, name: str, t0: float) -> float:
        self.sync()
        t1 = time.perf_counter()
        self.acc[name] += t1 - t0
        self.cnt[name] += 1
        return t1

    def fine(self, name: str, t0: float) -> float:
        if not self.fine_on:
            return t0
        return self.add(name, t0)

    def report(self) -> dict:
        return {k: {"total_s": round(v, 3), "calls": self.cnt[k],
                    "mean_ms": round(1000 * v / max(self.cnt[k], 1), 3)}
                for k, v in sorted(self.acc.items())}


def _agent_meta(cfg: RunConfig, base_cfg: dict) -> dict:
    return {"num_kp": base_cfg["num_kp"], "cond_dim": base_cfg["cond_dim"],
            "n_heads": cfg.n_heads, "hidden": cfg.hidden,
            "layers": cfg.layers, "beta": cfg.beta, "alpha0": cfg.alpha0,
            "n_draws": cfg.n_draws, "gamma": cfg.gamma,
            "deploy_edit_scale": cfg.deploy_edit_scale}


def build_agent(meta: dict, device: str) -> Agent:
    return Agent(meta["num_kp"], meta["cond_dim"], meta["n_heads"],
                 meta["hidden"], meta["layers"], meta["beta"],
                 meta["alpha0"]).to(device)


def memory_path_of(ckpt_path: str) -> str:
    if not ckpt_path.endswith(".pt"):
        raise ValueError(f"checkpoint path must end in .pt: {ckpt_path}")
    return ckpt_path[:-3] + ".memory.npz"


def run(cfg: RunConfig, log: RunLog) -> tuple:
    """-> (summary dict, in-memory handles {online, demo, agent, learner,
    base} for tests/inspection)."""
    sha = git_sha(REPO)                       # fails loudly outside a repo
    if "suite" in cfg.run_tag or "/" in cfg.run_tag or not cfg.run_tag:
        raise ValueError(f"bad run tag {cfg.run_tag!r} (non-empty, no '/', "
                         "never 'suite')")
    if cfg.batch % 2:
        raise ValueError("--batch must be even (50/50 demo/online halves)")
    timers = Timers(cfg.device, cfg.fine_timers)
    wall0 = time.perf_counter()
    log.stage("setup")
    torch.manual_seed(seed_from_path(f"init/{cfg.run_tag}") & MASK63)
    model, base_cfg, base_state = load_base_model(cfg.base, cfg.device)
    base = BaseProposer(model, cfg.device, cfg.n_draws)
    meta = _agent_meta(cfg, base_cfg)
    agent = build_agent(meta, cfg.device)
    agent.init_encoder_from_base(model.trunk)

    memory = None
    anchor_targets = None
    carry_info = None
    if cfg.carry_from:
        if agent.actor is None:
            raise ValueError("carry mode needs beta > 0 (the anchor is on the "
                             "edit actor)")
        ck = torch.load(cfg.carry_from, map_location=cfg.device,
                        weights_only=False)
        if ck.get("kind") != CKPT_KIND:
            raise ValueError(f"{cfg.carry_from} is not an R6 RL checkpoint")
        pm = ck["agent_meta"]
        for key in ("num_kp", "cond_dim", "n_heads", "hidden", "layers"):
            if pm[key] != meta[key]:
                raise ValueError(f"carry mismatch on {key}: {pm[key]} vs "
                                 f"{meta[key]}")
        if ck["actor"] is None:
            raise ValueError("carry source has no actor (beta was 0)")
        if ck["base"]["sha256"] != _sha256(cfg.base):
            raise ValueError("carry source was trained on a different base")
        agent.critic.load_state_dict(ck["critic"])
        agent.critic_target.load_state_dict(ck["critic_target"])
        agent.actor.load_state_dict(ck["actor"])
        with torch.no_grad():
            agent.log_alpha.copy_(ck["log_alpha"].to(cfg.device))
        mem_arrays = memory_last_n_per_family(
            load_memory(memory_path_of(cfg.carry_from)), cfg.memory_episodes)
        if mem_arrays["r"].shape[0] == 0:
            raise ValueError("carry source memory is empty")
        if mem_arrays["draws_n"].shape[1] != cfg.n_draws:
            raise ValueError(f"carry memory has {mem_arrays['draws_n'].shape[1]}"
                             f" draws per state, --n-draws is {cfg.n_draws}")
        memory = Replay.from_arrays(mem_arrays, "prior_memory")
        anchor_targets = cache_anchor_targets(agent, memory, cfg.device, 64,
                                              pm["beta"])
        carry_info = {"from": cfg.carry_from, "prev_beta": pm["beta"],
                      "prev_env_steps": ck["env_steps"],
                      "memory": memory_composition(mem_arrays),
                      "memory_transitions": len(memory),
                      "anchor_lambda": cfg.anchor_lambda,
                      "critic_memory_replay": "1:1 current-stage : memory"}

    gen = gen_from_path(f"train/{cfg.run_tag}")
    learner = Learner(agent, cfg.device, cfg.lr, cfg.batch, cfg.utd,
                      cfg.gamma, cfg.tau, cfg.target_entropy, gen,
                      cfg.anchor_lambda, memory, anchor_targets,
                      timers)

    log.stage("prior_data")
    t0 = time.perf_counter()
    demo = None
    prior_report = {}
    if cfg.demos:
        demo = Replay(cfg.n_draws, "demo")
        prior_report = load_prior(demo, list(cfg.demos), cfg.demo_episodes,
                                  base, cfg.run_tag, cfg.timeout_terminal)
    timers.add("prior_seed", t0)
    online = Replay(cfg.n_draws, "online")
    composition = {
        "prior_data": prior_report,
        "prior_transitions": len(demo) if demo is not None else 0,
        "batch_rule": (f"{cfg.batch // 2} demo + {cfg.batch - cfg.batch // 2} "
                       "online per critic minibatch once online data exists; "
                       "all-demo before, all-online if no demos")
        if demo is not None else f"{cfg.batch} online (no prior data)",
        "actor_minibatch": "current-stage rows of the last critic minibatch;"
                           " input = one uniformly chosen cached BASE window "
                           "at s (draws_t)",
        "anchor": carry_info,
        "critic_data": ("1:1 current-stage (online + --demos) : retained "
                        "prior-stage memory") if carry_info else
                       "current-stage transitions (online + --demos)",
        "rl_mix": dict(cfg.mix),
        "timeout_terminal": cfg.timeout_terminal,
        "recovery_frac": cfg.recovery_frac,
        "deploy_edit_scale": cfg.deploy_edit_scale,
        "namespace": {f: f"rl6/{f}/{cfg.run_tag}" for f, _ in cfg.mix},
    }
    log.event("composition", composition)
    print("R6 replay/prior-data composition:", json.dumps(composition, indent=1),
          flush=True)

    log.stage("collect_and_learn")
    vec = VecEnv(cfg.n_envs, cfg.workers, CONSTANTS)
    try:
        summary = _loop(cfg, log, base, agent, learner, online, demo, vec,
                        timers, sha, meta, base_cfg, base_state, carry_info,
                        composition)
    finally:
        vec.close()
    summary["wall_s"] = round(time.perf_counter() - wall0, 2)
    summary["timing"] = timers.report()
    with open(os.path.join(cfg.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log.event("summary", summary)
    return summary, {"online": online, "demo": demo, "agent": agent,
                     "learner": learner, "base": base}


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _loop(cfg, log, base, agent, learner, online, demo, vec, timers, sha,
          meta, base_cfg, base_state, carry_info, composition) -> dict:
    E = cfg.n_envs
    zeros_draws = np.zeros((cfg.n_draws, 8, 3), dtype=np.float32)
    fam_counter = collections.Counter()
    ep_counter = [0]
    completed = []                       # episode summaries (no arrays)
    last_n = {f: collections.deque(maxlen=cfg.memory_episodes)
              for f in families.FAMILIES}
    ep_log = open(os.path.join(cfg.out, "episodes.jsonl"), "w")
    st = [None] * E
    env_steps = 0
    calls_accounted = 0
    n_updates = 0
    next_save = cfg.save_every
    saved = []
    last_upd = {}
    tick = 0

    def new_episode():
        n = ep_counter[0]
        ep_counter[0] += 1
        fam = pick_family(cfg.mix, cfg.run_tag, n)
        idx = fam_counter[fam]
        fam_counter[fam] += 1
        scene = families.rl_scene(fam, f"rl6/{fam}/{cfg.run_tag}", idx,
                                  CONSTANTS, cfg.recovery_frac)
        return {"episode": n, "family": fam, "scene_index": idx,
                "recovery": families.is_recovery_scene(scene),
                "seed_path": scene.seed_path, "transitions": [],
                "actions": [], "replan": 0}, scene

    def start(env_ids):
        eps = [new_episode() for _ in env_ids]
        t0 = time.perf_counter()
        res = vec.reset([(i, e["family"], sc) for i, (e, sc) in zip(env_ids, eps)])
        timers.add("env_reset", t0)
        out = []
        for i, (e, _sc), r in zip(env_ids, eps, res):
            fi = online.add_frame(r["frame"])
            out.append((i, e, r, fi))
        return out

    def set_state(i, e, frame, prev, prop, f_t, f_tm1):
        st[i] = {"ep": e, "frame": frame, "prev": prev, "prop": prop,
                 "f_t": f_t, "f_tm1": f_tm1, "draws": None}

    for i, e, r, fi in start(list(range(E))):
        set_state(i, e, r["frame"], r["frame"], r["proprio"], fi, fi)
    t0 = time.perf_counter()
    d0 = base.draws(np.stack([s["frame"] for s in st]),
                    np.stack([s["prev"] for s in st]),
                    np.stack([s["prop"] for s in st]),
                    [draw_prefix(cfg.run_tag, s["ep"]["seed_path"], 0) for s in st])
    timers.add("base_draws", t0)
    for i in range(E):
        st[i]["draws"] = d0[i]

    def save(name):
        path = os.path.join(cfg.out, name)
        eps = sorted((e for f in families.FAMILIES for e in last_n[f]),
                     key=lambda e: e["episode"])
        mem = memory_arrays(online, eps)
        tmp_mem = memory_path_of(path) + ".tmp.npz"
        save_memory(tmp_mem, mem)
        os.replace(tmp_mem, memory_path_of(path))
        ckpt = {
            "kind": CKPT_KIND, "format": CKPT_FORMAT,
            "config": asdict(cfg), "git_sha": sha,
            "world_version": WORLD_VERSION, "constants_hash": CONSTANTS_HASH,
            "torch": torch.__version__,
            "env_steps": env_steps, "episodes": len(completed),
            "updates": n_updates, "online_transitions": len(online),
            "agent_meta": meta,
            "base": {"path": cfg.base, "sha256": _sha256(cfg.base),
                     "config": base_cfg, "state": base_state},
            "critic": agent.critic.state_dict(),
            "critic_target": agent.critic_target.state_dict(),
            "actor": agent.actor.state_dict() if agent.actor is not None else None,
            "log_alpha": agent.log_alpha.detach().cpu(),
            "opt_critic": learner.opt_critic.state_dict(),
            "opt_actor": learner.opt_actor.state_dict() if learner.opt_actor else None,
            "opt_alpha": learner.opt_alpha.state_dict() if learner.opt_alpha else None,
            "memory_file": os.path.basename(memory_path_of(path)),
            "memory_composition": memory_composition(mem),
            "composition": composition, "carry": carry_info,
            "family_counters": dict(fam_counter),
            "timing": timers.report(),
        }
        torch.save(ckpt, path + ".tmp")
        os.replace(path + ".tmp", path)
        saved.append(name)
        log.event("checkpoint", {"name": name, "env_steps": env_steps})

    while env_steps < cfg.env_steps:
        # ---- act
        t0 = time.perf_counter()
        draws = torch.stack([s["draws"] for s in st])
        chosen, _idx, qv, n_cand = act_batch(
            agent, np.stack([s["frame"] for s in st]),
            np.stack([s["prev"] for s in st]),
            np.stack([s["prop"] for s in st]), draws, cfg.run_tag,
            [s["ep"]["seed_path"] for s in st],
            [s["ep"]["replan"] for s in st], True, cfg.device, 1.0)
        windows = chosen.cpu().numpy().astype(np.float32)
        wexec = exec_window(chosen).cpu().numpy().astype(np.float32)
        t0 = timers.add("act", t0)
        # ---- env
        res = vec.step([(i, wexec[i]) for i in range(E)])
        t0 = timers.add("env_step", t0)
        ended = [i for i in range(E) if res[i]["success"] or res[i]["truncated"]]
        # ---- finish ended episodes, start new ones
        new_eps = start(ended) if ended else []
        t0 = time.perf_counter()
        # ---- one base call: s' of non-terminal + s0 of new episodes
        need_i = [i for i in range(E) if not res[i]["success"]]
        frames_n = [res[i]["frame"] for i in need_i] + [r["frame"] for _i, _e, r, _f in new_eps]
        frames_p = [res[i]["frame_prev"] for i in need_i] + [r["frame"] for _i, _e, r, _f in new_eps]
        props = [res[i]["proprio"] for i in need_i] + [r["proprio"] for _i, _e, r, _f in new_eps]
        prefixes = [draw_prefix(cfg.run_tag, st[i]["ep"]["seed_path"],
                                st[i]["ep"]["replan"] + 1) for i in need_i] + \
                   [draw_prefix(cfg.run_tag, e["seed_path"], 0)
                    for _i, e, _r, _f in new_eps]
        dn = base.draws(np.stack(frames_n), np.stack(frames_p), np.stack(props),
                        prefixes) if prefixes else None
        timers.add("base_draws", t0)
        d_next = {i: dn[j] for j, i in enumerate(need_i)}
        d_new = {i: dn[len(need_i) + j] for j, (i, _e, _r, _f) in enumerate(new_eps)}
        # ---- store transitions
        t0 = time.perf_counter()
        for i in range(E):
            s, r = st[i], res[i]
            f_nm1 = online.add_frame(r["frame_prev"])
            f_n = online.add_frame(r["frame"])
            # timeout_terminal: a t_max cutoff is stored as a terminal
            # failure (r=0, no bootstrap); its s' draws are never read
            # (zeros, as for success terminals)
            tout = bool(cfg.timeout_terminal and r["truncated"]
                        and not r["success"])
            dn_i = d_next[i].cpu().numpy() \
                if (i in d_next and not tout) else zeros_draws
            ti = online.add(s["f_t"], s["f_tm1"], s["prop"], windows[i],
                            1.0 if r["success"] else 0.0, r["k"],
                            r["success"] or tout,
                            r["truncated"] and not tout, f_n, f_nm1, r["proprio"],
                            s["draws"].cpu().numpy(), dn_i,
                            s["ep"]["family"], s["ep"]["replan"],
                            s["ep"]["seed_path"])
            e = s["ep"]
            e["transitions"].append(ti)
            e["actions"].append(r["actions"])
            env_steps += r["k"]
            if i in ended:
                acts = np.concatenate(e["actions"])
                row = {"episode": e["episode"], "family": e["family"],
                       "scene_index": e["scene_index"],
                       "seed_path": e["seed_path"], "success": r["success"],
                       "recovery": e["recovery"],
                       "T": int(r["t"]), "n_transitions": len(e["transitions"]),
                       "env_steps_at_end": env_steps,
                       "actions": [[float(x) for x in a] for a in acts]}
                ep_log.write(json.dumps(row) + "\n")
                completed.append({k: row[k] for k in
                                  ("episode", "family", "success", "T")})
                last_n[e["family"]].append({"episode": e["episode"],
                                            "family": e["family"],
                                            "transitions": list(e["transitions"])})
            else:
                e["replan"] += 1
                set_state(i, e, r["frame"], r["frame_prev"], r["proprio"],
                          f_n, f_nm1)
                st[i]["draws"] = d_next[i]
        for i, e, r, fi in new_eps:
            set_state(i, e, r["frame"], r["frame"], r["proprio"], fi, fi)
            st[i]["draws"] = d_new[i]
        timers.add("store", t0)
        ep_log.flush()
        # ---- learn
        while len(online) // cfg.update_every > calls_accounted:
            calls_accounted += 1
            if len(completed) >= cfg.start_episodes:
                t0 = time.perf_counter()
                last_upd = learner.update_call(online, demo)
                timers.add("update_call", t0)
                n_updates += 1
        tick += 1
        if tick % cfg.log_every == 0:
            log.event("progress", _progress(env_steps, completed, n_updates,
                                            learner, last_upd, n_cand,
                                            float(qv.mean()), timers))
        if env_steps >= next_save and env_steps < cfg.env_steps:
            save(f"ckpt_{next_save:07d}.pt")
            while next_save <= env_steps:
                next_save += cfg.save_every
    ep_log.close()
    save("ckpt_final.pt")
    log.event("progress", _progress(env_steps, completed, n_updates, learner,
                                    last_upd, n_cand, float(qv.mean()), timers))
    return {"env_steps": env_steps, "episodes": len(completed),
            "updates": n_updates, "critic_steps": learner.n_critic,
            "actor_steps": learner.n_actor, "online_transitions": len(online),
            "checkpoints": saved, "per_family": _per_family(completed),
            "git_sha": sha}


def _per_family(completed: list) -> dict:
    out = {}
    for f in families.FAMILIES:
        rows = [c for c in completed if c["family"] == f]
        if rows:
            out[f] = {"episodes": len(rows),
                      "successes": sum(1 for c in rows if c["success"])}
    return out


def _progress(env_steps, completed, n_updates, learner, last_upd, n_cand,
              q_act, timers) -> dict:
    recent = completed[-100:]
    fam = {}
    for f in families.FAMILIES:
        rows = [c for c in recent if c["family"] == f]
        if rows:
            fam[f] = round(sum(c["success"] for c in rows) / len(rows), 3)
    out = {"env_steps": env_steps, "episodes": len(completed),
           "updates": n_updates, "critic_steps": learner.n_critic,
           "n_candidates": n_cand, "q_act_mean": round(q_act, 4),
           "recent100_success": fam,
           "timing_s": {k: v["total_s"] for k, v in timers.report().items()}}
    out.update({k: (round(v, 5) if isinstance(v, float) and math.isfinite(v)
                    else v) for k, v in last_upd.items()})
    return out
