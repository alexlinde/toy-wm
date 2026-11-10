"""R6 throughput benchmark (measurement only; trains nothing, writes nothing
under runs/). Sections run as separate invocations (--section) and write
JSON to --work-dir; --section assemble merges them into the artifact.

  physics | render | teacher | policy | batch | train | mp | worker | assemble
"""

import argparse
import contextlib
import datetime
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

SUITES = os.path.join(REPO, "suites")
FAMS = {
    "F1": ("suite_r1_heldout_v1.json", "teacher:push_v1"),
    "F2": ("suite_r2_heldout_v1.json", "teacher:push2_color"),
    "F3": ("suite_f3_heldout_v1.json", "teacher:pick_place"),
    "F4": ("suite_f4_heldout_marker_v1.json", "teacher:auto4"),
}
CKPTS = {
    "l1": "runs/r3/l1_united_s0/ckpt_060000.pt",
    "dp": "runs/r3/united_s0/ckpt_060000.pt",
    "dp_aux": "runs/r45/t3_ssm_aux_s0/ckpt_060000.pt",
}


# ------------------------------------------------------------------ utils

def sysload() -> dict:
    with open("/proc/loadavg") as f:
        parts = f.read().split()
    up = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    return {"loadavg": [float(x) for x in parts[:3]], "uptime": up}


def busy_fraction(seconds: float) -> float:
    def snap():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return sum(v), v[3] + v[4]
    t0, i0 = snap()
    time.sleep(seconds)
    t1, i1 = snap()
    return 1.0 - (i1 - i0) / max(1, t1 - t0)


def stats(xs: list) -> dict:
    a = np.asarray(xs, dtype=np.float64)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3),
            "iqr": float(q3 - q1), "n": int(len(a)), "min": float(a.min()),
            "max": float(a.max())}


def repeat(fn, min_reps: int, min_seconds: float) -> list:
    """fn() -> (units, elapsed). One untimed warmup, then reps until both
    min_reps and min_seconds are met. Returns per-rep rates (units/s)."""
    fn()
    rates, tot = [], 0.0
    while len(rates) < min_reps or tot < min_seconds:
        units, el = fn()
        rates.append(units / el)
        tot += el
    return rates


def subsample(scenes: list, n: int) -> list:
    step = max(1, len(scenes) // n)
    return scenes[::step][:n]


def load_scenes(fam: str) -> list:
    from toy_wm.data.collect import any_scene_from_dict
    from toy_wm.world.scenes import load_suite
    suite = load_suite(os.path.join(SUITES, FAMS[fam][0]))
    return [any_scene_from_dict(r["scene"]) for r in suite["scenes"]]


def teacher_for(fam: str, scene):
    from toy_wm.data import collect
    collect._POLICY_SCENE["scene"] = scene
    return collect.make_policy(FAMS[fam][1], scene.seed_path, "")


def teacher_actions(fam: str, scenes: list) -> list:
    from toy_wm.data.rollout import rollout
    from toy_wm.world.constants import CONSTANTS
    out = []
    for s in scenes:
        r = rollout(s, teacher_for(fam, s), CONSTANTS, 0.0, s.seed_path, False)
        out.append(r.actions)
    return out


def header(work_dir: str, name: str) -> dict:
    return {"section": name, "load_before": sysload(),
            "started": datetime.datetime.now(datetime.UTC).isoformat()}


def save(work_dir: str, name: str, obj: dict) -> None:
    obj["load_after"] = sysload()
    with open(os.path.join(work_dir, f"sec_{name}.json"), "w") as f:
        json.dump(obj, f, indent=1)
    print(json.dumps(obj, indent=1)[:3000], flush=True)


# --------------------------------------------------------- 1/2 physics, render

def sec_physics(a, render: bool) -> dict:
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.world import World
    name = "render" if render else "physics"
    out = header(a.work_dir, name)
    out["families"] = {}
    for fam in FAMS:
        scenes = subsample(load_scenes(fam), a.max_scenes)
        acts = teacher_actions(fam, scenes)

        def one():
            n = 0
            t0 = time.perf_counter()
            for s, ac in zip(scenes, acts):
                w = World(s, CONSTANTS)
                for x in ac:
                    w.step(x)
                    if render:
                        w.render_obs()
                n += len(ac)
            return n, time.perf_counter() - t0
        rates = repeat(one, a.reps, a.min_seconds)
        out["families"][fam] = {
            "steps_per_s": stats(rates), "n_scenes": len(scenes),
            "steps_per_pass": int(sum(len(x) for x in acts))}
        print(name, fam, out["families"][fam]["steps_per_s"], flush=True)
    save(a.work_dir, name, out)
    return out


# ------------------------------------------------------------------ 3 teacher

def sec_teacher(a) -> dict:
    from toy_wm.data.rollout import rollout
    from toy_wm.world.constants import CONSTANTS
    out = header(a.work_dir, "teacher")
    out["families"] = {}
    for fam in FAMS:
        scenes = subsample(load_scenes(fam), a.max_scenes)
        res = {}
        for rec in (False, True):
            def one():
                n = 0
                t0 = time.perf_counter()
                for s in scenes:
                    r = rollout(s, teacher_for(fam, s), CONSTANTS, 0.0,
                                s.seed_path, rec)
                    n += r.T
                    one.eps += 1
                    one.succ += int(r.success)
                return n, time.perf_counter() - t0
            one.eps = 0
            one.succ = 0
            t_start = time.perf_counter()
            steps_rates = repeat(one, a.reps, a.min_seconds)
            wall = time.perf_counter() - t_start
            eps_rates = [r / (st / len(scenes)) for r, st in
                         zip(steps_rates, [None] * 0)] if False else None
            # episodes/s per rep = len(scenes) / elapsed; recompute from steps
            res["record_obs" if rec else "no_record"] = {
                "env_steps_per_s": stats(steps_rates),
                "mean_T": None, "success_rate": one.succ / max(1, one.eps),
                "wall_s": wall}
        # episodes/s from mean T
        from toy_wm.data.rollout import rollout as ro
        Ts = [ro(s, teacher_for(fam, s), CONSTANTS, 0.0, s.seed_path, False).T
              for s in scenes]
        mT = float(np.mean(Ts))
        for k in res:
            res[k]["mean_T"] = mT
            res[k]["episodes_per_s"] = {
                kk: (v / mT if kk in ("median", "q1", "q3", "iqr", "min", "max")
                     else v) for kk, v in res[k]["env_steps_per_s"].items()}
        out["families"][fam] = res
        print("teacher", fam, res["no_record"]["env_steps_per_s"]["median"],
              flush=True)
    save(a.work_dir, "teacher", out)
    return out


# ------------------------------------------------------- policy in the loop

_MODEL_CACHE = {}


def install_cached_loader() -> None:
    """collect.make_policy reloads the ckpt for every scene; cache the model
    so the loop measures the policy, not torch.load (load cost reported
    separately)."""
    import torch
    from toy_wm.train.model import PolicyModel, config_from_dict
    from toy_wm.train.policy import CheckpointPolicy

    def from_file(cls, path, device, seed_path, stage_mode, task_id, instr,
                  tape, sampler, noise_salt):
        if path not in _MODEL_CACHE:
            ck = torch.load(path, map_location=device, weights_only=False)
            cfg = config_from_dict(ck["config"])
            m = PolicyModel(cfg)
            key = "ema_state" if ck.get("ema_state") is not None \
                else "model_state"
            m.load_state_dict(ck[key])
            _MODEL_CACHE[path] = (m, cfg)
        m, cfg = _MODEL_CACHE[path]
        return cls(m, device, seed_path, cfg.horizon // 2, stage_mode,
                   task_id, instr, tape, sampler, noise_salt)
    CheckpointPolicy.from_file = classmethod(from_file)


@contextlib.contextmanager
def timers(acc: dict):
    """Accumulate wall time inside World methods, policy act, sample_chunk."""
    from toy_wm.train.model import PolicyModel
    from toy_wm.teachers.base import PixelPolicy
    from toy_wm.train.policy import CheckpointPolicy
    from toy_wm.world.world import World
    targets = [(World, "step", "physics_step"),
               (World, "render_obs", "render"),
               (World, "priv_state", "priv_state"),
               (World, "proprio", "proprio"),
               (World, "observable_state", "observable_state"),
               (CheckpointPolicy, "act_pixels", "policy_act_total"),
               (PolicyModel, "sample_chunk", "policy_sample_chunk")]
    saved = []
    for cls, attr, key in targets:
        orig = getattr(cls, attr)
        acc.setdefault(key, 0.0)

        def mk(orig, key):
            def w(*args, **kw):
                t0 = time.perf_counter()
                try:
                    return orig(*args, **kw)
                finally:
                    acc[key] += time.perf_counter() - t0
            return w
        setattr(cls, attr, mk(orig, key))
        saved.append((cls, attr, orig))
    try:
        yield
    finally:
        for cls, attr, orig in saved:
            setattr(cls, attr, orig)


def run_policy_pass(policy_name: str, scenes: list, fam: str) -> tuple:
    """Real rollout() over scenes -> (per-episode seconds, Ts, successes)."""
    from toy_wm.data import collect
    from toy_wm.data.rollout import rollout
    from toy_wm.world.constants import CONSTANTS
    secs, Ts, succ = [], [], 0
    for s in scenes:
        collect._POLICY_SCENE["scene"] = s
        collect._POLICY_SCENE["sampler"] = "ddpm100"  # measured sampler (see notes)
        collect._POLICY_SCENE["noise_salt"] = ""
        t0 = time.perf_counter()
        pol = collect.make_policy(policy_name, s.seed_path, "cpu")
        r = rollout(s, pol, CONSTANTS, 0.0, s.seed_path, False)
        secs.append(time.perf_counter() - t0)
        Ts.append(r.T)
        succ += int(r.success)
    return secs, Ts, succ


def measure_policy(policy_name: str, scenes: list, fam: str, threads: int,
                   min_seconds: float, do_breakdown: bool) -> dict:
    import torch
    torch.set_num_threads(threads)
    run_policy_pass(policy_name, scenes[:1], fam)          # warmup
    all_secs, all_Ts, succ, passes = [], [], 0, 0
    t0 = time.perf_counter()
    while passes < 1 or time.perf_counter() - t0 < min_seconds:
        s, T, sc = run_policy_pass(policy_name, scenes, fam)
        all_secs += s
        all_Ts += T
        succ += sc
        passes += 1
    wall = sum(all_secs)
    res = {"threads": threads, "n_episodes": len(all_secs), "passes": passes,
           "episodes_per_s": len(all_secs) / wall,
           "env_steps_per_s": sum(all_Ts) / wall,
           "mean_T": float(np.mean(all_Ts)),
           "success_rate": succ / len(all_secs),
           "episode_seconds": stats(all_secs),
           "episodes_per_s_from_median_episode": 1.0 / float(np.median(all_secs))}
    if do_breakdown:
        acc = {}
        with timers(acc):
            s, T, _ = run_policy_pass(policy_name, scenes, fam)
        tot = sum(s)
        n_steps = sum(T)
        acc["total"] = tot
        acc["other_rollout_overhead"] = tot - acc["policy_act_total"] \
            - acc["physics_step"] - acc["render"] - acc["priv_state"] \
            - acc["proprio"]
        acc["policy_non_forward"] = acc["policy_act_total"] \
            - acc["policy_sample_chunk"]
        res["breakdown_seconds"] = acc
        res["breakdown_frac"] = {k: v / tot for k, v in acc.items()}
        res["breakdown_ms_per_env_step"] = {k: 1e3 * v / n_steps
                                            for k, v in acc.items()}
    return res


def sec_policy(a) -> dict:
    import torch
    install_cached_loader()
    out = header(a.work_dir, "policy")
    out["default_threads"] = torch.get_num_threads()
    out["note"] = ("ckpt loaded once per (path) via cached from_file; "
                   "collect.py reloads per scene. record_obs=False.")
    t0 = time.perf_counter()
    torch.load(os.path.join(REPO, CKPTS["dp"]), map_location="cpu",
               weights_only=False)
    out["ckpt_load_seconds_dp"] = time.perf_counter() - t0
    plan = []
    for tag, fams in (("l1", ["F1", "F2", "F3"]), ("dp", ["F1", "F2", "F3"]),
                      ("dp_aux", ["F4"])):
        for fam in fams:
            plan.append((tag, fam))
    only = a.only.split(",") if a.only else None
    out["runs"] = {}
    for tag, fam in plan:
        if only and f"{tag}:{fam}" not in only:
            continue
        scenes = load_scenes(fam)
        n = a.dp_scenes if tag != "l1" else a.l1_scenes
        step_ = max(1, len(scenes) // n)
        scenes = scenes[::step_][:n]
        pname = "ckpt:" + os.path.join(REPO, CKPTS[tag])
        for th in (1, out["default_threads"]):
            key = f"{tag}:{fam}:threads{th}"
            out["runs"][key] = measure_policy(pname, scenes, fam, th,
                                              a.min_seconds, True)
            r = out["runs"][key]
            print(key, f"eps/s={r['episodes_per_s']:.3f} "
                  f"steps/s={r['env_steps_per_s']:.1f} T={r['mean_T']:.1f} "
                  f"succ={r['success_rate']:.2f}", flush=True)
    save(a.work_dir, "policy", out)
    return out


# ------------------------------------------------------- 5 batched forward

def sec_batch(a) -> dict:
    import torch
    from toy_wm.train.model import PolicyModel, config_from_dict
    out = header(a.work_dir, "batch")
    out["models"] = {}
    for tag in ("l1", "dp"):
        ck = torch.load(os.path.join(REPO, CKPTS[tag]), map_location="cpu",
                        weights_only=False)
        cfg = config_from_dict(ck["config"])
        m = PolicyModel(cfg)
        key = "ema_state" if ck.get("ema_state") is not None else "model_state"
        m.load_state_dict(ck[key])
        m.eval()
        out["models"][tag] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                              "dp_steps": cfg.dp_steps,
                              "task_token": cfg.task_token, "res": {}}
        for th in (1, 8):
            torch.set_num_threads(th)
            for B in (1, 8, 32, 128):
                g0 = torch.Generator().manual_seed(0)
                obs = torch.rand(B, 3, 64, 64, generator=g0)
                prev = torch.rand(B, 3, 64, 64, generator=g0)
                prop = torch.rand(B, 4, generator=g0)
                task = torch.zeros(B, dtype=torch.long) if cfg.task_token \
                    else None

                def full():
                    gen = torch.Generator().manual_seed(1)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        m.sample_chunk(obs, prev, prop, gen, None, task, None, "ddpm100")
                    return 1, time.perf_counter() - t0

                def trunk():
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        m.trunk(obs, prev, prop)
                    return 1, time.perf_counter() - t0
                tf = [1.0 / r for r in repeat(full, a.reps, a.min_seconds)]
                tt = [1.0 / r for r in repeat(trunk, a.reps, a.min_seconds)]
                s = stats(tf)
                out["models"][tag]["res"][f"threads{th}:B{B}"] = {
                    "forward_seconds": s, "trunk_seconds": stats(tt),
                    "per_replan_sample_ms": 1e3 * s["median"] / B,
                    "amortized_ms_per_env_step": 1e3 * s["median"] / B / 8.0}
                print(tag, th, B, f"{s['median']*1e3:.1f} ms  per-sample "
                      f"{1e3*s['median']/B:.2f} ms", flush=True)
    save(a.work_dir, "batch", out)
    return out


# -------------------------------------------------------- 7 gradient step

def sec_train(a) -> dict:
    import shutil
    import torch
    from toy_wm.train.dataset import load_corpus
    from toy_wm.train.model import PolicyModel, config_from_dict
    from toy_wm.train.train import EMA
    out = header(a.work_dir, "train")
    src = os.path.join(REPO, "runs/r3_corpus_push2")
    sub = os.path.join(a.work_dir, "corpus_sub")
    if os.path.exists(sub):
        shutil.rmtree(sub)
    os.makedirs(sub)
    with open(os.path.join(src, "index.json")) as f:
        idx = json.load(f)
    rows = [r for r in idx["episodes"] if r["success"]][: a.corpus_eps]
    for r in rows:
        os.symlink(os.path.join(src, r["episode_id"] + ".npz"),
                   os.path.join(sub, r["episode_id"] + ".npz"))
    idx["episodes"] = rows
    with open(os.path.join(sub, "index.json"), "w") as f:
        json.dump(idx, f)
    t0 = time.perf_counter()
    train_ds, _val, _rep = load_corpus([(1, sub)], 16, 5, "cpu")
    out["corpus_load_s"] = time.perf_counter() - t0
    out["corpus_samples"] = train_ds.n_samples
    out["models"] = {}
    for tag in ("dp", "l1"):
        ck = torch.load(os.path.join(REPO, CKPTS[tag]), map_location="cpu",
                        weights_only=False)
        cfg = config_from_dict(ck["config"])
        for th in (8, 1):
            torch.set_num_threads(th)
            torch.manual_seed(0)
            model = PolicyModel(cfg)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4,
                                    betas=(0.95, 0.999), weight_decay=1e-6)
            ema = EMA(model) if tag == "dp" else None
            gi = torch.Generator().manual_seed(0)
            gl = torch.Generator().manual_seed(1)
            step = [0]

            def one():
                t0 = time.perf_counter()
                idx_ = torch.randint(train_ds.n_samples, (a.batch,),
                                     generator=gi)
                b = train_ds.batch(idx_)
                loss = model.loss(b, gl)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step[0] += 1
                if ema is not None:
                    ema.update(model, step[0])
                return 1, time.perf_counter() - t0
            secs = [1.0 / r for r in repeat(one, a.reps, a.min_seconds)]
            out["models"][f"{tag}:threads{th}"] = {
                "sec_per_step": stats(secs), "batch": a.batch}
            print(tag, th, stats(secs), flush=True)
    # A100 reference from logs: wall_s deltas over 500-step windows without
    # a dev-eval inside (eval windows are outliers; take the median)
    out["a100_log"] = {}
    for tag, path in (("dp", "runs/r3/united_s0/log.jsonl"),
                      ("l1", "runs/r3/l1_united_s0/log.jsonl")):
        rows_ = [json.loads(x) for x in open(os.path.join(REPO, path))]
        w = [(r["step"], r["wall_s"]) for r in rows_ if "wall_s" in r]
        d = [(w[i][1] - w[i - 1][1]) / (w[i][0] - w[i - 1][0])
             for i in range(1, len(w))]
        out["a100_log"][tag] = {
            "sec_per_step_median_window": float(np.median(d)),
            "sec_per_step_overall": w[-1][1] / w[-1][0],
            "note": "batch 64 per runs/*/log.jsonl; overall includes dev "
                    "evals at 3 checkpoints"}
    save(a.work_dir, "train", out)
    return out


# ------------------------------------------------------ 6 multi-process

def wait_for_quiet(max_wait: float) -> dict:
    """Wait (up to max_wait s) for 1-min loadavg <= 1.0. The load average
    lags by minutes after our own sections; instantaneous busy fraction is
    recorded too, so self-induced decay can be told from a foreign load."""
    t0 = time.time()
    obs = []
    while True:
        la = sysload()["loadavg"][0]
        bf = busy_fraction(3.0)
        obs.append({"t": round(time.time() - t0), "load1": la,
                    "busy_frac": round(bf, 3)})
        if la <= 1.0:
            return {"ok": True, "observations": obs}
        if time.time() - t0 > max_wait:
            return {"ok": False, "observations": obs}
        time.sleep(30)


def sec_worker(a) -> None:
    import torch
    torch.set_num_threads(1)
    install_cached_loader()
    scenes = load_scenes("F1")
    mine = [scenes[(a.worker_id * a.episodes + j) % len(scenes)]
            for j in range(a.episodes)]
    pname = "ckpt:" + os.path.join(REPO, CKPTS["dp"])
    run_policy_pass(pname, mine[:1], "F1")                    # warmup/load
    while time.time() < a.start_at:
        time.sleep(0.01)
    t0 = time.time()
    secs, Ts, succ = run_policy_pass(pname, mine, "F1")
    t1 = time.time()
    with open(os.path.join(a.work_dir, f"worker_{a.n_workers}_{a.worker_id}.json"),
              "w") as f:
        json.dump({"t0": t0, "t1": t1, "episode_seconds": secs, "Ts": Ts,
                   "successes": succ}, f)


def sec_mp(a) -> dict:
    out = header(a.work_dir, "mp")
    out["wait"] = wait_for_quiet(a.max_wait)
    out["workload"] = "DP (runs/r3/united_s0) on F1 heldout, threads=1/worker"
    out["k"] = {}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for k in (1, 2, 4, 8):
        la = sysload()
        start = time.time() + 12.0
        procs = [subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--section", "worker",
             "--work-dir", a.work_dir, "--worker-id", str(i),
             "--n-workers", str(k), "--start-at", repr(start),
             "--episodes", str(a.episodes)], env=env) for i in range(k)]
        for p in procs:
            p.wait()
        ws = []
        for i in range(k):
            with open(os.path.join(a.work_dir, f"worker_{k}_{i}.json")) as f:
                ws.append(json.load(f))
        n_eps = k * a.episodes
        wall = max(w["t1"] for w in ws) - min(w["t0"] for w in ws)
        steps = sum(sum(w["Ts"]) for w in ws)
        allsecs = [s for w in ws for s in w["episode_seconds"]]
        out["k"][str(k)] = {
            "load_before": la, "wall_s": wall, "episodes": n_eps,
            "episodes_per_hour": 3600.0 * n_eps / wall,
            "env_steps_per_s": steps / wall,
            "episode_seconds": stats(allsecs),
            "success_rate": sum(w["successes"] for w in ws) / n_eps}
        print("k", k, out["k"][str(k)]["episodes_per_hour"], flush=True)
    save(a.work_dir, "mp", out)
    return out


# ---------------------------------------------------------------- assemble

def host_info() -> dict:
    model = ""
    with open("/proc/cpuinfo") as f:
        for ln in f:
            if ln.startswith("model name"):
                model = ln.split(":", 1)[1].strip()
                break
    import torch
    sha = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    return {"host": platform.node(), "cpu_model": model,
            "nproc": os.cpu_count(), "torch": torch.__version__,
            "python": platform.python_version(), "git_head": sha,
            "date": datetime.datetime.now(datetime.UTC).isoformat()}


def sec_assemble(a) -> None:
    secs = {}
    for n in ("physics", "render", "teacher", "policy", "batch", "train", "mp"):
        p = os.path.join(a.work_dir, f"sec_{n}.json")
        if os.path.exists(p):
            with open(p) as f:
                secs[n] = json.load(f)
    H = {}
    if "physics" in secs and "render" in secs:
        H["env_steps_per_s_per_core"] = {
            f: {"physics_only": secs["physics"]["families"][f]["steps_per_s"]["median"],
                "with_render": secs["render"]["families"][f]["steps_per_s"]["median"]}
            for f in FAMS}
    if "teacher" in secs:
        H["teacher_episodes_per_cpu_hour"] = {
            f: 3600 * secs["teacher"]["families"][f]["no_record"]["episodes_per_s"]["median"]
            for f in FAMS}
    if "policy" in secs:
        pol = {}
        for key, r in secs["policy"]["runs"].items():
            pol[key] = {"episodes_per_cpu_hour_1proc":
                        3600 * r["episodes_per_s"] if key.endswith("threads1")
                        else None,
                        "episodes_per_hour_1proc_default_threads":
                        3600 * r["episodes_per_s"],
                        "env_steps_per_s": r["env_steps_per_s"],
                        "mean_T": r["mean_T"]}
        H["policy_in_loop"] = pol
    if "mp" in secs:
        best = max(secs["mp"]["k"].items(),
                   key=lambda kv: kv[1]["episodes_per_hour"])
        H["best_aggregate_episodes_per_hour_dp_F1"] = {
            "k": int(best[0]), "episodes_per_hour": best[1]["episodes_per_hour"]}
        H["mp_scaling"] = {k: v["episodes_per_hour"] for k, v in
                           secs["mp"]["k"].items()}
    if "batch" in secs and "physics" in secs and "render" in secs:
        v = {}
        for tag, mm in secs["batch"]["models"].items():
            for key, r in mm["res"].items():
                v[f"{tag}:{key}"] = r["amortized_ms_per_env_step"]
        H["batched_forward_amortized_ms_per_env_step"] = v
        # vectorized-RL estimate: env (step+render) per step + fwd/(8B)
        est = {}
        for fam in ("F1", "F2", "F3"):
            env_ms = 1e3 / secs["render"]["families"][fam]["steps_per_s"]["median"]
            for tag in ("l1", "dp"):
                for key in ("threads1:B128", "threads8:B128", "threads8:B32"):
                    f_ms = secs["batch"]["models"][tag]["res"][key]["amortized_ms_per_env_step"]
                    nth = 1 if key.startswith("threads1") else 8
                    est[f"{fam}:{tag}:{key}"] = {
                        "ms_per_env_step_total_serial": env_ms + f_ms,
                        "env_steps_per_s_serial": 1e3 / (env_ms + f_ms),
                        "note": "envs on 1 core + forward with "
                                f"{nth} threads, no overlap"}
        H["vectorized_rollout_estimate"] = est
    out = {"host": host_info(), "headline": H, "sections": secs,
           "notes": [
               "dp deploy sampler in code is 100-step DDPM (dp_steps=100), "
               "not DDIM-10; see sections.batch.models.dp.dp_steps",
               "policy-loop timings use cached ckpt load; record_obs=False",
           ]}
    path = os.path.join(REPO, a.artifact)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(H, indent=1))
    print("wrote", path)


def main() -> None:
    p = argparse.ArgumentParser(description="R6 throughput benchmark")
    p.add_argument("--section", required=True,
                   choices=["physics", "render", "teacher", "policy", "batch",
                            "train", "mp", "worker", "assemble"])
    p.add_argument("--work-dir", required=True)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--min-seconds", type=float, default=30.0)
    p.add_argument("--max-scenes", type=int, default=36)
    p.add_argument("--dp-scenes", type=int, default=12)
    p.add_argument("--l1-scenes", type=int, default=36)
    p.add_argument("--only", default="", help="policy: tag:fam,... filter")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--corpus-eps", type=int, default=60)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--max-wait", type=float, default=600.0)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--start-at", type=float, default=0.0)
    p.add_argument("--artifact", default="research/artifacts/r6_throughput.json")
    a = p.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)
    if a.section == "physics":
        sec_physics(a, False)
    elif a.section == "render":
        sec_physics(a, True)
    elif a.section == "teacher":
        sec_teacher(a)
    elif a.section == "policy":
        sec_policy(a)
    elif a.section == "batch":
        sec_batch(a)
    elif a.section == "train":
        sec_train(a)
    elif a.section == "mp":
        sec_mp(a)
    elif a.section == "worker":
        sec_worker(a)
    else:
        sec_assemble(a)


if __name__ == "__main__":
    main()
