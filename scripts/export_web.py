"""Web export (the R7b before/after viewer). Writes the ONNX graphs of two
plain diffusion-policy checkpoints and the cross-language fixtures the web
tests use.

  web/public/model/manifest.json  arms, task->arm table ("tasks"), heldout
                                  notes, DDPM schedule for the TS sampler
  web/public/model/<arm>_cond.onnx / <arm>_eps.onnx
                                  cond graph (batch 1) + eps graph with a
                                  DYNAMIC batch axis, same I/O contract for
                                  every dp arm
  web/fixtures/*                  golden fixtures: rng/scenes/scenes2/
                                  scenes3/frames* (F1-F3, unchanged),
                                  scenes4/frames4 (F4 generation + raster),
                                  scenes4_rec (near-miss recovery starts,
                                  incl. an infeasible triple),
                                  engine_ped_start (pedestal start-height
                                  rule), policy_io_r7b (cond + eps + one
                                  pinned-noise DDIM draw per exported arm).
                                  Physics parity is gated separately by
                                  fixtures/engine_goldens.json (bit-exact).

The R6 teacher-free (TF) fixtures (scenes6/frames6/tf_episodes) and
policy_io_r6.json are no longer written here; the committed copies stay
and are still checked by their web tests.

The dp browser sampler uses its own noise stream (non-contract): eps
parity is the gate, not full-chunk parity. The RL export path (RLScore /
export_rl / load_rl, R6 design) is kept behind the optional --rl-ckpt for
the next step; it is not exercised by the current export.
"""

import argparse
import base64
import hashlib
import json
import math
import os

import numpy as np
import torch

from toy_wm.data.rollout import rollout
from toy_wm.rl.act import act_batch, redq_path
from toy_wm.rl.base import (N_DDIM, BaseProposer, draw_noise, draw_prefix,
                            model_from_state)
from toy_wm.rl.nets import WIN, candidates, exec_window, head_pair_from_path
from toy_wm.rl.policy import eval_tag
from toy_wm.rl.trainer import CKPT_KIND, build_agent
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.push import STOP_FRAC_V1, PushTeacher
from toy_wm.teachers.push2 import REOPEN_FRAC_V1, Push2Teacher
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.util import git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH
from toy_wm.world.rng import SceneRandom, rng_for, seed_from_path
from toy_wm.world.scenes import BANDS, generate_scene, scene_to_dict
from toy_wm.world.scenes2 import BANDS2, generate_scene2, scene2_to_dict
from toy_wm.world.scenes3 import BANDS3, generate_scene3, scene3_to_dict
from toy_wm.world.scenes4 import (INSTRUCTIONS4, REC4_PED_MODES,
                                  RecoveryInfeasible, bind_instruction,
                                  generate_scene4, recovery_scene4,
                                  scene4_to_dict)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DPCondPlain(torch.nn.Module):
    """Raw obs/proprio -> conditioning vector, normalization inside
    (norm_pixels / norm_proprio) — mirrors PolicyModel.trunk(...)["cond"]."""

    def __init__(self, model: PolicyModel):
        super().__init__()
        self.model = model
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def forward(self, obs_t, obs_tm1, proprio):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        return self.model.trunk(pt, ptm1, prop, None)["cond"]


class DPEps(torch.nn.Module):
    def __init__(self, model: PolicyModel):
        super().__init__()
        self.net = model.head.net

    def forward(self, x, t, cond):
        return self.net(x, t, cond)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def load_model(ckpt_path: str) -> tuple:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    if cfg.instr != "none":
        raise ValueError(f"{ckpt_path}: instruction policies not supported "
                         f"here yet (instr={cfg.instr!r}; the ONNX/web "
                         "export has no instruction input)")
    model = PolicyModel(cfg)
    state = ckpt["ema_state"] if ckpt.get("ema_state") is not None \
        else ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


def sample_policy_inputs():
    """Two mid-rollout (obs_t, obs_tm1, proprio) rows per F1-F3 family."""
    out = []
    fams = [
        ("push", BANDS, generate_scene, lambda s: PushTeacher(CONSTANTS, STOP_FRAC_V1)),
        ("push_push", BANDS2, generate_scene2,
         lambda s: Push2Teacher(CONSTANTS, "color", s.seed_path,
                                  STOP_FRAC_V1, REOPEN_FRAC_V1)),
        ("pick_place", BANDS3, generate_scene3,
         lambda s: PickPlaceTeacher(CONSTANTS, CONSTANTS.ground_z + CONSTANTS.ped_height)),
    ]
    for fam, bands, gen, mk in fams:
        for i in range(2):
            band = sorted(bands)[i % 3]
            s = gen(f"webio3/{fam}/{band}/{i}", band, CONSTANTS)
            res = rollout(s, mk(s), CONSTANTS, 0.0, s.seed_path, True, None, None)
            t = min(5 + 23 * (i + 1), res.T - 1)
            out.append((res.obs[t], res.obs[max(t - 1, 0)], res.proprio[t]))
    return out


def fixtures_static(out_dir: str) -> None:
    golden = {}
    for seed in (0, 54, 123456789):
        r = SceneRandom(seed)
        golden[str(seed)] = [r.next_u32() for _ in range(8)]
    paths = ["suite/dev_v1/A/0", "web/1234/B/0", "demos/r1/v1/C/7"]
    with open(os.path.join(out_dir, "rng.json"), "w") as f:
        json.dump({"u32": golden,
                   "seed64": {p: str(seed_from_path(p)) for p in paths}}, f,
                  indent=1)
    scenes, frames = [], []
    i = 0
    for band in sorted(BANDS):
        for k in range(7):
            sp = f"webfix/{band}/{k}"
            s = generate_scene(sp, band, CONSTANTS)
            scenes.append({"seed_path": sp, "band": band,
                           "scene": scene_to_dict(s)})
            if i % 4 == 0:
                frames.append({"seed_path": sp,
                               "obs_b64": b64(World(s, CONSTANTS).render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump(frames, f, indent=1)


def fixtures_r2(out_dir: str) -> None:
    scenes, frames = [], []
    i = 0
    for band in sorted(BANDS2):
        for k in range(5):
            sp = f"webfix2/{band}/{k}"
            sc = generate_scene2(sp, band, CONSTANTS)
            scenes.append({"seed_path": sp, "band": band,
                           "scene": scene2_to_dict(sc)})
            if i % 3 == 0:
                frames.append({"seed_path": sp,
                               "obs_b64": b64(World(sc, CONSTANTS).render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes2.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames2.json"), "w") as f:
        json.dump(frames, f, indent=1)


def fixtures_r3(out_dir: str) -> None:
    """scenes3 generation contract + pedestal-render byte-exact frames."""
    scenes, frames = [], []
    i = 0
    for band in sorted(BANDS3):
        for k in range(5):
            sp = f"webfix3/{band}/{k}"
            sc = generate_scene3(sp, band, CONSTANTS)
            scenes.append({"seed_path": sp, "band": band,
                           "scene": scene3_to_dict(sc)})
            if i % 3 == 0:
                frames.append({"seed_path": sp,
                               "obs_b64": b64(World(sc, CONSTANTS).render_obs())})
            i += 1
    with open(os.path.join(out_dir, "scenes3.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames3.json"), "w") as f:
        json.dump(frames, f, indent=1)


def feeds_plain(ex_row):
    obs_t, obs_tm1, prop = ex_row
    return {"obs_t": obs_t[None].astype(np.float32),
            "obs_tm1": obs_tm1[None].astype(np.float32),
            "proprio": prop[None].astype(np.float32)}


# ---------------------------------------------------------------- R6

class RLScore(torch.nn.Module):
    """One graph for the R6 edit+critic head (toy_wm/rl/act.py at deploy:
    the MEAN edit, no exploration noise). Raw uint8-valued float pixels and
    raw proprio in; normalization inside (norm_pixels / norm_proprio)."""

    def __init__(self, agent):
        super().__init__()
        self.agent = agent
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def forward(self, obs_t, obs_tm1, proprio, draws):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        prop = proprio * self.p_scale + self.p_shift
        enc_on, pf_on = self.agent.critic.encode(pt, ptm1, prop)
        enc_tg, pf_tg = self.agent.critic_target.encode(pt, ptm1, prop)
        cands = candidates(self.agent, enc_on, pf_on, draws.unsqueeze(0), None, 1.0)
        q = self.agent.critic_target.q_values(enc_tg, pf_tg,
                                              exec_window(cands))
        n = draws.shape[0]
        return cands[0, n:], q[:, 0, :]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_rl(rl_path: str, base_path: str) -> tuple:
    """-> (agent eval on CPU, ckpt dict). Fails loudly unless the RL
    checkpoint's embedded base IS the given base checkpoint (sha256 AND
    every tensor of the EMA state identical) — the browser shares the
    base's cond/eps graphs between the base arm and the RL arm."""
    ck = torch.load(rl_path, map_location="cpu", weights_only=False)
    if ck.get("kind") != CKPT_KIND:
        raise SystemExit(f"{rl_path} is not an R6 RL checkpoint")
    if ck["base"]["sha256"] != sha256_file(base_path):
        raise SystemExit(f"{rl_path} was trained on a different base than "
                         f"{base_path}")
    raw = torch.load(base_path, map_location="cpu", weights_only=False)
    key = "ema_state" if raw.get("ema_state") is not None else "model_state"
    emb = ck["base"]["state"]
    if set(emb) != set(raw[key]) or not all(
            torch.equal(emb[k], raw[key][k]) for k in emb):
        raise SystemExit(f"embedded base state of {rl_path} != {base_path}")
    meta = ck["agent_meta"]
    agent = build_agent(meta, "cpu")
    agent.critic.load_state_dict(ck["critic"])
    agent.critic_target.load_state_dict(ck["critic_target"])
    if agent.actor is None:
        raise SystemExit(f"{rl_path} has no edit actor (beta 0)")
    agent.actor.load_state_dict(ck["actor"])
    agent.eval()
    return agent, ck


def schedule_of(model) -> dict:
    head = model.head
    return {
        "n_steps": head.n_steps,
        "betas": [float(v) for v in head.betas],
        "alphas": [float(v) for v in head.alphas],
        "abar": [float(v) for v in head.abar],
        "abar_prev": [float(v) for v in head.abar_prev],
    }


def export_dp_batched(model, out_dir: str, ex, prefix: str,
                      n_batch: int) -> tuple:
    """Token-free base dp: cond graph (batch 1) + eps graph with a DYNAMIC
    batch axis; eps parity gated at batch n_batch."""
    import onnxruntime as ort
    cond_net = DPCondPlain(model).eval()
    eps_net = DPEps(model).eval()
    cond_path = os.path.join(out_dir, f"{prefix}_cond.onnx")
    eps_path = os.path.join(out_dir, f"{prefix}_eps.onnx")
    f0 = feeds_plain(ex[0])
    args0 = (torch.from_numpy(f0["obs_t"]), torch.from_numpy(f0["obs_tm1"]),
             torch.from_numpy(f0["proprio"]))
    torch.onnx.export(cond_net, args0, cond_path,
                      input_names=["obs_t", "obs_tm1", "proprio"],
                      output_names=["cond"], opset_version=17, dynamo=False)
    with torch.no_grad():
        cond_dim = cond_net(*args0).shape[-1]
    x0 = torch.zeros(2, 3, model.cfg.horizon)
    t0 = torch.tensor([50, 50], dtype=torch.long)
    c0 = torch.zeros(2, cond_dim)
    torch.onnx.export(eps_net, (x0, t0, c0), eps_path,
                      input_names=["x", "t", "cond"], output_names=["eps"],
                      dynamic_axes={"x": {0: "B"}, "t": {0: "B"},
                                    "cond": {0: "B"}, "eps": {0: "B"}},
                      opset_version=17, dynamo=False)
    sc = ort.InferenceSession(cond_path)
    se = ort.InferenceSession(eps_path)
    rows, max_c, max_e = [], 0.0, 0.0
    rng = np.random.default_rng(23)
    for row in ex:
        f = feeds_plain(row)
        cond = sc.run(["cond"], f)[0]
        with torch.no_grad():
            c_t = cond_net(*(torch.from_numpy(f[k]) for k in
                             ("obs_t", "obs_tm1", "proprio"))).numpy()
        max_c = max(max_c, float(np.abs(cond - c_t).max()))
        x = rng.standard_normal((n_batch, 3, model.cfg.horizon)).astype(np.float32)
        cb = np.repeat(cond, n_batch, axis=0)
        eps = None
        for k in (99, 50, 3):
            tk = np.full((n_batch,), k, dtype=np.int64)
            eps = se.run(["eps"], {"x": x, "t": tk, "cond": cb})[0]
            with torch.no_grad():
                e_t = eps_net(torch.from_numpy(x), torch.from_numpy(tk),
                              torch.from_numpy(cb)).numpy()
            max_e = max(max_e, float(np.abs(eps - e_t).max()))
        rows.append({"obs_t_b64": b64(row[0]), "obs_tm1_b64": b64(row[1]),
                     "proprio": row[2].tolist(), "cond": cond[0].tolist(),
                     "n": n_batch, "x_b64": b64(x), "k": 3,
                     "eps_b64": b64(eps.astype(np.float32))})
    if max(max_c, max_e) >= 1e-4:
        raise SystemExit(f"PARITY FAIL {prefix}: cond {max_c} eps {max_e}")
    print(f"{prefix} parity ok (cond {max_c:.2e}, eps@B={n_batch} {max_e:.2e})")
    return rows, schedule_of(model), {"cond": max_c, "eps": max_e}


def ts_ddim_draws(se, cond: np.ndarray, x_t: np.ndarray, abar: list,
                  n_steps: int, n_ddim: int) -> np.ndarray:
    """numpy twin of PolicyRunner.ddimDraws (web/lib/policy.ts): double
    arithmetic per element, stored back to float32 each step; x_t
    [N,3,H] -> first-8 windows [N,8,3]."""
    n = x_t.shape[0]
    taus = [math.floor(j * (n_steps - 1) / (n_ddim - 1) + 0.5)
            for j in range(n_ddim - 1, -1, -1)]
    x = x_t.astype(np.float32)
    cb = np.repeat(cond, n, axis=0)
    for j, k in enumerate(taus):
        last = j + 1 >= len(taus)
        ab = abar[k]
        ab_next = 1.0 if last else abar[taus[j + 1]]
        eps = se.run(["eps"], {"x": x, "t": np.full((n,), k, dtype=np.int64),
                               "cond": cb})[0].astype(np.float64)
        x0 = np.clip((x.astype(np.float64) - math.sqrt(1 - ab) * eps)
                     / math.sqrt(ab), -1.0, 1.0)
        nxt = x0 if last else math.sqrt(ab_next) * x0 + math.sqrt(1 - ab_next) * eps
        x = nxt.astype(np.float32)
    return np.clip(x.transpose(0, 2, 1), -1.0, 1.0)[:, :WIN].copy()


def export_rl(agent, ck, base_model, out_dir: str, ex, prefix: str,
              base_prefix: str, seed_tag: str) -> tuple:
    """rl_score graph + gates (see module docstring). ex rows are
    (obs_t, obs_tm1, proprio) uint8/float32 numpy."""
    import onnxruntime as ort
    meta = ck["agent_meta"]
    n = meta["n_draws"]
    web = RLScore(agent).eval()
    path = os.path.join(out_dir, f"{prefix}_score.onnx")
    sc = ort.InferenceSession(os.path.join(out_dir, f"{base_prefix}_cond.onnx"))
    se = ort.InferenceSession(os.path.join(out_dir, f"{base_prefix}_eps.onnx"))
    sched = schedule_of(base_model)
    proposer = BaseProposer(base_model, "cpu", n)
    tag = eval_tag("")
    first = True
    rows = []
    gate = {"draws": 0.0, "edited": 0.0, "q": 0.0, "q_sel": 0.0,
            "same_choice": 0, "rows": 0}
    for i, row in enumerate(ex):
        obs_t, obs_tm1, prop = row
        sp = f"webio6/{seed_tag}/{i}"
        prefix_d = draw_prefix(tag, sp, 0)
        with torch.no_grad():
            d_t = proposer.draws(obs_t[None], obs_tm1[None], prop[None],
                                 [prefix_d])                 # [1,N,8,3]
        f = feeds_plain(row)
        cond = sc.run(["cond"], f)[0]
        noise = draw_noise(prefix_d, n, base_model.cfg.horizon).numpy()
        d_ts = ts_ddim_draws(se, cond, noise, sched["abar"],
                             sched["n_steps"], N_DDIM)
        gate["draws"] = max(gate["draws"],
                            float(np.abs(d_ts - d_t[0].numpy()).max()))
        draws = d_t[0].numpy().astype(np.float32)
        feeds = {"obs_t": f["obs_t"], "obs_tm1": f["obs_tm1"],
                 "proprio": f["proprio"], "draws": draws}
        if first:
            torch.onnx.export(web, tuple(torch.from_numpy(feeds[k]) for k in
                                         ("obs_t", "obs_tm1", "proprio",
                                          "draws")), path,
                              input_names=["obs_t", "obs_tm1", "proprio",
                                           "draws"],
                              output_names=["edited", "q"], opset_version=17,
                              dynamo=False)
            ss = ort.InferenceSession(path)
            first = False
        edited, q = ss.run(["edited", "q"], feeds)
        with torch.no_grad():
            e_t, q_t = web(*(torch.from_numpy(feeds[k]) for k in
                             ("obs_t", "obs_tm1", "proprio", "draws")))
        gate["edited"] = max(gate["edited"],
                             float(np.abs(edited - e_t.numpy()).max()))
        gate["q"] = max(gate["q"], float(np.abs(q - q_t.numpy()).max()))
        # semantics: the lab's own acting rule on the same draws + pair
        chosen, idx, val, nc = act_batch(agent, obs_t[None], obs_tm1[None],
                                         prop[None], d_t, tag, [sp], [0],
                                         False, "cpu")
        a, b = head_pair_from_path(redq_path(tag, sp, 0), agent.n_heads)
        qm = np.minimum(q[a], q[b])
        j = int(np.argmax(qm))
        cands = np.concatenate([draws, edited], axis=0)
        if nc != 2 * n or j != int(idx[0]) or \
                float(np.abs(cands[j] - chosen[0].numpy()).max()) >= 1e-4:
            raise SystemExit(f"SEMANTICS FAIL {prefix} row {i}: ort pick {j} "
                             f"vs act_batch {int(idx[0])}")
        gate["same_choice"] += 1
        gate["rows"] += 1
        gate["q_sel"] = max(gate["q_sel"], abs(float(qm[j]) - float(val[0])))
        srt = np.sort(qm)
        rows.append({"obs_t_b64": b64(obs_t), "obs_tm1_b64": b64(obs_tm1),
                     "proprio": prop.tolist(), "noise_b64": b64(noise),
                     "draws_b64": b64(draws),
                     "chosen": chosen[0].numpy().astype(np.float64).tolist(),
                     "edited_b64": b64(edited.astype(np.float32)),
                     "q_b64": b64(q.astype(np.float32)), "pair": [a, b],
                     "idx": j, "margin": float(srt[-1] - srt[-2])})
    worst = max(gate["edited"], gate["q"], gate["q_sel"])
    if worst >= 1e-4 or gate["draws"] >= 1e-3:
        raise SystemExit(f"PARITY FAIL {prefix}: {gate}")
    print(f"{prefix}_score parity ok (draws {gate['draws']:.2e}, edited "
          f"{gate['edited']:.2e}, q {gate['q']:.2e}, q_sel "
          f"{gate['q_sel']:.2e}, choice {gate['same_choice']}/{gate['rows']})")
    return rows, gate


def fixtures_r4(out_dir: str) -> None:
    """F4 commanded scenes: generation (all six bound instructions) and
    byte-exact t=0 frames incl. tiles, pedestal and goal marker."""
    scenes, frames = [], []
    for i in range(4):
        base = generate_scene4(f"webfix4/{i}", CONSTANTS)
        for k, (o, g) in enumerate(INSTRUCTIONS4):
            t4 = bind_instruction(base, o, g, True)
            scenes.append({"seed_path": t4.seed_path, "instr": [o, g],
                           "scene": scene4_to_dict(t4)})
            if (i + k) % 2 == 0:
                frames.append({"seed_path": t4.seed_path, "instr": [o, g],
                               "obs_b64": b64(World(t4, CONSTANTS).render_obs())})
    with open(os.path.join(out_dir, "scenes4.json"), "w") as f:
        json.dump(scenes, f, indent=1)
    with open(os.path.join(out_dir, "frames4.json"), "w") as f:
        json.dump(frames, f, indent=1)


def _rec_mode(seed_path: str) -> str:
    return rng_for(seed_path + "/recovery").choice(REC4_PED_MODES)


def fixtures_r4_rec(out_dir: str) -> list:
    """recovery_scene4 goldens (R7 amendment #12): tile, pedestal-on and
    pedestal-beside starts plus infeasible triples recorded as such.
    Returns the feasible triples (for the engine golden)."""
    want = {"tile_a": 3, "tile_b": 3, "ped_on": 3, "ped_beside": 3,
            "infeasible": 2}
    got = {k: 0 for k in want}
    rows, feasible = [], []
    for i in range(60):
        sp = f"webfix4r/{i}"
        mode = _rec_mode(sp)
        for o, g in INSTRUCTIONS4:
            try:
                sc = recovery_scene4(sp, o, g, CONSTANTS)
                ok = True
            except RecoveryInfeasible:
                sc, ok = None, False
            cat = "infeasible" if not ok else (
                g if g != "ped" else f"ped_{mode}")
            if got[cat] >= want[cat]:
                continue
            got[cat] += 1
            rows.append({"seed_path": sp, "obj_slot": o, "goal_slot": g,
                         "ped_mode": mode, "feasible": ok,
                         "scene": scene4_to_dict(sc) if ok else None})
            if ok:
                feasible.append((sp, o, g, mode))
    if got != want:
        raise SystemExit(f"recovery fixture coverage short: {got}")
    with open(os.path.join(out_dir, "scenes4_rec.json"), "w") as f:
        json.dump(rows, f, indent=1)
    return feasible


def fixtures_ped_start(out_dir: str, feasible: list, n_steps: int) -> None:
    """Engine golden for the pedestal start-height rule (World.__init__,
    R7 amendment #12): N zero-action steps from a near-miss start. Records
    the initial and per-10-step states of every body so the TS Episode's
    constructor is pinned. One tile start (no footprint overlap) is the
    control; ped-on starts rest on the pedestal top."""
    on = [t for t in feasible if t[2] == "ped" and t[3] == "on"]
    picks = [on[0], next(t for t in on if t[0] != on[0][0]),
             next(t for t in feasible if t[2] == "ped" and t[3] == "beside"),
             next(t for t in feasible if t[2] == "tile_a")]
    out = []
    for sp, o, g, mode in picks:
        scene = bind_instruction(recovery_scene4(sp, o, g, CONSTANTS), o, g,
                                 True)
        world = World(scene, CONSTANTS)

        def state():
            en = world.engine
            r = [en.eff_x, en.eff_z]
            for bd in en.bodies:
                r.extend([bd.x, bd.z, bd.vx, bd.vz])
            return r

        checks = {"0": state()}
        for t in range(n_steps):
            world.step(np.array([0.0, 0.0, 0.0]))
            if (t + 1) % 10 == 0:
                checks[str(t + 1)] = state()
        out.append({"seed_path": sp, "obj_slot": o, "goal_slot": g,
                    "ped_mode": mode, "n_steps": n_steps,
                    "scene": scene4_to_dict(scene), "checks": checks})
    with open(os.path.join(out_dir, "engine_ped_start.json"), "w") as f:
        json.dump(out, f, indent=1)


def ddim_golden(model, sc, se, rows_ex, seed_tag: str, n: int) -> list:
    """Per exported dp arm: the lab's torch DDIM draw on pinned noise
    (BaseProposer.draws) vs the numpy twin of the TS batched DDIM loop on
    the ORT eps graph; gated, and stored for web/tests/policy_io.test.ts."""
    sched = schedule_of(model)
    proposer = BaseProposer(model, "cpu", n)
    tag = eval_tag("")
    rows, worst = [], 0.0
    for i, row in enumerate(rows_ex):
        obs_t, obs_tm1, prop = row
        prefix_d = draw_prefix(tag, f"webio7b/{seed_tag}/{i}", 0)
        with torch.no_grad():
            d_t = proposer.draws(obs_t[None], obs_tm1[None], prop[None],
                                 [prefix_d])[0].numpy()
        f = feeds_plain(row)
        cond = sc.run(["cond"], f)[0]
        noise = draw_noise(prefix_d, n, model.cfg.horizon).numpy()
        d_ts = ts_ddim_draws(se, cond, noise, sched["abar"],
                             sched["n_steps"], N_DDIM)
        worst = max(worst, float(np.abs(d_ts - d_t).max()))
        rows.append({"obs_t_b64": b64(obs_t), "obs_tm1_b64": b64(obs_tm1),
                     "proprio": prop.tolist(), "n": n, "ddim_steps": N_DDIM,
                     "noise_b64": b64(noise),
                     "draws_b64": b64(d_t.astype(np.float32))})
    if worst >= 1e-3:
        raise SystemExit(f"DDIM draw parity fail: {worst}")
    print(f"ddim draws parity ok ({worst:.2e})")
    return rows


def main():
    p = argparse.ArgumentParser(description="R7b web export")
    p.add_argument("--before-ckpt", required=True,
                   help="reference imitation model (arm r7b_before)")
    p.add_argument("--after-ckpt", required=True,
                   help="retrained imitation model (arm r7b_after)")
    p.add_argument("--heldout-note", required=True,
                   help='JSON object: arm id -> heldout note string')
    p.add_argument("--rl-ckpt", default=None,
                   help="optional R6-style RL checkpoint (wired for the "
                        "next step; not used by the current export)")
    p.add_argument("--rl-base-arm", choices=("r7b_before", "r7b_after"),
                   default="r7b_after",
                   help="dp arm whose checkpoint --rl-ckpt was trained on")
    p.add_argument("--n-batch", type=int, default=32,
                   help="eps parity / DDIM golden batch size")
    p.add_argument("--ped-start-steps", type=int, default=60)
    p.add_argument("--out-model-dir", required=True)
    p.add_argument("--out-fixtures-dir", required=True)
    a = p.parse_args()

    os.makedirs(a.out_model_dir, exist_ok=True)
    os.makedirs(a.out_fixtures_dir, exist_ok=True)
    notes = json.loads(a.heldout_note)
    arms = (("r7b_before", a.before_ckpt), ("r7b_after", a.after_ckpt))
    for arm, _ in arms:
        if arm not in notes:
            raise SystemExit(f"--heldout-note lacks arm {arm}")
    ex = sample_policy_inputs()

    manifest = {"code_git_sha": git_sha(REPO), "constants_hash": CONSTANTS_HASH,
                "exec_horizon": 8, "horizon": 16, "models": {}}
    io = {}
    parity = {}
    import onnxruntime as ort
    loaded = {}
    for arm, ck in arms:
        model, ckpt = load_model(ck)
        rows, schedule, gate = export_dp_batched(
            model, a.out_model_dir, ex, arm, a.n_batch)
        sc = ort.InferenceSession(os.path.join(a.out_model_dir, f"{arm}_cond.onnx"))
        se = ort.InferenceSession(os.path.join(a.out_model_dir, f"{arm}_eps.onnx"))
        io[f"{arm}_eps"] = rows[:2]
        io[f"{arm}_ddim"] = ddim_golden(model, sc, se, ex[:2], arm, a.n_batch)
        parity[arm] = gate
        loaded[arm] = (model, ckpt, ck)
        manifest["models"][arm] = {
            "kind": "ddpm", "cond_file": f"{arm}_cond.onnx",
            "eps_file": f"{arm}_eps.onnx",
            "ckpt": os.path.basename(ck), "step": ckpt.get("step"),
            "heldout": notes[arm], "schedule": schedule,
        }
    if a.rl_ckpt:
        # wired for the next step: adds an RL arm on top of one dp arm; the
        # task->arm table below is NOT extended here (decide at that step)
        _, _, base_ck = loaded[a.rl_base_arm]
        agent, rck = load_rl(a.rl_ckpt, base_ck)
        rl_arm = "r7b_rl"
        meta = rck["agent_meta"]
        rl_model = model_from_state(rck["base"]["config"],
                                    rck["base"]["state"], "cpu")
        rows, g_rl = export_rl(agent, rck, rl_model, a.out_model_dir, ex,
                               rl_arm, a.rl_base_arm, "rl")
        io[f"{rl_arm}_score"] = rows[:3]
        parity[rl_arm] = g_rl
        manifest["models"][rl_arm] = {
            "kind": "rl", "base_arm": a.rl_base_arm,
            "cond_file": f"{a.rl_base_arm}_cond.onnx",
            "eps_file": f"{a.rl_base_arm}_eps.onnx",
            "score_file": f"{rl_arm}_score.onnx",
            "ckpt": os.path.basename(a.rl_ckpt),
            "run": os.path.basename(os.path.dirname(a.rl_ckpt)),
            "step": rck["env_steps"], "step_unit": "env_steps",
            "base_ckpt": os.path.basename(base_ck),
            "base_run": os.path.basename(os.path.dirname(base_ck)),
            "heldout": notes.get(rl_arm, "?"),
            "schedule": manifest["models"][a.rl_base_arm]["schedule"],
            "sampler": "ddim10", "ddim_steps": N_DDIM,
            "n_draws": meta["n_draws"], "beta": meta["beta"],
            "n_heads": meta["n_heads"], "exec_window": WIN,
        }
    both = [arm for arm, _ in arms]
    manifest["tasks"] = {t: list(both) for t in
                         ("push", "push_push", "pick_place", "commanded")}
    manifest["parity"] = parity
    with open(os.path.join(a.out_fixtures_dir, "policy_io_r7b.json"), "w") as f:
        json.dump(io, f)

    fixtures_static(a.out_fixtures_dir)
    fixtures_r2(a.out_fixtures_dir)
    fixtures_r3(a.out_fixtures_dir)
    fixtures_r4(a.out_fixtures_dir)
    feasible = fixtures_r4_rec(a.out_fixtures_dir)
    fixtures_ped_start(a.out_fixtures_dir, feasible, a.ped_start_steps)
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"exported R7b -> {a.out_model_dir}")


if __name__ == "__main__":
    main()
