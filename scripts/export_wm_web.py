"""Web export of the R9 pixel world model (`slots`, amendment #31): the
forecast the page draws and the chooser it holds back. The checkpoint is
an argument; everything else comes from the lab code
(toy_wm/wm/model.py, research/artifacts/r9h_chooser.py's `wm:` path).
scripts/export_web.py and scripts/export_lang_web.py are not touched and
none of their files are written.

  uv run python scripts/export_wm_web.py \\
      --ckpt runs/r9m/wm/slots_s0/ckpt.pt --wm-id slots_s0 \\
      --policy-ckpt runs/r8p4/wide/take_s0/train/ckpt_040000.pt \\
      --sets pol:runs/r8p4/wide/take_s0/heldout_f5,arr:runs/r9m/e_arr \\
      --episodes-per-set 4 --frames 0,16 --k 8 \\
      --accuracy-note "R9 #29: moved objects within 2 u at 8 steps, 95.2% \\
E-pol, 54.9% E-arr" \\
      --out-model-dir web/public/model/wm --out-fixtures-dir web/fixtures

web/public/model/wm/ (gitignored; stale *.onnx there are removed first)
  manifest.json    the id, variant, latent layout (391 numbers: tokens,
                   presence, pedestal x), the read-out layout (colour slot
                   c at [2c, 2c+1], then effector x, z, latched; world
                   units = (v + 1) * 32), the roll length (8 control
                   steps), the chooser's constants (K, the score's 0.25 u
                   rounding, the 8-step horizon), checkpoint provenance
                   (path, step, sha256), the accuracy note and the parity
                   gate results with their tolerances
  <id>_encode.onnx obs_t, obs_tm1 float32 [1,OBS_PX,OBS_PX,3] (raw 0-255),
                   proprio float32 [1,4] (raw: eff_x, eff_z, grip_prev,
                   latched) -> z [1,391] (SlotsWorldModel.encode),
                   read [1,11] (its read-out of z); normalisation inside
                   (dataset.norm_pixels / norm_proprio)
  <id>_roll.onnx   z [B,391], actions float32 [B,8,3] (executed actions:
                   dx, dz raw, grip already 0/1) -> z8 [B,391] (the latent
                   after 8 structured steps, WorldModel.rollout over one
                   CHUNK), read8 [B,11] (its read-out); dynamic batch B

web/fixtures/wm_io.json (committed): rows from recorded episodes of
--sets (frames t of --frames in the first --episodes-per-set episodes of
each set; for a set whose episodes carry an `arrange` kind, the first
episode of each kind). Per row: frame t and frame t-1 (t-1 = t at t = 0,
as the evaluator), raw proprio, the instruction ids, the instructed
colour, the other object's colour (`base_color`), the goal kind (tile |
ped | obj) and the lab's goal point (r9h_chooser.goal_of; null for a
stack, whose goal moves with the base: R9 #44), the per-candidate goal
points the score measured to (`goals`, r9h_chooser.goal_at on each
candidate's forecast: the fixed point repeated for a tile or the
pedestal, the top of the forecast base for a stack), and from the lab
code: z and its read-out; K candidate plans drawn as r9h_chooser draws
them (policy --policy-ckpt, candidate 0 from the noise stream of record,
candidate j from `.../cand{j}/...`, one batched DDIM-10 call) with their
x_T; each candidate's z8 and read8 (binarised first 8 steps); the lab's
positions (r9h_chooser.wm_positions: obj_x, obj_z, eff_x, eff_z, base_x,
base_z per candidate), scores (score_of) and the chosen
index; and the recorded executed actions t..t+8 with their read8. Frames
are stored once (a table indexed by the rows).

Gates (the export fails loudly): ORT vs torch on z / read (encode) and on
z8 / read8 at B = 1 and B = K (roll) below PARITY_TOL in normalised
units; the ORT forecast in world units vs r9h_chooser.wm_positions below
POS_TOL_U; the ORT forecast's chosen index equal to the lab's on every
row. No simulator state enters any graph: the inputs are frames,
proprioception and actions (priv_state is not read by this script).
"""

import argparse
import base64
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "research", "artifacts"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import r9h_chooser as H                                         # noqa: E402
from export_web import load_model as load_policy               # noqa: E402
from toy_wm.data.collect import any_scene_from_dict            # noqa: E402
from toy_wm.train.dataset import instr_ids                     # noqa: E402
from toy_wm.train.model import DDIM_STEPS                      # noqa: E402
from toy_wm.train.policy import MASK63                         # noqa: E402
from toy_wm.wm import evaluate as EV                           # noqa: E402
from toy_wm.wm import slots as SL                              # noqa: E402
from toy_wm.wm.model import SLOTS, load_checkpoint             # noqa: E402
from toy_wm.wm.state import CHUNK, POS_SCALE, STATE_DIM, STATE_OBJ  # noqa: E402
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION  # noqa: E402
from toy_wm.world.raster import OBS_PX                         # noqa: E402
from toy_wm.world.rng import seed_from_path                    # noqa: E402
from toy_wm.world.scenes4 import DEST_OBJ, N_OBJ_COLORS        # noqa: E402

PARITY_TOL = 1e-4      # ORT vs torch, normalised latent / read-out units
POS_TOL_U = 1e-2       # ORT forecast vs the lab's wm_positions, world units
ROLL_STEPS = CHUNK     # control steps per roll graph call (the chooser's H = 8)


# ------------------------------------------------------------------ graphs

class EncodeGraph(torch.nn.Module):
    """Raw frames t, t-1 and raw proprio -> (z, read-out of z);
    normalisation as dataset.norm_pixels / norm_proprio (x / 32 - 1 on the
    two coordinates, written as a scale and shift: 1/32 is exact)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("p_scale",
                             torch.tensor([1 / 32.0, 1 / 32.0, 1.0, 1.0]))
        self.register_buffer("p_shift", torch.tensor([-1.0, -1.0, 0.0, 0.0]))

    def forward(self, obs_t, obs_tm1, proprio):
        pt = (obs_t / 255.0).permute(0, 3, 1, 2)
        ptm1 = (obs_tm1 / 255.0).permute(0, 3, 1, 2)
        z = self.model.encode(pt, ptm1, proprio * self.p_scale + self.p_shift)
        return z, self.model.readout(z)


class RollGraph(torch.nn.Module):
    """z and 8 executed actions -> (z after 8 steps, its read-out):
    WorldModel.rollout over one CHUNK, the same calls the evaluator's
    roll_readout makes."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, z, actions):
        z8 = self.model.rollout(z, actions)[:, 0]
        return z8, self.model.readout(z8)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def binarise(plans: np.ndarray, steps: int) -> np.ndarray:
    """[K, >= steps, 3] -> float32 [K, steps, 3], grip at 0.5 as
    r9h_chooser.binarised (dx, dz untouched)."""
    return np.stack([H.binarised(p[:steps]) for p in plans]).astype(np.float32)


# ------------------------------------------------------------------ rows

def parse_sets(spec: str) -> list:
    out = []
    for part in spec.split(","):
        label, _, d = part.partition(":")
        if not label or not d:
            raise SystemExit(f"--sets entry {part!r} is not label:dir")
        out.append((label, d))
    return out


def pick_episodes(d: str, n: int) -> list:
    """The first n episodes of the set's index; where episodes carry an
    arrangement kind (meta `arrange`), the first episode of each kind (in
    index order) instead. -> [(episode_id, arrangement kind or None)]."""
    with open(os.path.join(d, "index.json")) as f:
        rows = json.load(f)["episodes"]
    picked, kinds = [], set()
    for r in rows:
        _, meta, _ = EV.load_eval_episode(os.path.join(d, r["episode_id"] + ".npz"))
        kind = (meta.get("arrange") or {}).get("kind")
        if kind is not None:
            if kind in kinds:
                continue
            kinds.add(kind)
        picked.append((r["episode_id"], kind))
        if len(picked) >= n:
            break
    if len(picked) < n:
        raise SystemExit(f"{d}: only {len(picked)} episodes picked, need {n}")
    return picked


def frame_rows(d: str, label: str, picks: list, frames: list) -> list:
    """Each (episode, t) with t + 8 <= T: frame t, frame t-1, raw proprio,
    the scene, the executed actions t..t+8."""
    out = []
    for eid, kind in picks:
        arrays, meta, ex = EV.load_eval_episode(os.path.join(d, eid + ".npz"))
        T = int(meta["T"])
        for t in frames:
            if t + ROLL_STEPS > T:
                continue
            out.append({"set": label, "episode_id": eid, "arrange": kind,
                        "seed_path": meta["seed_path"], "t": t, "T": T,
                        "scene": meta["scene"],
                        "frame": arrays["obs"][t], "prev": arrays["obs"][max(t - 1, 0)],
                        "proprio": arrays["proprio"][t].astype(np.float32),
                        "rec": ex[t:t + ROLL_STEPS].astype(np.float32)})
    return out


def lab_candidates(policy, row: dict, k: int) -> tuple:
    """K candidates as r9h_chooser.Chooser._replan draws them at re-plan
    t // 8 of the episode's seed path: x_T [K,3,16] and chunks [K,16,3]."""
    from toy_wm.train.dataset import norm_pixels, norm_proprio
    sp0 = row["seed_path"]
    replan = row["t"] // 8
    head = policy.head
    xs = []
    for j in range(k):
        sp = sp0 + (f"/cand{j}" if j > 0 else "")
        gen = torch.Generator()
        gen.manual_seed(seed_from_path(f"sample/{sp}/{replan}") & MASK63)
        xs.append(torch.randn((1, head.act_dim, head.horizon), generator=gen))
    ids = torch.from_numpy(instr_ids(row["scene"])[None])
    with torch.no_grad():
        cond = policy.encode(norm_pixels(torch.from_numpy(row["frame"][None])),
                             norm_pixels(torch.from_numpy(row["prev"][None])),
                             norm_proprio(torch.from_numpy(row["proprio"][None])),
                             ids)["head_cond"]
        x = torch.cat(xs)
        chunks = head._ddim_loop(x.clone(), cond.expand(k, *cond.shape[1:]).contiguous(),
                                 DDIM_STEPS)
    return x.numpy(), chunks.numpy()


def lab_choice(pos: np.ndarray, scene, c) -> tuple:
    """r9h_chooser's scores and choice from positions [K, 4]."""
    scores = [H.score_of(tuple(p), scene, c) for p in pos]
    best = min(range(len(scores)), key=lambda j: (scores[j][0], scores[j][1], j))
    return scores, best


# ------------------------------------------------------------------ export

def export_graphs(model, out_dir: str, wm_id: str, row0: dict, k: int) -> tuple:
    enc_path = os.path.join(out_dir, f"{wm_id}_encode.onnx")
    roll_path = os.path.join(out_dir, f"{wm_id}_roll.onnx")
    enc, roll = EncodeGraph(model).eval(), RollGraph(model).eval()
    f = enc_feeds(row0)
    args = tuple(torch.from_numpy(f[n]) for n in ("obs_t", "obs_tm1", "proprio"))
    torch.onnx.export(enc, args, enc_path, input_names=["obs_t", "obs_tm1", "proprio"],
                      output_names=["z", "read"], opset_version=17, dynamo=False)
    with torch.no_grad():
        z = enc(*args)[0]
    torch.onnx.export(roll, (z.expand(2, -1).contiguous(), torch.zeros(2, ROLL_STEPS, 3)),
                      roll_path, input_names=["z", "actions"], output_names=["z8", "read8"],
                      dynamic_axes={"z": {0: "B"}, "actions": {0: "B"},
                                    "z8": {0: "B"}, "read8": {0: "B"}},
                      opset_version=17, dynamo=False)
    return enc, roll, enc_path, roll_path


def enc_feeds(row: dict) -> dict:
    return {"obs_t": row["frame"][None].astype(np.float32),
            "obs_tm1": row["prev"][None].astype(np.float32),
            "proprio": row["proprio"][None].astype(np.float32)}


def denorm(v: np.ndarray) -> np.ndarray:
    return (v.astype(np.float64) + 1.0) * POS_SCALE


def main():
    p = argparse.ArgumentParser(description="web export of the slots world model")
    p.add_argument("--ckpt", required=True, help="world-model checkpoint (variant slots)")
    p.add_argument("--wm-id", required=True, help="short id; prefixes the ONNX file names")
    p.add_argument("--policy-ckpt", required=True,
                   help="the page's policy checkpoint (draws the chooser fixture's candidates)")
    p.add_argument("--sets", required=True, help="label:dir[,label:dir...] recorded episodes")
    p.add_argument("--episodes-per-set", type=int, required=True)
    p.add_argument("--frames", required=True, help="comma list of frame indices t (multiples of 8)")
    p.add_argument("--k", type=int, required=True, help="chooser candidates per re-plan")
    p.add_argument("--accuracy-note", required=True,
                   help="one line on what the lab measured for this predictor (manifest provenance)")
    p.add_argument("--out-model-dir", required=True)
    p.add_argument("--out-fixtures-dir", required=True)
    a = p.parse_args()
    frames = [int(v) for v in a.frames.split(",")]
    if any(t % 8 for t in frames):
        raise SystemExit("--frames must be multiples of 8 (re-plan steps)")
    if a.k < 2:
        raise SystemExit("--k must be >= 2")
    torch.set_num_threads(1)
    import onnxruntime as ort

    os.makedirs(a.out_model_dir, exist_ok=True)
    os.makedirs(a.out_fixtures_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(a.out_model_dir, "*.onnx")):
        os.remove(stale)

    model, ck = load_checkpoint(a.ckpt, "cpu")
    if model.cfg.variant != SLOTS:
        raise SystemExit(f"{a.ckpt}: variant {model.cfg.variant!r}; this export is for {SLOTS!r}")
    policy, pck, _ = load_policy(a.policy_ckpt)
    if policy.cfg.horizon < ROLL_STEPS:
        raise SystemExit("policy horizon shorter than the roll")

    rows = []
    for label, d in parse_sets(a.sets):
        rows += frame_rows(d, label, pick_episodes(d, a.episodes_per_set), frames)
    print(f"{len(rows)} rows: " + ", ".join(f"{r['set']}/{r['arrange']}/t{r['t']}" for r in rows))

    enc, roll, enc_path, roll_path = export_graphs(model, a.out_model_dir, a.wm_id, rows[0], a.k)
    se = ort.InferenceSession(enc_path)
    sr = ort.InferenceSession(roll_path)

    worst = {"z": 0.0, "read": 0.0, "z8": 0.0, "read8": 0.0, "pos_u": 0.0, "lab_path_u": 0.0}
    frame_tab, frame_idx = [], {}

    def fid(img: np.ndarray) -> int:
        key = hashlib.sha256(img.tobytes()).hexdigest()
        if key not in frame_idx:
            frame_idx[key] = len(frame_tab)
            frame_tab.append(b64(img))
        return frame_idx[key]

    out_rows, cand0_match = [], []
    for r in rows:
        scene = any_scene_from_dict(r["scene"])
        col = scene.objects[scene.target_idx].color_idx
        goal = None if scene.goal_kind == "obj" else H.goal_of(scene, CONSTANTS)
        f = enc_feeds(r)
        z_o, read_o = se.run(["z", "read"], f)
        with torch.no_grad():
            z_t, read_t = (v.numpy() for v in enc(*(torch.from_numpy(f[n]) for n in
                                                    ("obs_t", "obs_tm1", "proprio"))))
            z_lab = EV.encode_np(model, r["frame"][None], r["prev"][None], r["proprio"][None],
                                 "cpu", 1).numpy()
        worst["z"] = max(worst["z"], float(np.abs(z_o - z_t).max()))
        worst["read"] = max(worst["read"], float(np.abs(read_o - read_t).max()))
        worst["lab_path_u"] = max(worst["lab_path_u"], float(np.abs(z_t - z_lab).max()))

        x_t, chunks = lab_candidates(policy, r, a.k)
        acts = binarise(chunks, ROLL_STEPS)
        z8_o, read8_o = sr.run(["z8", "read8"], {"z": np.repeat(z_o, a.k, 0), "actions": acts})
        z8_1, read8_1 = sr.run(["z8", "read8"], {"z": z_o, "actions": acts[:1]})
        with torch.no_grad():
            z8_t, read8_t = (v.numpy() for v in roll(torch.from_numpy(np.repeat(z_t, a.k, 0)),
                                                     torch.from_numpy(acts)))
        worst["z8"] = max(worst["z8"], float(np.abs(z8_o - z8_t).max()),
                          float(np.abs(z8_1 - z8_t[:1]).max()))
        worst["read8"] = max(worst["read8"], float(np.abs(read8_o - read8_t).max()),
                             float(np.abs(read8_1 - read8_t[:1]).max()))
        # the lab's own forecast and choice (r9h_chooser's wm: path)
        pos_lab = np.asarray(H.wm_positions(model, r["frame"], r["prev"], r["proprio"],
                                            scene, chunks[:, :ROLL_STEPS], "cpu"))
        pos_ort = denorm(read8_o[:, H.read_columns(scene)])
        worst["pos_u"] = max(worst["pos_u"], float(np.abs(pos_ort - pos_lab).max()))
        scores, best = lab_choice(pos_lab, scene, CONSTANTS)
        scores_o, best_o = lab_choice(pos_ort, scene, CONSTANTS)
        if best_o != best:
            raise SystemExit(f"CHOICE PARITY FAIL on {r['episode_id']} t={r['t']}: "
                             f"ORT {best_o} vs lab {best}")
        # margin to the nearest rounding edge of the scores (how far the
        # rounded object distance is from flipping): diagnostic
        edge = min(abs((H.raw_dg(tuple(pp), scene, CONSTANTS)[0] / H.CAND_SIZE) % 1.0 - 0.5)
                   for pp in pos_lab)
        rec_acts = binarise(r["rec"][None], ROLL_STEPS)
        with torch.no_grad():
            zr_t, rr_t = (v.numpy() for v in roll(torch.from_numpy(z_t), torch.from_numpy(rec_acts)))
        rec_cmp = r["rec"].copy()
        cand0_match.append(float(np.abs(acts[0] - rec_acts[0]).max()))
        out_rows.append({
            "set": r["set"], "episode_id": r["episode_id"], "arrange": r["arrange"],
            "seed_path": r["seed_path"], "t": r["t"], "T": r["T"],
            "frame": fid(r["frame"]), "prev": fid(r["prev"]),
            "proprio": r["proprio"].tolist(), "instr": instr_ids(r["scene"]).tolist(),
            "scene": {"objects": [{"shape": o["shape"], "color_idx": o["color_idx"]}
                                  for o in r["scene"]["objects"]],
                      "tile_xa": r["scene"]["tile_xa"], "tile_xb": r["scene"]["tile_xb"],
                      "tile_colors": r["scene"]["tile_colors"], "ped_x": r["scene"]["ped_x"]},
            "target_color": int(col),
            "base_color": int(scene.objects[scene.base_idx].color_idx),
            "goal_kind": scene.goal_kind,
            "goal": None if goal is None else [float(goal[0]), float(goal[1])],
            "goals": [[float(v) for v in H.goal_at(tuple(pp), scene, CONSTANTS)]
                      for pp in pos_lab],
            "colors_in_scene": sorted(int(o["color_idx"]) for o in r["scene"]["objects"]),
            "z_b64": b64(z_t[0].astype(np.float32)), "read": read_t[0].tolist(),
            "k": a.k, "x_t_b64": b64(x_t.astype(np.float32)),
            "chunks_b64": b64(chunks.astype(np.float32)),
            "z8_b64": b64(z8_t.astype(np.float32)), "read8_b64": b64(read8_t.astype(np.float32)),
            "pos_lab": pos_lab.tolist(),
            "scores": [[float(s[0]), float(s[1])] for s in scores], "chosen": int(best),
            "score_edge_margin": float(edge),
            "rec_actions": rec_cmp.tolist(), "rec_read8": rr_t[0].tolist(),
            "rec_z8_b64": b64(zr_t[0].astype(np.float32)),
        })
    gate = {k: worst[k] for k in ("z", "read", "z8", "read8")}
    if max(gate.values()) >= PARITY_TOL or worst["pos_u"] >= POS_TOL_U \
            or worst["lab_path_u"] >= PARITY_TOL:
        raise SystemExit(f"PARITY FAIL: {worst}")
    print("onnx parity ok: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    print("candidate 0 (first 8 steps) vs the recorded executed actions, max |diff| per row: "
          + ", ".join(f"{v:.1e}" for v in cand0_match))
    print("chosen per row:", [r["chosen"] for r in out_rows],
          "min score edge margin:", min(r["score_edge_margin"] for r in out_rows))

    with open(os.path.join(a.out_fixtures_dir, "wm_io.json"), "w") as f:
        json.dump({"wm_id": a.wm_id, "k": a.k, "roll_steps": ROLL_STEPS,
                   "latent": SL.LATENT, "state_dim": STATE_DIM,
                   "frames_b64": frame_tab, "rows": out_rows}, f)

    ckp, pckp = os.path.abspath(a.ckpt), os.path.abspath(a.policy_ckpt)
    rel = lambda q: os.path.relpath(q, REPO) if q.startswith(REPO + os.sep) else q
    manifest = {
        "id": a.wm_id, "variant": model.cfg.variant,
        "encode_file": os.path.basename(enc_path), "roll_file": os.path.basename(roll_path),
        "latent": SL.LATENT, "state_dim": STATE_DIM, "n_colors": N_OBJ_COLORS,
        "layout": {"tok": SL.TOK, "n_ent": SL.N_ENT,
                   "presence_offset": SL.N_ENT * SL.TOK,
                   "colour_presence": [SL.N_ENT * SL.TOK + 1 + c for c in range(N_OBJ_COLORS)],
                   "ped_x": SL.LATENT - 1,
                   "read_slot": "colour c at [2c, 2c+1]", "read_eff": [STATE_OBJ, STATE_OBJ + 1,
                                                                    STATE_OBJ + 2]},
        "pos_scale": POS_SCALE, "pos_shift": -1.0,
        "roll_steps": ROLL_STEPS,
        "chooser": {"k": a.k, "cand_size": H.CAND_SIZE, "horizon": ROLL_STEPS,
                    "positions": ["obj_x", "obj_z", "eff_x", "eff_z", "base_x", "base_z"],
                    "dest_obj": DEST_OBJ,
                    "stack_goal": "(base_x, base_z + half_base + half_target) on the "
                                  "forecast base of each plan (R9 #44)"},
        "ckpt": {"path": rel(ckp), "sha256": sha256_file(a.ckpt), "step": ck.get("step"),
                 "seed": ck.get("seed")},
        "policy_ckpt": {"path": rel(pckp), "sha256": sha256_file(a.policy_ckpt),
                        "step": pck.get("step")},
        "accuracy": a.accuracy_note,
        "world_version": WORLD_VERSION, "constants_hash": CONSTANTS_HASH, "obs_px": OBS_PX,
        "torch": torch.__version__,
        "parity": {**{k: worst[k] for k in worst}, "tol": PARITY_TOL, "pos_tol_u": POS_TOL_U,
                   "rows": len(out_rows), "choice_agrees": True},
    }
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    sizes = {os.path.basename(q): os.path.getsize(q) for q in (enc_path, roll_path)}
    print(f"exported {a.wm_id} -> {a.out_model_dir} {sizes}")


if __name__ == "__main__":
    main()
