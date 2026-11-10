"""The R0 gate (design §10). Runs G1-G5, G7 automated, renders G6
artifacts, writes research/artifacts/r0_gate.json with eyes_pass PENDING
(finalized by hand after the human/agent video read)."""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

from toy_wm.data.rollout import max_idle_run, replay_obs
from toy_wm.data.schema import read_episode
from toy_wm.eval.evaluate import evaluate_suite
from toy_wm.util import dep_versions, git_sha
from toy_wm.video.render import contact_sheet, render_episode_video
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.scenes import build_suite, scene_from_dict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh_collect(mode_args: list, out: str) -> None:
    cmd = [sys.executable, "-m", "toy_wm.data.collect"] + mode_args + ["--out", out]
    subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True)


def episode_hashes(run_dir: str) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*.npz"))):
        _, meta = read_episode(p)
        out[meta["seed_path"]] = meta["content_hash"]
    return out


def g1_collect_determinism(work: str) -> dict:
    args = ["--mode", "demos", "--episodes", "30", "--seed-namespace",
            "r0gate_demos", "--bands", "A,B,C", "--policy", "teacher:push_v1",
            "--action-noise", "0.0"]
    a_dir, b_dir = os.path.join(work, "collect_a"), os.path.join(work, "collect_b")
    sh_collect(args, a_dir)
    sh_collect(args, b_dir)
    ha, hb = episode_hashes(a_dir), episode_hashes(b_dir)
    match = sum(1 for k in ha if hb.get(k) == ha[k])
    return {"pass": match == 30 and len(ha) == 30 and len(hb) == 30,
            "matching": match, "n": len(ha)}


def g2_replay_determinism(work: str) -> dict:
    paths = sorted(glob.glob(os.path.join(work, "collect_a", "*.npz")))[:10]
    ok = 0
    for p in paths:
        arrays, meta = read_episode(p)
        scene = scene_from_dict(meta["scene"])
        obs2 = replay_obs(scene, arrays["actions"], CONSTANTS)
        if obs2.shape == arrays["obs"].shape and np.array_equal(obs2, arrays["obs"]):
            ok += 1
    return {"pass": ok == len(paths) and len(paths) == 10, "byte_identical": ok,
            "n": len(paths)}


def g3_suite_stability() -> dict:
    results = {}
    ok = True
    for name, per_band in (("dev_v1", 8), ("r1_heldout_v1", 12)):
        with open(os.path.join(REPO, "suites", f"suite_{name}.json")) as f:
            committed = json.load(f)
        rebuilt = build_suite(name, per_band, CONSTANTS)
        same = rebuilt["suite_hash"] == committed["suite_hash"]
        results[name] = {"committed": committed["suite_hash"][:16],
                         "rebuilt": rebuilt["suite_hash"][:16], "match": same}
        ok = ok and same
    return {"pass": ok, **results}


def g4_teacher_truth(artifacts: str) -> dict:
    results = {}
    ok = True
    bars = {"dev_v1": 23, "r1_heldout_v1": 35}
    for name, bar in bars.items():
        table = evaluate_suite(os.path.join(REPO, "suites", f"suite_{name}.json"),
                               "teacher:push_v1", "", "ddpm100", "")
        out = os.path.join(artifacts, f"truth_{name}_push_v1.json")
        with open(out, "w") as f:
            json.dump(table, f, indent=1)
        s = table["aggregate"]["overall"]["successes"]
        n = table["aggregate"]["overall"]["n"]
        results[name] = {"successes": s, "n": n, "bar": bar,
                         "per_band": table["aggregate"]["per_band"],
                         "failures": [r["scene_id"] for r in table["rows"]
                                      if not r["success"]]}
        ok = ok and s >= bar
    return {"pass": ok, **results}


def g5_idle_lint(work: str) -> dict:
    worst = 0
    n = 0
    for p in sorted(glob.glob(os.path.join(work, "collect_a", "*.npz"))):
        arrays, _ = read_episode(p)
        worst = max(worst, max_idle_run(arrays["actions"]))
        n += 1
    return {"pass": worst < 5, "worst_idle_run": worst, "episodes": n}


def g6_render(work: str) -> dict:
    # teacher episodes over both suites (with obs), then stratified pick of 20
    for name in ("dev_v1", "r1_heldout_v1"):
        sh_collect(["--mode", "suite", "--suite",
                    os.path.join(REPO, "suites", f"suite_{name}.json"),
                    "--policy", "teacher:push_v1", "--action-noise", "0.0"],
                   os.path.join(work, f"suite_{name}_teacher"))
    sh_collect(["--mode", "demos", "--episodes", "20", "--seed-namespace",
                "r0gate_random", "--bands", "A,B,C", "--policy", "random_v1",
                "--action-noise", "0.0"],
               os.path.join(work, "random"))

    teacher_paths = []
    for name in ("dev_v1", "r1_heldout_v1"):
        teacher_paths += sorted(glob.glob(
            os.path.join(work, f"suite_{name}_teacher", "*.npz")))
    metas = []
    for p in teacher_paths:
        _, m = read_episode(p)
        metas.append((p, m))
    fails = [p for p, m in metas if not m["success"]]
    by_band = {}
    for p, m in metas:
        if m["success"]:
            by_band.setdefault(m["band"], []).append(p)
    chosen = list(fails)
    band_keys = sorted(by_band)
    i = 0
    while len(chosen) < 20 and any(by_band.values()):
        b = band_keys[i % len(band_keys)]
        if by_band[b]:
            chosen.append(by_band[b].pop(0))
        i += 1
    random_paths = sorted(glob.glob(os.path.join(work, "random", "*.npz")))[:20]

    vid_dir = os.path.join(work, "videos")
    os.makedirs(vid_dir, exist_ok=True)
    for group, paths in (("teacher", chosen), ("random", random_paths)):
        for p in paths:
            render_episode_video(p, os.path.join(
                vid_dir, f"{group}_{os.path.basename(p).replace('.npz', '.mp4')}"))
        for k in range(0, len(paths), 5):
            contact_sheet(paths[k:k + 5],
                          os.path.join(vid_dir, f"sheet_{group}_{k // 5}.png"), 10)
    return {"pass": None, "note": "eyes-pass pending", "videos_dir": vid_dir,
            "teacher_videos": len(chosen), "random_videos": len(random_paths),
            "teacher_failures_included": len(fails)}


def g7_tests() -> dict:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest"], cwd=REPO,
                       capture_output=True, text=True)
    dt = time.time() - t0
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return {"pass": r.returncode == 0 and dt < 60.0,
            "seconds": round(dt, 1), "summary": tail}


def main():
    p = argparse.ArgumentParser(description="run the R0 gate")
    p.add_argument("--workdir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    artifacts = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(artifacts, exist_ok=True)

    record = {
        "date": time.strftime("%Y-%m-%d"),
        "code_git_sha": git_sha(REPO),
        "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH,
        "versions": dep_versions(),
    }
    for name, fn, args in (
        ("G1_collect_determinism", g1_collect_determinism, (a.workdir,)),
        ("G2_replay_determinism", g2_replay_determinism, (a.workdir,)),
        ("G3_suite_stability", g3_suite_stability, ()),
        ("G4_teacher_truth", g4_teacher_truth, (artifacts,)),
        ("G5_idle_lint", g5_idle_lint, (a.workdir,)),
        ("G6_videos", g6_render, (a.workdir,)),
        ("G7_tests", g7_tests, ()),
    ):
        t0 = time.time()
        record[name] = fn(*args)
        record[name]["wall_s"] = round(time.time() - t0, 1)
        print(f"{name}: {record[name].get('pass')} "
              f"({record[name]['wall_s']}s)", flush=True)

    record["G6_videos"]["eyes_pass"] = "PENDING"
    auto = [k for k in record if k.startswith("G") and k != "G6_videos"]
    record["automated_pass"] = all(record[k]["pass"] for k in auto)
    with open(a.out, "w") as f:
        json.dump(record, f, indent=1)
    print(f"\nautomated_pass={record['automated_pass']} -> {a.out}")
    print("G6 eyes-pass PENDING: inspect", record["G6_videos"]["videos_dir"])


if __name__ == "__main__":
    main()
