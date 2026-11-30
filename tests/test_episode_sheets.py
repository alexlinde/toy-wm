import importlib.util
import json
import os
import random

import numpy as np

from toy_wm.world.raster import OBS_PX

_s = importlib.util.spec_from_file_location(
    "episode_sheets", os.path.join(os.path.dirname(__file__), "..", "scripts",
                              "episode_sheets.py"))
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)


def mk(n, fail_every, bands="ABC"):
    return [{"scene_id": f"s{i}", "band": bands[i % len(bands)],
             "success": i % fail_every != 0, "scene_hash": f"h{i}"}
            for i in range(n)]


def test_sample_strat_and_failures():
    rows = mk(60, 3)  # 20 failures
    sel = S.select_sample(rows, 20, random.Random(0))
    assert len(sel) == 20 and len({r["scene_id"] for r in sel}) == 20
    nf = sum(not r["success"] for r in sel)
    assert nf == 15
    assert {r["band"] for r in sel} == set("ABC")
    again = S.select_sample(rows, 20, random.Random(0))
    assert [r["scene_id"] for r in sel] == [r["scene_id"] for r in again]
    other = S.select_sample(rows, 20, random.Random(1))
    assert [r["scene_id"] for r in sel] != [r["scene_id"] for r in other]


def test_sample_short_supply():
    rows = mk(10, 5)  # 2 failures
    sel = S.select_sample(rows, 20, random.Random(0))
    assert len(sel) == 10
    assert sum(not r["success"] for r in sel) == 2


def test_flips_split_and_fill():
    arm = [{"scene_id": f"s{i}", "band": "A", "success": i < 10}
           for i in range(20)]
    ref = [{"scene_id": f"s{i}", "band": "A", "success": 5 <= i < 15}
           for i in range(20)]
    # gains: 0-4 (5), losses: 10-14 (5)
    f = S.select_flips(arm, ref, 6, random.Random(0), set())
    assert [t for _, t in f].count("FLIP arm+/ref-") == 3
    assert len(f) == 6
    f = S.select_flips(arm, ref, 20, random.Random(0), set())
    assert len(f) == 10
    ref2 = [dict(r, success=(i >= 3 and i < 10)) for i, r in enumerate(arm)]
    f = S.select_flips(arm, ref2, 6, random.Random(0), set())
    assert [t for _, t in f].count("FLIP arm+/ref-") == 3
    f = S.select_flips(arm, ref2, 20, random.Random(0), set())
    assert len(f) == 3 and all(t == "FLIP arm+/ref-" for _, t in f)


def test_flips_no_ref():
    rows = mk(30, 2)
    f = S.select_flips(rows, None, 5, random.Random(0), {"s0"})
    assert len(f) == 5 and all(not r["success"] and r["scene_id"] != "s0"
                               for r, _ in f)


def test_integration(tmp_path, monkeypatch):
    def mkdir(name, succ):
        d = tmp_path / name
        d.mkdir()
        eps, rows = [], []
        for i in range(3):
            h = f"h{i}"
            np.savez(d / f"e{i}.npz",
                     obs=np.random.randint(0, 255, (8, OBS_PX, OBS_PX, 3), np.uint8))
            eps.append({"episode_id": f"e{i}", "scene_hash": h})
            rows.append({"scene_id": f"s{i}", "scene_hash": h, "band": "A",
                         "success": succ[i], "termination": "x",
                         "t_success": 5 if succ[i] else None, "T": 7,
                         "final_dist": 1.0})
        (d / "index.json").write_text(json.dumps(
            {"episodes": eps, "truth": {"rows": rows}}))
        return str(d)
    arm = mkdir("arm", [True, False, True])
    ref = mkdir("ref", [False, True, True])
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "x", "--arm-dir", arm, "--ref-dir", ref, "--out", str(out),
        "--mp4", "1"])
    S.main()
    assert (out / "sample_00.png").exists() and (out / "flip_00.png").exists()
    sel = json.loads((out / "selection.json").read_text())
    assert len(sel["flip"]) == 2 and len(sel["sample"]) == 3
    assert (out / "ep_00.mp4").exists()
