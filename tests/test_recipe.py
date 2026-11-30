"""The recipe (recipe/): the training commands its scripts run are the ones
the shipped checkpoints recorded, every command it runs fits its program's
flags, and read.py's tables on small synthetic outputs."""

import importlib.util
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = ("1_teacher_data.sh", "2_policy_stage1.sh", "3_policy_stage2.sh",
           "4_language.sh", "5_predictor.sh", "6_evaluate.sh")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name,
                                                  os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RD = _load("recipe_read", "recipe/read.py")


def _commands(script, **env):
    r = subprocess.run(["bash", os.path.join(ROOT, "recipe", script)],
                       env={**os.environ, "DRY": "1", "ROOT": "R",
                            "DEV": "DEV", **env},
                       capture_output=True, text=True, check=True)
    return [ln.split() for ln in r.stdout.splitlines()]


@pytest.fixture(scope="module")
def commands():
    return {s: _commands(s) for s in SCRIPTS}


# The shipped runs used other directory names for the same collections.
NAMES = {"runs/r9t/corpus_f5": "place", "runs/r8p4/corpus_f5rec": "near_miss",
         "runs/r9t/set_onped": "ped_start", "runs/r9t/set_top": "unstack",
         "runs/r9t/lang/corpus_f5x2": "language/two",
         "runs/r9t/lang/nt_f5": "language/never",
         "runs/r9t/lang/nt_f5rec": "language/never_near",
         "runs/r9t/lang/nt_f5x2": "language/never_two",
         "runs/r9t/lang/stack_x2": "language/stack_two",
         "runs/r9t/lang/dev_f5": "language/dev",
         "runs/r9t/lang/dev_f5x2": "language/dev_two",
         "runs/r9t/lang/dev_stack": "language/dev_stack",
         "runs/r9t/lang/dev_stack_x2": "language/dev_stack_two",
         "runs/r9t/wm/src/cov": "predictor/bursts",
         "runs/r9t/wm/src/play_a": "predictor/play",
         "runs/r9t/wm/src/play_b": "predictor/play_after_teacher",
         "runs/r9t/wm/src/stack_pol": "predictor/policy_stack",
         "runs/r9t/wm/src/stack_pol_shake": "predictor/policy_stack_shake",
         **{f"runs/r9t/set_stack{x}": f"stack{x}"
            for x in ("", "_parked", "_wall", "_onped")},
         **{f"runs/r9t/tko_s{k}": f"takeover_s{k}" for k in (0, 1, 2)},
         **{f"runs/r9t/rtk_s{k}": f"takeover_near_s{k}" for k in (0, 1, 2)},
         **{f"runs/r9t/wm/src/{k}_calm": f"predictor/carry_{k}"
            for k in ("wall", "top", "under", "occupied")},
         **{f"runs/r9t/wm/src/play_arr_{k}": f"predictor/play_{k}"
            for k in ("wall", "top", "under", "occupied")}}


def _recorded(sets):
    """A recorded comma list of collections in the recipe's names."""
    out = []
    for part in sets.split(","):
        pre, d = part.split(":") if ":" in part else (None, part)
        d, at = (d.split("@") + [None])[:2]
        out.append((f"{pre}:" if pre else "") + "R/data/" + NAMES[d]
                   + (f"@{at}" if at else ""))
    return ",".join(out)


def _flags(cmd):
    return dict(zip(cmd[0::2], cmd[1::2]))


def _the(cmds, *tokens):
    hit = [c for c in cmds if all(t in c for t in tokens)]
    assert len(hit) == 1, (tokens, len(hit))
    return _flags(hit[0][hit[0].index("-m") + 2:])


def test_stage2_is_the_shipped_policys_recorded_command(commands):
    """argv of runs/r9u/pol/stk100_s0/train/ckpt_100000.pt."""
    sets = ("instr:runs/r8p4/corpus_f5rec,instr:runs/r9t/tko_s0,"
            "instr:runs/r9t/rtk_s0,instr:runs/r9t/set_onped,"
            "instr:runs/r9t/set_stack,instr:runs/r9t/set_stack_parked,"
            "instr:runs/r9t/set_stack_wall,instr:runs/r9t/set_stack_onped,"
            "instr:runs/r9t/set_top")
    got = _the(commands["3_policy_stage2.sh"], "R/policy/stage2_s0")
    assert got == {
        "--demos": _recorded("instr:runs/r9t/corpus_f5"),
        "--train-only-demos": _recorded(sets),
        "--init-ckpt": "R/policy/stage1_s0/ckpt_274000.pt",
        "--steps": "100000", "--batch": "64", "--seed": "0", "--lr": "5e-5",
        "--device": "DEV", "--out": "R/policy/stage2_s0", "--dev-suite":
        "suites/suite_f5_dev_small_v1.json", "--val-episodes": "20",
        "--warmup": "500", "--horizon": "16", "--cotrain-ground": "16"}
    # the checkpoint the shipped run started from can be named instead
    init = _the(_commands("3_policy_stage2.sh", STAGE1="x/base_s%s_grown.pt",
                          SEEDS="0"), "toy_wm.train.train")["--init-ckpt"]
    assert init == "x/base_s0_grown.pt"


def test_stage1_is_the_recorded_command(commands):
    """argv of runs/r9t/init/base_s0_grown.pt (runs/r8p4/wide/base_s0)."""
    got = _the(commands["2_policy_stage1.sh"], "R/policy/stage1_s0")
    assert got == {
        "--demos": "instr:R/data/place", "--train-only-demos":
        "instr:R/data/near_miss", "--steps": "274000", "--batch": "64",
        "--seed": "0", "--lr": "1e-4", "--device": "DEV", "--out":
        "R/policy/stage1_s0", "--dev-suite":
        "suites/suite_f5_dev_small_v1.json", "--val-episodes": "20",
        "--warmup": "500", "--horizon": "16", "--cotrain-ground": "16"}


def test_language_is_the_recorded_command(commands):
    """args of runs/r9t/lang_s2/ckpt.pt."""
    corpus = ("runs/r9t/corpus_f5,runs/r8p4/corpus_f5rec,"
              "runs/r9t/lang/corpus_f5x2,runs/r9t/lang/nt_f5,"
              "runs/r9t/lang/nt_f5rec,runs/r9t/lang/nt_f5x2,"
              "runs/r9t/tko_s0,runs/r9t/rtk_s0,runs/r9t/tko_s1,"
              "runs/r9t/rtk_s1,runs/r9t/tko_s2,runs/r9t/rtk_s2,"
              "runs/r9t/set_stack,runs/r9t/set_stack_parked,"
              "runs/r9t/set_stack_wall,runs/r9t/set_stack_onped,"
              "runs/r9t/lang/stack_x2")
    dev = ("runs/r9t/lang/dev_f5,runs/r9t/lang/dev_f5x2,"
           "runs/r9t/lang/dev_stack,runs/r9t/lang/dev_stack_x2")
    got = _the(commands["4_language.sh"], "R/language/s2")
    want = {"corpus": _recorded(corpus), "eval_corpus": _recorded(dev),
            "steps": 40000, "batch": 64, "lr": 0.0005, "seed": 2,
            "device": "DEV", "out": "R/language/s2", "mix":
            "grounding:0.35,done:0.3,question:0.15,whatnow:0.2",
            "done_pos_frac": 0.5, "done_near_weight": 4.0,
            "done_near_band": 2.0, "done_contact_weight": 8.0,
            "grounding_two_permille": 500, "whatnow_none_permille": 30,
            "whatnow_x2_permille": 500, "whatnow_x2_own_permille": 750,
            "whatnow_s1_two_permille": 500, "whatnow_stack_permille": 250,
            "whatnow_stack_two_permille": 300, "done_stack_permille": 200,
            "grounding_stack_permille": 250,
            "grounding_refusal_permille": 250, "question_new_permille": 300,
            "question_stacked_permille": 250, "eval_every": 2000,
            "eval_samples": 1024, "perception_warmup_steps": 0,
            "num_workers": 8, "load_workers": 8, "amp": "bf16"}
    assert set(got) == {"--" + k.replace("_", "-") for k in want}
    for k, v in want.items():
        g = got["--" + k.replace("_", "-")]
        assert (float(g) == v) if isinstance(v, (int, float)) else g == v, k


def test_predictor_is_the_recorded_command(commands):
    """argv of runs/r9t/wm/slots_s0/ckpt.pt (its --variant flag is gone)."""
    demos = ("runs/r9t/corpus_f5@1000,runs/r9t/wm/src/cov@750,"
             "runs/r8p4/corpus_f5rec,runs/r9t/tko_s0,runs/r9t/rtk_s0,"
             "runs/r9t/wm/src/play_a,runs/r9t/wm/src/play_b,"
             "runs/r9t/wm/src/wall_calm,runs/r9t/wm/src/top_calm,"
             "runs/r9t/wm/src/under_calm,runs/r9t/wm/src/occupied_calm,"
             "runs/r9t/wm/src/play_arr_wall,runs/r9t/wm/src/play_arr_top,"
             "runs/r9t/wm/src/play_arr_under,"
             "runs/r9t/wm/src/play_arr_occupied,runs/r9t/set_stack@800,"
             "runs/r9t/set_stack_parked,runs/r9t/set_stack_wall,"
             "runs/r9t/set_stack_onped,runs/r9t/wm/src/stack_pol,"
             "runs/r9t/wm/src/stack_pol_shake")
    got = _the(commands["5_predictor.sh"], "R/predictor/s0")
    assert got == {
        "--demos": _recorded(demos), "--steps": "120000", "--batch": "64",
        "--seed": "0", "--lr": "1e-4", "--warmup": "500", "--device": "DEV",
        "--compile": "reduce-overhead", "--tf32": "on", "--out":
        "R/predictor/s0", "--log-every": "2000"}


def test_every_collection_a_training_reads_is_collected(commands):
    made, read = set(), set()
    for s in SCRIPTS:
        for c in commands[s]:
            if "toy_wm.data.collect" in c:
                made.add(_flags(c[c.index("-m") + 2:])["--out"])
            for x in c:
                for part in re.split("[,]", x):
                    d = part.split(":")[-1].split("@")[0]
                    if d.startswith("R/data/"):
                        read.add(d)
    assert read <= made, read - made


def test_commands_fit_their_programs(commands):
    specs = {}
    for s in SCRIPTS:
        for c in commands[s]:
            assert c[:3] == ["uv", "run", "python"]
            n = 5 if c[3] == "-m" else 4
            prog = tuple(c[3:n])
            if prog not in specs:
                h = subprocess.run([sys.executable, *prog, "--help"], cwd=ROOT,
                                   capture_output=True, text=True, check=True,
                                   env={**os.environ, "PYTHONPATH": ROOT})
                usage = h.stdout.split("\n\n")[0]
                bare = usage
                while re.search(r"\[[^\[\]]*\]", bare):
                    bare = re.sub(r"\[[^\[\]]*\]", " ", bare)
                specs[prog] = (
                    set(re.findall(r"--[a-z0-9-]+", h.stdout)),
                    set(re.findall(r"--[a-z0-9-]+", bare)) - {"--help"},
                    dict(re.findall(r"(--[a-z0-9-]+)\s+\{([^}]*)\}", usage)))
            known, required, choices = specs[prog]
            args = c[n:]
            flags = _flags(args)
            assert len(args) % 2 == 0 and set(flags) <= known, c
            assert required <= set(flags), (prog, required - set(flags))
            for f, ch in choices.items():
                if f in flags:
                    assert flags[f] in [x.strip() for x in ch.split(",")], c


# ------------------------------------------------------------------ read.py

def test_mcnemar_and_pairing():
    assert RD.mcnemar_exact(0, 0) == RD.mcnemar_exact(5, 5) == 1.0
    assert abs(RD.mcnemar_exact(0, 10) - 2 / 1024) < 1e-12
    assert abs(RD.mcnemar_exact(8, 2) - 0.109375) < 1e-12

    def rows(succ):
        return [{"scene_id": i, "scene_hash": f"h{i}", "success": v}
                for i, v in enumerate(succ)]
    x = RD.pair(rows([1, 1, 0, 0]), rows([1, 0, 1, 0]), "x")
    assert (x["n"], x["gained"], x["lost"], x["points"]) == (4, 1, 1, 0.0)
    y = RD.pool([x, RD.pair(rows([1, 1]), rows([0, 1]), "y")])
    assert (y["n"], y["gained"], y["lost"]) == (6, 2, 1)
    with pytest.raises(SystemExit, match="MISMATCH"):
        RD.pair(rows([1, 1]), rows([1]), "z")


def _census(d, succ, heldout):
    os.makedirs(d)
    rows = [{"scene_id": f"s{i}", "scene_hash": f"h{i}", "success": bool(v),
             "heldout": i < heldout} for i, v in enumerate(succ)]
    with open(os.path.join(d, "index.json"), "w") as f:
        json.dump({"truth": {"rows": rows}}, f)


def test_read_policy_and_switch(tmp_path):
    root = str(tmp_path)
    for s in RD.SEEDS:
        for c in RD.CENSUSES:
            _census(f"{root}/census/s{s}/{c}", [1] * 6 + [0] * 2, 3)
        for st in RD.SWITCH_SETS:
            for arm, k in (("k1", 5), ("wm", 7), ("sim", 8)):
                _census(f"{root}/eval/switch/s{s}/{st}_{arm}",
                        [1] * k + [0] * (8 - k), 0)
    r = RD.read_policy(root)
    assert r["heldout"]["pooled"] == {"solved": 18, "scenes": 24}
    assert r["heldout, trained"]["per_seed"][0] == {"solved": 3, "scenes": 5}
    assert r["heldout, never demonstrated"]["pooled"] == {"solved": 9,
                                                          "scenes": 9}
    w = RD.read_switch(root)["top"]["pooled"]
    assert (w["wm vs k1"]["gained"], w["wm vs k1"]["lost"]) == (6, 0)
    assert w["wm vs sim"]["lost"] == 3
    os.remove(f"{root}/census/s1/stack/index.json")
    with pytest.raises(SystemExit, match="MISSING"):
        RD.read_policy(root)


def test_read_system(tmp_path):
    root = str(tmp_path)
    for c in ("heldout", "nearmiss", "stack"):
        _census(f"{root}/census/s0/{c}", [1, 1, 0, 0], 0)
    for refs in ("train", "heldout_refs"):
        for su in RD.SYSTEM_SUITES:
            for s in RD.SEEDS:
                d = f"{root}/eval/system/{refs}_l{s}_{su}"
                os.makedirs(d)
                rows = [{"scene_id": f"s{i}", "success": i != 1,
                         "false_done": i == 1, "missed_done": False,
                         "wrong_pair": False} for i in range(3)]
                rows.append({"scene_id": "s3", "skipped": True})
                with open(f"{d}/system.json", "w") as f:
                    json.dump({"rows": rows}, f)
    r = RD.read_system(root, 0)
    assert len(r) == 7
    x = r["f5_heldout, trained phrasings"]
    assert x["pooled"]["solved"] == 6 and x["pooled"]["false_done"] == 3
    assert (x["vs_ids"]["gained"], x["vs_ids"]["lost"]) == (3, 3)
    assert r["f5x2_heldout, trained phrasings"]["vs_ids"] is None


def test_predictor_counts():
    z = {"shake_excluded": np.array([0, 0, 0, 1], bool),
         "h": np.array([8, 8, 16, 8]), "moved": np.array([1, 0, 1, 1], bool),
         "err": np.array([1.9, 1.1, 0.0, 0.0]),
         "set_id": np.array([0, 1, 0, 0]),
         "kread_err": np.array([0.5, 1.5, 1.0]),
         "kread_set_id": np.array([0, 0, 1]),
         "set_names": np.array(["pol", "arr"])}
    r = RD.predictor_counts(z)
    assert r["pooled"] == {"current frame": {"solved": 2, "scenes": 3},
                           "moved": {"solved": 1, "scenes": 1},
                           "still": {"solved": 0, "scenes": 1}}
    assert r["arr"]["current frame"] == {"solved": 1, "scenes": 1}
    assert r["arr"]["moved"]["scenes"] == 0


def test_malformed_done_answers_are_wrong():
    b = {"n": 16, "acc": 0.0, "false_yes": 0, "false_no": 0}
    assert RD._done(b) == {"solved": 0, "scenes": 16}
    b = {"n": 8000, "acc": 0.9921, "false_yes": 48, "false_no": 15}
    assert RD._done(b)["solved"] == 8000 - 48 - 15
