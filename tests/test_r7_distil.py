"""R7 Phase-3a distil driver: command construction, quota/shortfall logic,
resume/partial rules. Stubs only (no collection, no training)."""

import argparse
import importlib.util
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "r7_distil", os.path.join(ROOT, "scripts", "r7_distil.py"))
drv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drv)


def _args(tmp, **kw):
    argv = ["--mode", "distil", "--policy", "rl:rl.pt",
            "--quota-mode", "exact", "--init-ckpt", "base.pt",
            "--families", "f1", "--successes-per-family", "4",
            "--max-episodes-per-family", "12", "--init-batch-episodes", "5",
            "--overshoot-guard", "1.0", "--on-shortfall", "train",
            "--bands", "A,B,C", "--demo-corpora", "0:d0,instr:d4",
            "--steps", "20000", "--lr", "5e-5", "--lr-schedule", "cosine",
            "--warmup", "500", "--batch", "64", "--horizon", "16",
            "--trunk", "ssm_aux", "--seed", "1", "--val-episodes", "20",
            "--dev-suite", "dev.json", "--device", "cuda:0",
            "--python", "python3", "--out", str(tmp)]
    a = drv.build_parser().parse_args(argv)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


@pytest.mark.parametrize("fam,task,bands,extra", [
    ("f1", "push", "A,B,C", []), ("f2", "push2", "A,B,C", []),
    ("f3", "pick", "A,B,C", []), ("tf1", "tf1", "T", []),
    ("tf2", "tf2", "T", []),
    ("f4", "commanded", None, ["--marker", "1"])])
def test_collect_cmd(tmp_path, fam, task, bands, extra):
    a = _args(tmp_path)
    ns = drv.batch_namespace("rl7dist", fam, 1, 1, 0)
    c = drv.collect_cmd(a, fam, 7, ns, "out")
    g = lambda k: c[c.index(k) + 1]  # noqa: E731
    assert g("--task") == task and g("--policy") == "rl:rl.pt"
    assert g("--sampler") == "ddim10" and g("--device") == "cuda:0"
    assert g("--seed-namespace") == "rl7dist/%s/s1/r1/b0" % fam
    assert c[-len(extra):] == extra if extra else "--marker" not in c
    if bands:
        assert g("--bands") == bands
    else:   # F4: the 5 trained cells
        assert len(g("--bands").split(",")) == 5
        assert all(b.startswith("o") for b in g("--bands").split(","))


def test_train_cmd(tmp_path):
    a = _args(tmp_path)
    c = drv.train_cmd(a, [("instr", "k/f4/b0"), (0, "k/f1/b0")], "t")
    g = lambda k: c[c.index(k) + 1]  # noqa: E731
    assert g("--init-ckpt") == "base.pt" and g("--trunk") == "ssm_aux"
    assert g("--lr-schedule") == "cosine" and g("--lr") == "5e-05"
    assert g("--steps") == "20000" and g("--warmup") == "500"
    assert g("--demos") == "0:d0,instr:d4"
    assert g("--train-only-demos") == "instr:k/f4/b0,0:k/f1/b0"
    assert "rl.pt" not in c


def test_namespace_disjoint():
    drv.check_namespace("rl7dist/f1/s0/r1/b0", "distil")
    drv.check_namespace("rl7boot/tf1/s0/r1/b0", "footholds")
    for bad in ("suite/x", "demos/x", "rl7boot/f1/s0/r1/b0",
                "rl6sft/f1/s0/r1/b0"):
        with pytest.raises(ValueError):
            drv.check_namespace(bad, "distil")
    with pytest.raises(ValueError):
        drv.check_namespace("rl7dist/tf1/s0/r1/b0", "footholds")


def test_batch_namespace_disjoint_and_roots():
    seen = set()
    for fam in ("f1", "f2", "f3"):
        for r in range(1, 6):
            for b in range(4):
                ns = drv.batch_namespace("rl7dist", fam, 0, r, b)
                drv.check_namespace(ns, "distil")
                assert ns.startswith(f"rl7dist/{fam}/s0/r{r}/")
                assert ns not in seen
                seen.add(ns)
    assert drv.batch_namespace("rl7dist", "f1", 0, 1, 0) != \
        drv.batch_namespace("rl7dist", "f1", 1, 1, 0)
    assert drv.MODE_ROOT == {"distil": "rl7dist", "footholds": "rl7boot"}
    assert set(drv.MODE_ROOT.values()) <= set(drv.NS_ROOTS)
    assert drv.FAMILIES["f4"][1] == "instr"


def test_family_bands_and_extra_args():
    assert drv.family_bands("f1", "A,B,C") == "A,B,C"
    assert drv.family_bands("f4", "A,B,C") == \
        "o0_tile_a,o0_tile_b,o0_ped,o1_tile_a,o1_ped"   # never o1_tile_b
    assert drv.family_bands("tf2", "A,B,C") == "T"
    assert drv.family_extra_args("f4") == ["--marker", "1"]
    assert drv.family_extra_args("f1") == []
    with pytest.raises(ValueError):
        drv.family_bands("f9", "A")


def test_collect_cli_f4_marker_and_tf_scenes(tmp_path, monkeypatch):
    """The driver's F4 command runs through collect.py: marker-rendered
    Task4Spec scenes on the trained cells (episode i -> cell i % 5); the
    TF demos-mode task builds the registry's scene6 form."""
    import toy_wm.data.collect as col
    from toy_wm.world.families import RL_CELLS4
    seen = []

    def stub(scene, policy_name, action_noise, out_dir, record, device,
             perturb, takeover, shake):
        from types import SimpleNamespace
        seen.append(scene)
        r = SimpleNamespace(success=False, termination="t", T=1,
                            t_success=-1, initial_dist=1.0, final_dist=1.0,
                            progress=0.0, margin=0.0, t_stage1=-1)
        return f"e{len(seen)}", col.scene_hash_of(scene), r
    monkeypatch.setattr(col, "collect_scene", stub)
    bands = drv.family_bands("f4", "A,B,C").split(",")
    col.run_collection("demos", "", 6, "rl7dist/f4/s0/r1/b0", bands,
                       "x", 0.0, str(tmp_path / "f4"), "", "commanded", 1,
                       "ddim10", "", None, None,
                       None)
    assert all(sc.marker for sc in seen)
    assert [(sc.obj_slot, sc.goal_slot) for sc in seen] == \
        list(RL_CELLS4) + [RL_CELLS4[0]]
    seen.clear()
    col.run_collection("demos", "", 2, "rl7boot/tf2/s0/r1/b0", ["T"], "x",
                       0.0, str(tmp_path / "tf"), "", "tf2", 0, "ddim10", "", None, None,
                       None)
    assert [sc.tf_kind for sc in seen] == ["tf2", "tf2"]
    assert seen[0].seed_path == "rl7boot/tf2/s0/r1/b0/T/0"


def test_parse_families():
    assert drv.parse_families("f1,tf2") == ["f1", "tf2"]
    for bad in ("f1,f9", "f1,f1"):
        with pytest.raises(ValueError):
            drv.parse_families(bad)


# (kept, episodes, quota, cap, init, guard) -> next batch size
@pytest.mark.parametrize("args,want", [
    ((0, 0, 200, 600, 300, 1.0), 300),    # first batch
    ((0, 0, 200, 100, 300, 1.0), 100),    # first batch clipped to cap
    ((150, 300, 200, 600, 300, 1.0), 100),  # rate .5, need 50 -> 100
    ((150, 300, 200, 600, 300, 1.5), 150),
    ((10, 300, 200, 320, 300, 1.0), 20),  # clipped to remaining cap
    ((200, 300, 200, 600, 300, 1.0), 0),  # quota met
    ((5, 600, 200, 600, 300, 1.0), 0),    # cap hit
])
def test_next_batch_size(args, want):
    assert drv.next_batch_size(*args) == want


def test_zero_rate_family_bounded():
    n = drv.next_batch_size(0, 50, 200, 600, 50, 1.0)
    assert 1 <= n <= 550


def test_status_matrix():
    ok = drv.family_status(230, 200, 400, 600)
    assert ok["status"] == "met" and ok["kept"] == 200 \
        and ok["shortfall"] == 0 and not ok["cap_hit"]
    sh = drv.family_status(37, 200, 600, 600)
    assert sh["status"] == "SHORTFALL" and sh["shortfall"] == 163 \
        and sh["cap_hit"]


def test_select_kept_truncates():
    b = [[1, 2, 3], [4, 5, 6], [7, 8]]
    assert drv.select_kept(b, 5) == [[1, 2, 3], [4, 5], []]
    assert drv.select_kept(b, 100) == b


# ---- driver with stubs ----------------------------------------------------

def _stub(monkeypatch, rates, exploit_every=0):
    """Stub collect: family -> success rate per 10 episodes. Writes
    index.json + fake npz files; records commands."""
    calls = []

    def run_cmd(cmd, logpath, log):
        calls.append(cmd)
        g = lambda k: cmd[cmd.index(k) + 1]  # noqa: E731
        if "toy_wm.data.collect" in cmd:
            out, n, ns = g("--out"), int(g("--episodes")), g("--seed-namespace")
            task = g("--task")
            r = rates[task]
            os.makedirs(out)
            eps = []
            for i in range(n):
                eid = f"ep{i:03d}"
                open(os.path.join(out, eid + ".npz"), "w").close()
                eps.append({"episode_id": eid, "success": (i % 10) < r,
                            "T": 10, "band": "A"})
            with open(os.path.join(out, "index.json"), "w") as f:
                json.dump({"seed_namespace": ns, "episodes": eps}, f)
        else:
            os.makedirs(g("--out"))
            open(os.path.join(g("--out"), f"ckpt_{int(g('--steps')):06d}.pt"),
                 "w").close()

    def audit(bdir):
        if not exploit_every:
            return []
        idx = json.load(open(os.path.join(bdir, "index.json")))
        s = [e["episode_id"] for e in idx["episodes"] if e["success"]]
        return s[::exploit_every]

    monkeypatch.setattr(drv, "run_cmd", run_cmd)
    monkeypatch.setattr(drv, "audit_batch", audit)
    monkeypatch.setattr(drv, "read_ckpt_report", lambda p: {
        "corpus_report": {"per_family": {"0": {"kept": 3}},
                          "train_only": {}, "train_episodes": 9,
                          "val_episodes": 2}, "dev_result": {"x": 1}})
    return calls


def _prep(tmp_path, **kw):
    for f in ("d0", "d4"):
        os.makedirs(tmp_path / f)
        (tmp_path / f / "index.json").write_text("{}")
    for f in ("rl.pt", "base.pt"):
        (tmp_path / f).write_text("")
    a = _args(tmp_path / "out", **{
        "policy": "rl:" + str(tmp_path / "rl.pt"),
        "init_ckpt": str(tmp_path / "base.pt"),
        "demo_corpora": f"0:{tmp_path/'d0'},instr:{tmp_path/'d4'}", **kw})
    os.makedirs(a.out)
    return a


class _Log:
    def say(self, m): pass
    def stage(self, n): pass
    def end(self, n): pass


def test_run_met_and_shortfall(tmp_path, monkeypatch):
    # f1: 6/10 success; push2: 1/10 (hits the cap short); exploit every 2nd
    calls = _stub(monkeypatch, {"push": 6, "push2": 1}, exploit_every=2)
    a = _prep(tmp_path, families="f1,f2", successes_per_family=4,
              max_episodes_per_family=20, init_batch_episodes=10)
    s = drv.run(a, _Log())
    f1, f2 = s["families"]["f1"], s["families"]["f2"]
    assert f1["status"] == "met" and f1["kept"] == 4
    assert f1["audit_rejected"] >= 1
    assert f2["status"] == "SHORTFALL" and f2["cap_hit"] \
        and f2["episodes"] == 20 and f2["kept"] < 4
    assert s["shortfalls"] == {"f2": f2["shortfall"]}
    # kept index holds exactly quota rows, no exploit ids
    n = 0
    for d in f1["kept_dirs"]:
        idx = json.load(open(os.path.join(d, "index.json")))
        n += len(idx["episodes"])
        assert all(os.path.exists(os.path.join(d, r["episode_id"] + ".npz"))
                   for r in idx["episodes"])
    assert n == 4
    tc = s["train_cmd"]
    assert "--train-only-demos" in tc and tc[tc.index("--init-ckpt") + 1] \
        == str(tmp_path / "base.pt")
    assert os.path.exists(os.path.join(a.out, "distil_summary.json"))
    assert sum("toy_wm.train.train" in c for c in calls) == 1


def test_on_shortfall_stop(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, {"push": 1})
    a = _prep(tmp_path, successes_per_family=4, max_episodes_per_family=10,
              init_batch_episodes=10, on_shortfall="stop")
    with pytest.raises(RuntimeError, match="shortfalls"):
        drv.run(a, _Log())
    assert not any("toy_wm.train.train" in c for c in calls)


def test_resume_skips_complete_and_refuses_partial(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, {"push": 6})
    a = _prep(tmp_path, successes_per_family=4, init_batch_episodes=10)
    drv.run(a, _Log())
    n1 = len(calls)
    drv.run(a, _Log())                 # fully resumed: nothing re-run
    assert len(calls) == n1
    # partial collect dir
    a2 = _prep(tmp_path / "x", successes_per_family=4,
               init_batch_episodes=10)
    os.makedirs(os.path.join(a2.out, "collect", "f1", "b0"))
    with pytest.raises(drv.PartialOutput):
        drv.run(a2, _Log())


def test_partial_train_refused(tmp_path, monkeypatch):
    _stub(monkeypatch, {"push": 6})
    a = _prep(tmp_path, successes_per_family=4, init_batch_episodes=10)
    os.makedirs(os.path.join(a.out, "train"))
    with pytest.raises(drv.PartialOutput):
        drv.run(a, _Log())


def test_init_must_differ_from_policy(tmp_path, monkeypatch):
    _stub(monkeypatch, {"push": 6})
    a = _prep(tmp_path)
    a.init_ckpt = a.policy[3:]
    with pytest.raises(ValueError, match="differ"):
        drv.run(a, _Log())


# ---- mode matrix ----------------------------------------------------------

TRAIN_ONLY_FLAGS = ["--init-ckpt", "--demo-corpora", "--steps", "--lr",
                    "--lr-schedule", "--warmup", "--batch", "--horizon",
                    "--trunk", "--val-episodes", "--dev-suite"]


def _foot(tmp_path, **kw):
    """footholds-mode args: the training-only arguments are absent."""
    a = _prep(tmp_path, **{"mode": "footholds", "families": "tf1,tf2",
                           "quota_mode": "all", "successes_per_family": 0,
                           "max_episodes_per_family": 20,
                           "init_batch_episodes": 10, **kw})
    for k in drv.TRAIN_ONLY_ARGS:
        setattr(a, k, None)
    a.policy = "ckpt:" + str(tmp_path / "base.pt")
    return a


def test_validate_mode_matrix(tmp_path, monkeypatch):
    a = _prep(tmp_path)
    assert drv.validate_mode(a).endswith("rl.pt")
    a.policy = "ckpt:" + a.policy[3:]
    with pytest.raises(ValueError, match="needs --policy rl:"):
        drv.validate_mode(a)
    b = _foot(tmp_path / "b")
    assert drv.validate_mode(b) == str(tmp_path / "b" / "base.pt")
    b.policy = "rl:" + b.policy[5:]
    with pytest.raises(ValueError, match="needs --policy ckpt:"):
        drv.validate_mode(b)
    for qm, n in (("exact", 0), ("all", 5)):
        c = _prep(tmp_path / qm)
        c.quota_mode, c.successes_per_family = qm, n
        with pytest.raises(ValueError, match="quota-mode"):
            drv.validate_mode(c)


def _argv_footholds():
    argv = ["--mode", "footholds", "--policy", "ckpt:b.pt",
            "--quota-mode", "all", "--families", "tf1,tf2",
            "--successes-per-family", "0", "--max-episodes-per-family", "20",
            "--init-batch-episodes", "10", "--overshoot-guard", "1.0",
            "--on-shortfall", "train", "--bands", "A,B,C", "--seed", "1",
            "--device", "cpu", "--python", "python3", "--out", "o"]
    return argv


def test_footholds_rejects_train_args_and_distil_requires_them(tmp_path):
    p = drv.build_parser()
    a = p.parse_args(_argv_footholds())
    assert all(getattr(a, k) is None for k in drv.TRAIN_ONLY_ARGS)
    drv.validate_train_args(a)                           # clean: ok
    vals = {"--init-ckpt": "x.pt", "--demo-corpora": "0:d", "--steps": "5",
            "--lr": "1e-4", "--lr-schedule": "cosine", "--warmup": "1",
            "--batch": "4", "--horizon": "16", "--trunk": "ssm",
            "--val-episodes": "2", "--dev-suite": "d.json"}
    assert list(vals) == TRAIN_ONLY_FLAGS
    for flag, v in vals.items():
        b = p.parse_args(_argv_footholds() + [flag, v])
        with pytest.raises(ValueError, match=f"does not train.*{flag}"):
            drv.validate_train_args(b)
    # distil: every training-only argument is required
    d = _args(tmp_path)
    drv.validate_train_args(d)
    for k in drv.TRAIN_ONLY_ARGS:
        d = _args(tmp_path)
        setattr(d, k, None)
        with pytest.raises(ValueError, match="requires.*--" +
                           k.replace("_", "-")):
            drv.validate_train_args(d)


def test_footholds_collect_cmd_root_and_no_training(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, {"tf1": 5, "tf2": 3})
    a = _foot(tmp_path)
    out = drv.run(a, _Log())
    cc = [c for c in calls if "toy_wm.data.collect" in c]
    assert cc
    for c in cc:
        assert c[c.index("--policy") + 1] == a.policy
        assert c[c.index("--seed-namespace") + 1].startswith("rl7boot/")
        assert c[c.index("--bands") + 1] == "T"
    assert not any("toy_wm.train.train" in c for c in calls)
    assert not os.path.exists(os.path.join(a.out, "train"))
    assert not os.path.exists(os.path.join(a.out, "distil_summary.json"))
    on_disk = json.load(open(os.path.join(a.out, "footholds.json")))
    assert on_disk == out
    for f in on_disk.values():
        assert set(f) == {"episodes", "kept", "clean_rate", "successes_raw",
                          "audit_rejected", "status", "kept_dirs"}


def test_footholds_quota_all_keeps_everything_and_reports_p0(
        tmp_path, monkeypatch):
    _stub(monkeypatch, {"tf1": 5, "tf2": 3}, exploit_every=5)
    out = drv.run(_foot(tmp_path), _Log())
    f = out["tf1"]
    assert f["episodes"] == 20 and f["successes_raw"] == 10
    assert f["audit_rejected"] == 2 and f["kept"] == 8
    assert f["status"] == "met"
    assert f["clean_rate"] == pytest.approx(0.4)
    assert len(f["kept_dirs"]) == 2
    for d in f["kept_dirs"]:
        assert os.path.exists(os.path.join(d, "index.json"))


def test_footholds_zero_foothold_family_recorded(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, {"tf1": 5, "tf2": 0})
    out = drv.run(_foot(tmp_path, on_shortfall="stop"), _Log())
    assert out["tf2"]["status"] == "NO_FOOTHOLD"
    assert out["tf2"]["kept"] == 0 and out["tf2"]["kept_dirs"] == []
    assert out["tf1"]["status"] == "met"
    assert not any("toy_wm.train.train" in c for c in calls)


def test_footholds_all_zero_is_still_written(tmp_path, monkeypatch):
    _stub(monkeypatch, {"tf1": 0, "tf2": 0})
    a = _foot(tmp_path)
    out = drv.run(a, _Log())
    assert {v["status"] for v in out.values()} == {"NO_FOOTHOLD"}
    assert os.path.exists(os.path.join(a.out, "footholds.json"))


def test_footholds_on_shortfall_stop_after_writing(tmp_path, monkeypatch):
    _stub(monkeypatch, {"tf1": 1, "tf2": 5})
    a = _foot(tmp_path, quota_mode="exact", successes_per_family=4,
              on_shortfall="stop", max_episodes_per_family=10)
    with pytest.raises(RuntimeError, match="shortfalls"):
        drv.run(a, _Log())
    assert os.path.exists(os.path.join(a.out, "footholds.json"))


def test_footholds_sentinels(tmp_path, monkeypatch, capsys):
    _stub(monkeypatch, {"tf1": 5, "tf2": 3})
    a = _foot(tmp_path)
    argv = ["r7_distil.py", "--mode", "footholds", "--policy", a.policy,
            "--quota-mode", "all", "--families", "tf1,tf2",
            "--successes-per-family", "0", "--max-episodes-per-family", "20",
            "--init-batch-episodes", "10", "--overshoot-guard", "1.0",
            "--on-shortfall", "train", "--bands", "A,B,C", "--seed", "1",
            "--device", "cpu", "--python", "python3", "--out", a.out]
    monkeypatch.setattr("sys.argv", argv)
    drv.main()
    last = open(os.path.join(a.out, "footholds.log")).read().strip() \
        .splitlines()[-1]
    assert last.endswith("R7_FOOTHOLDS_DONE")
    # failure: a training-only argument in footholds mode
    monkeypatch.setattr("sys.argv", argv + ["--steps", "5"])
    with pytest.raises(SystemExit):
        drv.main()
    last = open(os.path.join(a.out, "footholds.log")).read().strip() \
        .splitlines()[-1]
    assert "R7_FOOTHOLDS_FAILED: ValueError" in last


def test_distil_zero_everywhere_still_fails(tmp_path, monkeypatch):
    _stub(monkeypatch, {"push": 0})
    a = _prep(tmp_path, successes_per_family=4, max_episodes_per_family=10,
              init_batch_episodes=10)
    with pytest.raises(RuntimeError, match="no kept"):
        drv.run(a, _Log())


def test_status_modes():
    assert drv.family_status(0, None, 30, 30, "footholds")["status"] \
        == "NO_FOOTHOLD"
    assert drv.family_status(0, 5, 30, 30, "distil")["status"] == "SHORTFALL"
    assert drv.family_status(3, None, 30, 30, "footholds")["status"] == "met"
    assert drv.next_batch_size(0, 20, None, 50, 10, 1.0) == 10
    assert drv.next_batch_size(0, 50, None, 50, 10, 1.0) == 0
