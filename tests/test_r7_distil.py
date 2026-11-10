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
    ns = drv.base.batch_namespace("rl7dist", fam, 1, 1, 0)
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
    drv.check_namespace("rl7boot/tf1/s0/r1/b0", "bootstrap")
    for bad in ("suite/x", "demos/x", "rl7boot/f1/s0/r1/b0",
                "rl6sft/f1/s0/r1/b0"):
        with pytest.raises(ValueError):
            drv.check_namespace(bad, "distil")
    with pytest.raises(ValueError):
        drv.check_namespace("rl7dist/tf1/s0/r1/b0", "bootstrap")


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

    monkeypatch.setattr(drv.base, "run_cmd", run_cmd)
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

def _boot(tmp_path, **kw):
    a = _prep(tmp_path, mode="bootstrap", families="tf1,tf2",
              quota_mode="all", successes_per_family=0,
              max_episodes_per_family=20, init_batch_episodes=10,
              lr_schedule="constant", **kw)
    a.policy = "ckpt:" + a.init_ckpt
    return a


def test_validate_mode_matrix(tmp_path, monkeypatch):
    a = _prep(tmp_path)
    assert drv.validate_mode(a).endswith("rl.pt")
    a.policy = "ckpt:" + a.policy[3:]
    with pytest.raises(ValueError, match="needs --policy rl:"):
        drv.validate_mode(a)
    b = _boot(tmp_path / "b")
    assert drv.validate_mode(b) == b.init_ckpt          # init == policy ok
    b.init_ckpt = str(tmp_path / "other.pt")
    with pytest.raises(ValueError, match="must equal"):
        drv.validate_mode(b)
    b = _boot(tmp_path / "c")
    b.policy = "rl:" + b.init_ckpt
    with pytest.raises(ValueError, match="needs --policy ckpt:"):
        drv.validate_mode(b)
    for qm, n in (("exact", 0), ("all", 5)):
        c = _prep(tmp_path / qm)
        c.quota_mode, c.successes_per_family = qm, n
        with pytest.raises(ValueError, match="quota-mode"):
            drv.validate_mode(c)


def test_bootstrap_collect_cmd_and_root(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, {"tf1": 5, "tf2": 3})
    a = _boot(tmp_path)
    drv.run(a, _Log())
    cc = [c for c in calls if "toy_wm.data.collect" in c]
    for c in cc:
        assert c[c.index("--policy") + 1] == "ckpt:" + a.init_ckpt
        assert c[c.index("--seed-namespace") + 1].startswith("rl7boot/")
        assert c[c.index("--bands") + 1] == "T"
    tc = [c for c in calls if "toy_wm.train.train" in c][0]
    assert tc[tc.index("--init-ckpt") + 1] == a.init_ckpt
    assert tc[tc.index("--lr-schedule") + 1] == "constant"


def test_quota_all_keeps_everything_and_reports_p0(tmp_path, monkeypatch):
    _stub(monkeypatch, {"tf1": 5, "tf2": 3}, exploit_every=5)
    a = _boot(tmp_path)
    s = drv.run(a, _Log())
    f = s["families"]["tf1"]
    assert f["episodes"] == 20 and f["successes_raw"] == 10
    assert f["audit_rejected"] == 2 and f["kept"] == 8 == f["clean_collected"]
    assert f["status"] == "met" and s["shortfalls"] == {}
    assert f["clean_rate"] == pytest.approx(0.4)
    assert s["p0_clean_rate"]["tf1"] == pytest.approx(0.4)
    assert s["status"] == "trained"


def test_zero_foothold_family_skipped(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, {"tf1": 5, "tf2": 0})
    s = drv.run(_boot(tmp_path, on_shortfall="stop"), _Log())
    assert s["no_foothold"] == ["tf2"] and s["shortfalls"] == {}
    assert s["families"]["tf2"]["status"] == "NO_FOOTHOLD"
    tc = [c for c in calls if "toy_wm.train.train" in c][0]
    spec = tc[tc.index("--train-only-demos") + 1]
    assert "/tf1/" in spec and "/tf2/" not in spec


def test_full_noop_bootstrap(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, {"tf1": 0, "tf2": 0})
    a = _boot(tmp_path)
    s = drv.run(a, _Log())
    assert s["status"] == "no-op: no successes"
    assert s["final_ckpt"] == a.init_ckpt and s["train_cmd"] is None
    assert not any("toy_wm.train.train" in c for c in calls)
    assert not os.path.exists(os.path.join(a.out, "train"))
    assert json.load(open(os.path.join(a.out, "distil_summary.json")))[
        "status"] == "no-op: no successes"


def test_distil_zero_everywhere_still_fails(tmp_path, monkeypatch):
    _stub(monkeypatch, {"push": 0})
    a = _prep(tmp_path, successes_per_family=4, max_episodes_per_family=10,
              init_batch_episodes=10)
    with pytest.raises(RuntimeError, match="no kept"):
        drv.run(a, _Log())


def test_status_modes():
    assert drv.family_status(0, None, 30, 30, "bootstrap")["status"] \
        == "NO_FOOTHOLD"
    assert drv.family_status(0, 5, 30, 30, "distil")["status"] == "SHORTFALL"
    assert drv.family_status(3, None, 30, 30, "bootstrap")["status"] == "met"
    assert drv.next_batch_size(0, 20, None, 50, 10, 1.0) == 10
    assert drv.next_batch_size(0, 50, None, 50, 10, 1.0) == 0
