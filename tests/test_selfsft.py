"""R6 A3 self-SFT: train.py flags (golden default step, --init-ckpt
round trip / mismatch refusal) and driver logic (quota accounting,
namespaces, resume guards, sentinel), CPU + tiny numbers."""

import importlib.util
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_driver():
    spec = importlib.util.spec_from_file_location(
        "r6_selfsft", os.path.join(ROOT, "scripts", "r6_selfsft.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


drv = _load_driver()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("selfsft")
    corpus = str(d / "corpus")
    run_collection("demos", "", 6, "test_selfsft_corpus", ["A", "B", "C"],
                   "teacher:push_v1", 0.0, corpus, "", "push", 0,
                   "ddpm100", "")
    with open(os.path.join(ROOT, "suites", "suite_dev_v1.json")) as f:
        s = json.load(f)
    s["scenes"] = s["scenes"][:1]
    dev = str(d / "dev1.json")
    with open(dev, "w") as f:
        json.dump(s, f)
    return corpus, dev


def _train(corpus, dev, out, extra, steps=1, horizon=16, lr="1e-4"):
    from toy_wm.train import train
    argv = ["train.py", "--arm", "dp", "--demos", f"0:{corpus}",
            "--steps", str(steps), "--batch", "4", "--seed", "0", "--lr", lr,
            "--device", "cpu", "--out", out, "--dev-suite", dev,
            "--val-episodes", "2", "--warmup", "1", "--stage-token", "0",
            "--stage-dropout", "0.3", "--task-token", "0",
            "--horizon", str(horizon)] + extra
    old = sys.argv
    sys.argv = argv
    try:
        train.main()
    finally:
        sys.argv = old
    return os.path.join(out, f"ckpt_{steps:06d}.pt")


def _psum(ck):
    return sum(float(v.double().sum()) for v in ck["model_state"].values()
               if v.dtype.is_floating_point)


# golden from the default (cosine, no init) path; --lr-schedule cosine must
# be identical to omitting the flag.


def test_default_step_unchanged_and_init_roundtrip(tiny, tmp_path):
    corpus, dev = tiny
    # explicit --lr-schedule cosine == the (golden) default path
    a = torch.load(_train(corpus, dev, str(tmp_path / "a"),
                          ["--lr-schedule", "cosine"]),
                   map_location="cpu", weights_only=False)
    rows = [json.loads(ln) for ln in open(tmp_path / "a" / "log.jsonl")]
    loss = [r for r in rows if "train_loss" in r][-1]["train_loss"]
    # golden (CPU, torch 2.x): pinned values for the default 2-step run
    assert loss == pytest.approx(GOLDEN["loss"], rel=1e-3)
    assert _psum(a) == pytest.approx(GOLDEN["psum"], rel=1e-5)
    # --init-ckpt at lr 0: weights round-trip bit-exactly
    p = str(tmp_path / "a" / "ckpt_000001.pt")
    c = torch.load(_train(corpus, dev, str(tmp_path / "c"),
                          ["--init-ckpt", p, "--lr-schedule", "constant"],
                          lr="0.0"), map_location="cpu", weights_only=False)
    for k in a["model_state"]:
        assert torch.equal(a["model_state"][k], c["model_state"][k])
    # arch mismatch refuses loudly
    with pytest.raises(SystemExit, match="mismatch"):
        _train(corpus, dev, str(tmp_path / "d"), ["--init-ckpt", p],
               horizon=8)


GOLDEN = {"loss": 1.4922806024551392, "psum": 1640.6202104642393}  # pre-change code, verified identical (1 step)


# ---------------- driver logic ----------------

def test_quotas_and_mix():
    mix = drv.parse_mix("f2:0.5,f1:0.25,f3:0.25")
    assert drv.quotas(100000, mix) == {"f2": 50000, "f1": 25000, "f3": 25000}
    with pytest.raises(ValueError):
        drv.parse_mix("f2:0.5,f1:0.25")
    with pytest.raises(ValueError):
        drv.parse_mix("f9:1.0")


def test_namespace_disjointness():
    seen = set()
    for fam in ("f1", "f2", "f3"):
        for r in range(1, 6):
            for b in range(4):
                ns = drv.batch_namespace(fam, 0, r, b)
                drv.check_namespace(ns)
                assert ns.startswith(f"rl6sft/{fam}/s0/r{r}/")
                assert ns not in seen
                seen.add(ns)
    assert drv.batch_namespace("f1", 0, 1, 0) != drv.batch_namespace("f1", 1, 1, 0)
    for bad in ("suite/x", "demos/r3/push", "other/x"):
        with pytest.raises(ValueError):
            drv.check_namespace(bad)


class Args:
    seed = 0
    init_ep_len = 50.0
    overshoot_guard = 1.0
    max_batches = 10
    bands = "A,B,C"
    device = "cpu"
    python = "python3"


def _fake_runner(lens_by_batch, calls):
    """Replaces run_cmd: writes a collect index.json with the given episode
    (T, success) rows keyed by call order."""
    def fake(cmd, logpath, log):
        calls.append(cmd)
        out = cmd[cmd.index("--out") + 1]
        os.makedirs(out, exist_ok=True)
        rows = lens_by_batch[len(calls) - 1]
        ns = cmd[cmd.index("--seed-namespace") + 1]
        idx = {"seed_namespace": ns, "episodes": [
            {"episode_id": f"e{i}", "T": T, "success": ok}
            for i, (T, ok) in enumerate(rows)]}
        with open(os.path.join(out, "index.json"), "w") as f:
            json.dump(idx, f)
    return fake


def test_quota_accounting_and_resume(tmp_path, monkeypatch):
    log = drv.Log(str(tmp_path / "l.log"))
    calls = []
    # quota 100: batch0 = 2 eps (60+20=80 <100), batch1 = more (40) -> 120
    monkeypatch.setattr(drv, "run_cmd", _fake_runner(
        [[(60, True), (20, False)], [(40, True)]], calls))
    r = drv.collect_family(Args, 1, "f2", 100, "ck.pt", str(tmp_path), log)
    assert r["env_steps"] == 120 and r["episodes"] == 3
    assert r["successes"] == 2 and r["failed_steps"] == 20
    assert len(calls) == 2 and len(r["batches"]) == 2
    assert "--sampler" in calls[0] and "ddim10" in calls[0]
    # resume: nothing re-run, identical accounting
    calls2 = []
    monkeypatch.setattr(drv, "run_cmd", _fake_runner([], calls2))
    r2 = drv.collect_family(Args, 1, "f2", 100, "ck.pt", str(tmp_path), log)
    assert calls2 == [] and r2["env_steps"] == 120


def test_partial_collect_dir_is_an_error(tmp_path, monkeypatch):
    log = drv.Log(str(tmp_path / "l.log"))
    os.makedirs(tmp_path / "collect" / "f1" / "b0")   # no index.json
    monkeypatch.setattr(drv, "run_cmd", _fake_runner([[(10, True)]], []))
    with pytest.raises(drv.PartialOutput):
        drv.collect_family(Args, 1, "f1", 10, "ck.pt", str(tmp_path), log)
    assert os.listdir(tmp_path / "collect" / "f1" / "b0") == []  # untouched


def _argv(out, base):
    return ["r6_selfsft.py", "--base-ckpt", base, "--seed", "0", "--rounds",
            "1", "--env-steps-per-round", "10", "--mix",
            "f2:0.5,f1:0.25,f3:0.25", "--bc-steps", "2", "--lr", "2.5e-5",
            "--batch", "4", "--warmup", "0", "--device", "cpu", "--out", out,
            "--demo-corpora", f"0:{out}", "--dev-suite", "x", "--val-episodes",
            "2", "--bands", "A,B,C", "--init-ep-len", "10",
            "--overshoot-guard", "1.0", "--max-batches", "3", "--python",
            "python3"]


def test_sentinel_on_failure(tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "o")
    monkeypatch.setattr(sys, "argv", _argv(out, str(tmp_path / "missing.pt")))
    with pytest.raises(SystemExit) as e:
        drv.main()
    assert e.value.code == 1
    last = open(os.path.join(out, "selfsft.log")).read().strip().splitlines()[-1]
    assert "R6_SELFSFT_FAILED:" in last
    assert "R6_SELFSFT_FAILED" in capsys.readouterr().out


def test_partial_train_dir_is_an_error(tmp_path, monkeypatch):
    out = str(tmp_path / "o")
    base = tmp_path / "b.pt"
    base.write_text("x")
    os.makedirs(tmp_path / "o")
    (tmp_path / "o" / "index.json").write_text("{}")   # demo corpus stub
    rdir = tmp_path / "o" / "rounds" / "r1"
    os.makedirs(rdir / "train")                        # partial train dir
    with open(rdir / "collect_summary.json", "w") as f:
        json.dump({"families": {k: {"batches": []} for k in
                                ("f1", "f2", "f3")}}, f)
    monkeypatch.setattr(sys, "argv", _argv(out, str(base)))
    with pytest.raises(SystemExit):
        drv.main()
    last = open(os.path.join(out, "selfsft.log")).read().strip().splitlines()[-1]
    assert "R6_SELFSFT_FAILED: PartialOutput" in last
