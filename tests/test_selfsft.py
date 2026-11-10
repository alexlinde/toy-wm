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
            "--val-episodes", "2", "--warmup", "1",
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


def test_default_step_unchanged_and_init_roundtrip(tiny, tmp_path,
                                                   monkeypatch):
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
    assert a["dev_result"]["n"] == 1        # the dev-eval path ran (once)
    # --init-ckpt at lr 0: weights round-trip bit-exactly. The dev rollout
    # (~5 s of DDPM-100 on CPU) is stubbed here: it reads the EMA weights
    # only after training and cannot affect model_state; run "a" covers it.
    from toy_wm.train import train as train_mod
    monkeypatch.setattr(train_mod, "eval_model_bundle",
                        lambda *args: {"suite": "stub", "successes": 0,
                                       "n": 0})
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
    m6 = drv.parse_mix("f2:0.25,f4:0.2,f1:0.075,f3:0.075,tf1:0.2,tf2:0.2")
    assert sorted(m6) == ["f1", "f2", "f3", "f4", "tf1", "tf2"]
    with pytest.raises(ValueError):
        drv.parse_mix("f2:0.5,f1:0.25")
    with pytest.raises(ValueError):
        drv.parse_mix("f9:1.0")


def test_namespace_disjointness():
    seen = set()
    for fam in ("f1", "f2", "f3"):
        for r in range(1, 6):
            for b in range(4):
                ns = drv.batch_namespace("rl6sft", fam, 0, r, b)
                drv.check_namespace(ns, "rl6sft")
                assert ns.startswith(f"rl6sft/{fam}/s0/r{r}/")
                assert ns not in seen
                seen.add(ns)
    assert drv.batch_namespace("rl6sft", "f1", 0, 1, 0) != \
        drv.batch_namespace("rl6sft", "f1", 1, 1, 0)
    for bad in ("suite/x", "demos/r3/push", "other/x"):
        with pytest.raises(ValueError):
            drv.check_namespace(bad, "rl6sft")
    for root in ("rl7boot", "rl7dist"):
        ns = drv.batch_namespace(root, "f4", 0, 1, 0)
        drv.check_namespace(ns, root)
        with pytest.raises(ValueError):
            drv.check_namespace(ns, "rl6sft")
    with pytest.raises(ValueError):
        drv.check_namespace("rl6/f4/x/0", "rl6")         # not a root


class Args:
    seed = 0
    init_ep_len = 50.0
    overshoot_guard = 1.0
    max_batches = 10
    bands = "A,B,C"
    device = "cpu"
    python = "python3"
    ns_root = "rl6sft"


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


def test_r7_families_collect_commands(tmp_path, monkeypatch):
    """F4: --task commanded --marker 1 over the 5 TRAINED cells (never the
    held-out o1_tile_b); TF: band T; R7 namespace roots; own-rollout train
    specs use the instr: label for F4. F1-F3 commands unchanged."""
    log = drv.Log(str(tmp_path / "l.log"))

    class A7(Args):
        ns_root = "rl7boot"
    got = {}
    for fam in ("f1", "f4", "tf1"):
        calls = []
        monkeypatch.setattr(drv, "run_cmd", _fake_runner([[(10, True)]],
                                                         calls))
        drv.collect_family(A7, 1, fam, 10, "ck.pt", str(tmp_path / fam), log)
        got[fam] = calls[0]
    c4 = got["f4"]
    assert c4[c4.index("--task") + 1] == "commanded"
    assert c4[c4.index("--marker") + 1] == "1"
    assert c4[c4.index("--bands") + 1] == \
        "o0_tile_a,o0_tile_b,o0_ped,o1_tile_a,o1_ped"
    assert c4[c4.index("--seed-namespace") + 1] == "rl7boot/f4/s0/r1/b0"
    t1 = got["tf1"]
    assert t1[t1.index("--task") + 1] == "tf1"
    assert t1[t1.index("--bands") + 1] == "T" and "--marker" not in t1
    c1 = got["f1"]                   # R6 form: no marker, --bands flag
    assert c1[c1.index("--bands") + 1] == "A,B,C" and "--marker" not in c1
    assert c1[:13] == ["python3", "-m", "toy_wm.data.collect", "--mode",
                       "demos", "--task", "push", "--episodes", "1",
                       "--seed-namespace", "rl7boot/f1/s0/r1/b0", "--bands",
                       "A,B,C"]
    assert drv.FAMILIES["f4"][1] == "instr"


def test_r7_collect_cli_f4_marker_and_tf_scenes(tmp_path, monkeypatch):
    """The driver's F4 command runs through collect.py: marker-rendered
    Task4Spec scenes on the trained cells (episode i -> cell i % 5); the
    TF demos-mode task builds the registry's scene6 form."""
    import toy_wm.data.collect as col
    from toy_wm.world.families import RL_CELLS4
    seen = []

    def stub(scene, policy_name, action_noise, out_dir, record, device):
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
                       "ddim10", "")
    assert all(sc.marker for sc in seen)
    assert [(sc.obj_slot, sc.goal_slot) for sc in seen] == \
        list(RL_CELLS4) + [RL_CELLS4[0]]
    seen.clear()
    col.run_collection("demos", "", 2, "rl7boot/tf2/s0/r1/b0", ["T"], "x",
                       0.0, str(tmp_path / "tf"), "", "tf2", 0, "ddim10", "")
    assert [sc.tf_kind for sc in seen] == ["tf2", "tf2"]
    assert seen[0].seed_path == "rl7boot/tf2/s0/r1/b0/T/0"
