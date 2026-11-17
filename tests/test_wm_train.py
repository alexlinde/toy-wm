"""R9 world-model data selection (DIR@N), executed actions, refusals, and
the trainer CLI (toy_wm/wm/train.py) on a tiny fixture corpus."""

import json
import os
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402
from toy_wm.data.rollout import PerturbSpec  # noqa: E402
from toy_wm.data.schema import read_episode  # noqa: E402
from toy_wm.wm.dataset import load_wm_corpus, parse_corpus_spec  # noqa: E402
from toy_wm.wm.model import load_checkpoint  # noqa: E402
from toy_wm.wm.state import CHUNK  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_train_corpus"))
    run_collection("demos", "", 4, "test_wm_train_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   None, None, None)
    return out


@pytest.fixture(scope="module")
def pert_corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_pert_corpus"))
    run_collection("demos", "", 2, "test_wm_pert_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   PerturbSpec(bursts=3, length=6, motion=1.0, grip_prob=0.5,
                               window=30), None, None)
    return out


def _index(d):
    with open(os.path.join(d, "index.json")) as f:
        return json.load(f)["episodes"]


def test_corpus_spec_and_at_n(corpus):
    assert parse_corpus_spec("a/b") == ("a/b", None)
    assert parse_corpus_spec("a/b@3") == ("a/b", 3)
    for bad in ("a@", "a@0", "a@x", "@3", ""):
        with pytest.raises(ValueError):
            parse_corpus_spec(bad)
    rows = _index(corpus)
    ds2, r2 = load_wm_corpus([f"{corpus}@2"], "cpu")
    dsa, ra = load_wm_corpus([corpus], "cpu")
    assert r2["episodes"] == 2 and ra["episodes"] == len(rows) == 4
    # @N = the first N in index order
    Ts = [r["T"] for r in rows]
    assert r2["frames"] == sum(T + 1 for T in Ts[:2])
    assert ra["frames"] == sum(T + 1 for T in Ts)
    assert ra["anchors"] == sum(T - CHUNK + 1 for T in Ts)
    assert torch.equal(ds2.frames, dsa.frames[:r2["frames"]])
    assert sum(ra["j_valid_count"].values()) == ra["anchors"]
    assert sum(ra["j_valid_share"].values()) == pytest.approx(1.0)
    assert ra["bytes_per_frame"]["pixels_uint8"] == 128 * 128 * 3
    assert dsa.frames.dtype == torch.uint8
    with pytest.raises(ValueError, match="fewer than 5"):
        load_wm_corpus([f"{corpus}@5"], "cpu")
    with pytest.raises(ValueError, match="twice"):
        load_wm_corpus([corpus, f"{corpus}@1"], "cpu")


def test_executed_actions_are_used(pert_corpus, tmp_path):
    ds, rep = load_wm_corpus([pert_corpus], "cpu")
    assert rep["corpora"][0]["with_exec_actions"] == 2
    off, differ = 0, False
    for r in _index(pert_corpus):
        arrays, _ = read_episode(os.path.join(pert_corpus,
                                              f"{r['episode_id']}.npz"))
        T = arrays["actions"].shape[0]
        got = ds.actions[off:off + T].numpy()
        assert np.array_equal(got, arrays["exec_actions"])
        differ |= not np.array_equal(got, arrays["actions"])
        assert not ds.actions[off + T].any()      # last frame row: no step
        off += T + 1
    assert differ        # the bursts changed some executed action
    # a perturbed segment without exec_actions, and an in-segment shake,
    # are refused
    for name, edit in (("noexec", "noexec"), ("shake", "shake")):
        d = str(tmp_path / name)
        shutil.copytree(pert_corpus, d)
        r = _index(d)[0]
        p = os.path.join(d, f"{r['episode_id']}.npz")
        arrays, meta = read_episode(p)
        if edit == "noexec":
            del arrays["exec_actions"]
        else:
            meta["shake"] = {"spec": {}, "schedule": [
                {"t": 1, "impulses": [[1.0, 0.0], [0.0, 0.0]]}]}
        np.savez_compressed(p, meta=np.array(json.dumps(meta, sort_keys=True)),
                            **arrays)
        with pytest.raises(ValueError, match="exec_actions" if edit ==
                           "noexec" else "shake"):
            load_wm_corpus([d], "cpu")


def _train(demos, out, steps, lr, log_every, seed):
    from toy_wm.wm import train
    argv = ["train.py", "--demos", demos, "--steps", str(steps),
            "--batch", "8", "--seed", str(seed), "--lr", lr,
            "--warmup", "5", "--device", "cpu", "--out", out,
            "--log-every", str(log_every)]
    old = sys.argv
    sys.argv = argv
    try:
        train.main()
    finally:
        sys.argv = old


def test_short_run_lowers_loss_and_writes_outputs(corpus, pert_corpus,
                                                  tmp_path):
    out = str(tmp_path / "run")
    demos = f"{corpus}@3,{pert_corpus}"
    _train(demos, out, 40, "1e-3", 10, 0)
    rows = [json.loads(ln) for ln in open(os.path.join(out,
                                                       "train_log.jsonl"))]
    assert [r["step"] for r in rows] == [10, 20, 30, 40]
    for r in rows:
        assert {"total", "read", "forecast", "latent", "seconds",
                "steps_per_s"} <= set(r)
        assert r["total"] == pytest.approx(r["read"] + r["forecast"]
                                           + 0.1 * r["latent"], rel=1e-5)
    assert rows[-1]["total"] < rows[0]["total"]
    assert rows[-1]["read"] < rows[0]["read"]
    with open(os.path.join(out, "train_done.json")) as f:
        done = json.load(f)
    assert done["steps"] == 40
    assert done["final_loss_parts"]["total"] == rows[-1]["total"]
    assert done["dataset"]["episodes"] == 5
    model, ck = load_checkpoint(os.path.join(out, "ckpt.pt"), "cpu")
    assert ck["step"] == 40 and ck["seed"] == 0
    assert ck["corpora"] == demos.split(",")
    # refuses to start over an existing run
    with pytest.raises(SystemExit, match="exists"):
        _train(demos, out, 40, "1e-3", 10, 0)


def test_training_is_deterministic(corpus, tmp_path):
    a, b, c = (str(tmp_path / k) for k in "abc")
    _train(f"{corpus}@2", a, 3, "1e-3", 3, 0)
    _train(f"{corpus}@2", b, 3, "1e-3", 3, 0)
    _train(f"{corpus}@2", c, 3, "1e-3", 3, 1)
    sa = load_checkpoint(os.path.join(a, "ckpt.pt"), "cpu")[1]["model_state"]
    sb = load_checkpoint(os.path.join(b, "ckpt.pt"), "cpu")[1]["model_state"]
    sc = load_checkpoint(os.path.join(c, "ckpt.pt"), "cpu")[1]["model_state"]
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not all(torch.equal(sa[k], sc[k]) for k in sa)
