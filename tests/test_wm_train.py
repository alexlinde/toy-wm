"""R9 world-model data selection (DIR@N), executed actions, refusals, shake
masking (amendment #5), and the trainer CLI (toy_wm/wm/train.py) on a tiny
fixture corpus, for every predictor variant (amendment #8)."""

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
from toy_wm.wm.dataset import (WMDataset, anchor_free_steps,  # noqa: E402
                               anchor_jvalid, load_wm_corpus,
                               parse_corpus_spec)
from toy_wm.wm.model import (HORIZON, VARIANTS, load_checkpoint,  # noqa: E402
                             predictor_params, wm_config)
from toy_wm.world.rng import seed_from_path  # noqa: E402
from toy_wm.wm.state import CHUNK, UNROLL  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_train_corpus"))
    run_collection("demos", "", 4, "test_wm_train_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   None, None, None, None)
    return out


@pytest.fixture(scope="module")
def pert_corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_pert_corpus"))
    run_collection("demos", "", 2, "test_wm_pert_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   PerturbSpec(bursts=3, length=6, motion=1.0, grip_prob=0.5,
                               window=30), None, None, None)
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
    # a perturbed segment without exec_actions is refused
    d = str(tmp_path / "noexec")
    shutil.copytree(pert_corpus, d)
    r = _index(d)[0]
    p = os.path.join(d, f"{r['episode_id']}.npz")
    arrays, meta = read_episode(p)
    del arrays["exec_actions"]
    _rewrite(p, arrays, meta)
    with pytest.raises(ValueError, match="exec_actions"):
        load_wm_corpus([d], "cpu")


def _rewrite(p, arrays, meta):
    np.savez_compressed(p, meta=np.array(json.dumps(meta, sort_keys=True)),
                        **arrays)


def _shaken_copy(src, dst, shake_ts, phase):
    """Copy corpus src to dst with a hand-written shake schedule on its
    first episode (phase None = inside the segment, "driver" = before)."""
    shutil.copytree(src, dst)
    r = _index(dst)[0]
    p = os.path.join(dst, f"{r['episode_id']}.npz")
    arrays, meta = read_episode(p)
    meta["shake"] = {"spec": {}, "schedule": [
        {"t": t, "impulses": [[1.0, 0.0], [0.0, 0.0]]} for t in shake_ts]}
    if phase is not None:
        meta["shake"]["phase"] = phase
    _rewrite(p, arrays, meta)
    return r["T"]


def _brute_jvalid(T, t, shakes):
    """The masking rule by its definition: point j is valid iff
    t + 8j <= T and no impulse s with t <= s < t + 8j, and every earlier
    point is valid."""
    j = 0
    while j < UNROLL:
        nxt = j + 1
        if t + CHUNK * nxt > T or any(t <= s < t + CHUNK * nxt
                                      for s in shakes):
            break
        j = nxt
    return j


def test_shaken_episode_masks_forecast_points(corpus, tmp_path):
    """Hand-checked masking on a fixture episode with impulses at steps 3
    and 20 (applied before the world step at s): anchors 0-3 and 13-20
    have no valid later point and are dropped; anchor 4 keeps j = 1, 2
    (t + 16 = 20 <= s is allowed, t + 24 is not); anchors 5-12 keep
    j = 1 only; anchor 21 is past both impulses."""
    shakes = [20, 3]                       # unsorted on purpose
    d = str(tmp_path / "shaken")
    T = _shaken_copy(corpus, d, shakes, None)
    assert T >= 21 + CHUNK * UNROLL        # the fixture is long enough
    assert anchor_jvalid(T, []).tolist() == [_brute_jvalid(T, t, [])
                                             for t in range(T - CHUNK + 1)]
    jv = anchor_jvalid(T, sorted(shakes))
    assert jv.tolist() == [_brute_jvalid(T, t, shakes)
                           for t in range(T - CHUNK + 1)]
    assert jv[0:4].tolist() == [0, 0, 0, 0]
    assert jv[4] == 2 and jv[5:13].tolist() == [1] * 8
    assert jv[13:21].tolist() == [0] * 8
    assert jv[21] == UNROLL
    # free steps (what the 4-step spacing reads): anchor 4 has 16 (t + 16
    # = 20 = s), anchor 12 has 8, anchor 21 the full horizon
    free = anchor_free_steps(T, sorted(shakes))
    assert free[4] == 16 and free[12] == 8 and free[21] == HORIZON
    assert (free // CHUNK).clip(max=UNROLL).tolist() == jv.tolist()
    ds, rep = load_wm_corpus([d], "cpu")
    ds0, rep0 = load_wm_corpus([corpus], "cpu")
    sh = rep["shakes"]
    assert sh["episodes_with_shakes"] == 1
    assert sh["anchors_dropped_by_shakes"] == 12
    free = anchor_jvalid(T, [])
    keep = jv >= 1
    assert sh["time_points_masked_by_shakes"] == int((free - jv)[keep].sum())
    assert rep["anchors"] == rep0["anchors"] - 12
    assert rep["corpora"][0]["episodes_with_shakes"] == 1
    # first episode's anchors: kept t and their J_valid
    first = ds.anchor_ep == 0
    assert ds.anchor_t[first].tolist() == [t for t in range(T - CHUNK + 1)
                                           if jv[t] >= 1]
    assert ds.anchor_jvalid[first].tolist() == [int(x) for x in jv[keep]]
    # the batch valid mask is the prefix J_valid; anchor t = 4 -> [1,1,0,0]
    i4 = int(torch.nonzero(first & (ds.anchor_t == 4))[0, 0])
    b = ds.batch(torch.tensor([i4]), CHUNK)
    assert b["valid"][0].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert not b["inputs"]["actions"][0, CHUNK * 2:].any()
    # step_dense spacing: t + 4j valid for 4j <= 16 (j = 1..4), masked after
    b4 = ds.batch(torch.tensor([i4]), 4)
    assert b4["valid"][0].tolist() == [1.0] * 4 + [0.0] * 4
    assert not b4["inputs"]["actions"][0, 16:].any()
    # anchor 12 (free 8): only t + 8 at either spacing; at 4 also t + 4
    i12 = int(torch.nonzero(first & (ds.anchor_t == 12))[0, 0])
    assert ds.batch(torch.tensor([i12]), 4)["valid"][0].tolist() == \
        [1.0, 1.0] + [0.0] * 6
    # read-out labels and every frame row are unaffected by the shake
    assert torch.equal(ds.state, ds0.state)
    assert torch.equal(ds.state_mask, ds0.state_mask)
    assert torch.equal(ds.frames, ds0.frames)
    assert torch.equal(ds.actions, ds0.actions)
    # other episodes untouched
    assert torch.equal(ds.anchor_jvalid[~first], ds0.anchor_jvalid[
        ds0.anchor_ep != 0])


def test_driver_phase_shake_masks_nothing(corpus, tmp_path):
    d = str(tmp_path / "driver")
    _shaken_copy(corpus, d, [3, 20], "driver")
    ds, rep = load_wm_corpus([d], "cpu")
    ds0, rep0 = load_wm_corpus([corpus], "cpu")
    assert rep["shakes"] == {"episodes_with_shakes": 0,
                             "anchors_dropped_by_shakes": 0,
                             "time_points_masked_by_shakes": 0}
    assert torch.equal(ds.anchor_jvalid, ds0.anchor_jvalid)


def _train(demos, out, steps, lr, log_every, seed, variant):
    from toy_wm.wm import train
    argv = ["train.py", "--variant", variant, "--demos", demos,
            "--steps", str(steps),
            "--batch", "8", "--seed", str(seed), "--lr", lr,
            "--warmup", "5", "--device", "cpu", "--out", out,
            "--log-every", str(log_every), "--compile", "none",
            "--tf32", "off"]
    old = sys.argv
    sys.argv = argv
    try:
        train.main()
    finally:
        sys.argv = old


@pytest.mark.parametrize("variant", VARIANTS)
def test_short_run_lowers_loss_and_writes_outputs(corpus, pert_corpus,
                                                  tmp_path, monkeypatch,
                                                  variant):
    out = str(tmp_path / "run")
    demos = f"{corpus}@3,{pert_corpus}"
    # record the anchor draws: the same for every variant (the seeded
    # generator, independent of the variant)
    drawn = []
    real_draw = WMDataset.draw

    def rec_draw(self, n, gen):
        idx = real_draw(self, n, gen)
        drawn.append(idx.clone())
        return idx
    monkeypatch.setattr(WMDataset, "draw", rec_draw)
    _train(demos, out, 40, "1e-3", 10, 0, variant)
    g = torch.Generator().manual_seed(seed_from_path("train/wm/0")
                                      & ((1 << 63) - 1))
    n_anchors = load_wm_corpus(demos.split(","), "cpu")[1]["anchors"]
    want = [torch.randint(n_anchors, (8,), generator=g) for _ in range(40)]
    assert len(drawn) == 40
    assert all(torch.equal(x, y) for x, y in zip(drawn, want))
    rows = [json.loads(ln) for ln in open(os.path.join(out,
                                                       "train_log.jsonl"))]
    assert [r["step"] for r in rows] == [10, 20, 30, 40]
    extra = ("presence", "ped") if variant == "slots" else ()
    for r in rows:
        assert {"total", "read", "forecast", "latent", "seconds",
                "steps_per_s", *extra} <= set(r)
        assert r["total"] == pytest.approx(
            r["read"] + r["forecast"] + 0.1 * r["latent"]
            + sum(r[k] for k in extra), rel=1e-5)
    assert rows[-1]["total"] < rows[0]["total"]
    assert rows[-1]["read"] < rows[0]["read"]
    with open(os.path.join(out, "train_done.json")) as f:
        done = json.load(f)
    assert done["steps"] == 40
    assert done["final_loss_parts"]["total"] == rows[-1]["total"]
    assert done["dataset"]["episodes"] == 5
    assert done["variant"] == variant
    assert done["config"]["variant"] == variant
    model, ck = load_checkpoint(os.path.join(out, "ckpt.pt"), "cpu")
    assert model.cfg == wm_config(variant)
    assert ck["step"] == 40 and ck["seed"] == 0 and ck["variant"] == variant
    assert ck["corpora"] == demos.split(",")
    n_all = sum(q.numel() for q in model.parameters())
    n_tr = sum(q.numel() for q in model.parameters() if q.requires_grad)
    n_pr = predictor_params(model)
    assert n_pr == sum(q.numel() for q in (
        model.rounds if variant == "slots" else model.pred_mlp).parameters())
    assert (done["n_params"], done["n_trainable"],
            done["n_predictor_params"]) == (n_all, n_tr, n_pr)
    assert (ck["n_params"], ck["n_trainable"],
            ck["n_predictor_params"]) == (n_all, n_tr, n_pr)
    # refuses to start over an existing run
    with pytest.raises(SystemExit, match="exists"):
        _train(demos, out, 40, "1e-3", 10, 0, variant)


def test_variant_is_required_and_pinned(corpus, tmp_path):
    from toy_wm.wm import train
    old = sys.argv
    for extra in ([], ["--variant", "step_dense_wide"]):
        sys.argv = ["train.py", *extra, "--demos", corpus, "--steps", "1",
                    "--batch", "2", "--seed", "0", "--lr", "1e-3",
                    "--warmup", "1", "--device", "cpu", "--out",
                    str(tmp_path / "x"), "--log-every", "1",
                    "--compile", "none", "--tf32", "off"]
        try:
            with pytest.raises(SystemExit):
                train.main()
        finally:
            sys.argv = old


def test_training_is_deterministic(corpus, tmp_path):
    a, b, c = (str(tmp_path / k) for k in "abc")
    _train(f"{corpus}@2", a, 3, "1e-3", 3, 0, "step")
    _train(f"{corpus}@2", b, 3, "1e-3", 3, 0, "step")
    _train(f"{corpus}@2", c, 3, "1e-3", 3, 1, "step")
    sa = load_checkpoint(os.path.join(a, "ckpt.pt"), "cpu")[1]["model_state"]
    sb = load_checkpoint(os.path.join(b, "ckpt.pt"), "cpu")[1]["model_state"]
    sc = load_checkpoint(os.path.join(c, "ckpt.pt"), "cpu")[1]["model_state"]
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not all(torch.equal(sa[k], sc[k]) for k in sa)
