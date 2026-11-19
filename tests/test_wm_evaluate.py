"""R9 evaluator (toy_wm/wm/evaluate.py), read (research/artifacts/r9_read.py)
and sheets (scripts/wm_sheets.py) on a tiny freshly collected fixture.

The fixture frames are STAMPED: pixel (0, 0) of frame t of episode e of set
s holds (s, e, t). Stand-in models decode the stamp, so an "oracle" can
return the true future and a "persistence" model the true present: the
oracle scoring 100% pins the alignment of anchors, horizons, executed
actions and colour slots; the persistence model must reproduce the floor
of toy_wm/wm/windows.py exactly."""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402
from toy_wm.data.rollout import PerturbSpec, ShakeSpec  # noqa: E402
from toy_wm.data.schema import read_episode  # noqa: E402
from toy_wm.wm import branch as BR  # noqa: E402
from toy_wm.wm import evaluate as EV  # noqa: E402
from toy_wm.wm.floors import horizon_report, load_set_cases  # noqa: E402
from toy_wm.wm.state import (STATE_DIM, STATE_OBJ, norm_pos,  # noqa: E402
                             object_xz_frames)
from toy_wm.wm.windows import (HORIZONS, concat_cases, episode_paths,  # noqa
                               select)

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name,
                                                  os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RD = _load_module("r9_read", "research/artifacts/r9_read.py")
SH = _load_module("wm_sheets", "scripts/wm_sheets.py")


def _stamp(d, si):
    for e, p in enumerate(episode_paths(d)):
        arrays, meta = read_episode(p)
        T = arrays["obs"].shape[0]
        obs = arrays["obs"].copy()
        obs[:, 0, 0, 0] = si
        obs[:, 0, 0, 1] = e
        obs[:, 0, 0, 2] = np.arange(T)
        arrays["obs"] = obs
        np.savez_compressed(p, meta=np.array(json.dumps(meta,
                                                        sort_keys=True)),
                            **arrays)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    base = tmp_path_factory.mktemp("wm_eval")
    teach, pert = str(base / "teach"), str(base / "pert")
    run_collection("demos", "", 4, "test_wm_eval_teach", ["all"],
                   "teacher:auto4_v2", 0.0, teach, "", "commanded",
                   None, None, None, None)
    run_collection("demos", "", 3, "test_wm_eval_pert", ["all"],
                   "teacher:auto4_v2", 0.0, pert, "", "commanded",
                   PerturbSpec(bursts=3, length=6, motion=1.0, grip_prob=0.5,
                               window=40),
                   None, ShakeSpec(count=2, speed=8.0, window=40), None)
    sets = [("teach", teach), ("pert", pert)]
    for si, (_n, d) in enumerate(sets):
        _stamp(d, si)
    A, rep = BR.build(sets, 3, 1, 16, "suite/test/wm_eval_branch")
    bdir = str(base / "branch")
    os.makedirs(bdir)
    np.savez_compressed(os.path.join(bdir, "branch.npz"), **A)
    with open(os.path.join(bdir, "branch.json"), "w") as f:
        json.dump(rep, f)
    eps = []
    for _n, d in sets:
        eps.append([read_episode(p) for p in episode_paths(d)])
    return {"sets": sets, "branch": bdir, "eps": eps, "base": base}


class Stub:
    """Stand-in with the WorldModel evaluation interface. The latent is a
    registry id; each entry is (set, episode, anchor t, executed-action
    history). mode "oracle": read-out = the truth after the history (the
    episode's continuation or an E-branch alternative; NaN otherwise);
    "persist": the truth at the anchor."""

    def __init__(self, fx, mode):
        self.mode = mode
        self.reg = []
        self.bad = []
        self.eps = fx["eps"]
        with np.load(os.path.join(fx["branch"], "branch.npz")) as z:
            self.B = {k: z[k] for k in z.files}

    def _ep(self, s, e):
        arrays, meta = self.eps[s][e]
        return arrays, meta, BR.exec_actions_of(arrays)

    def encode_raw(self, ft, fm, pr):
        st = ft[:, 0, 0, :].cpu().numpy().astype(int)
        sm = fm[:, 0, 0, :].cpu().numpy().astype(int)
        ids = []
        for k, (s, e, t) in enumerate(st):
            arrays, _m, _x = self._ep(s, e)
            if tuple(sm[k]) != (s, e, max(t - 1, 0)):
                self.bad.append(("tm1", s, e, t, tuple(sm[k])))
            if not np.array_equal(pr[k].cpu().numpy(), arrays["proprio"][t]):
                self.bad.append(("proprio", s, e, t))
            self.reg.append((s, e, t, np.zeros((0, 3), np.float32)))
            ids.append(len(self.reg) - 1)
        return torch.tensor(ids, dtype=torch.float64)[:, None]

    def predict(self, z, actions):
        out = []
        for i, a in zip(z[:, 0].tolist(), actions.cpu().numpy()):
            s, e, t, h = self.reg[int(i)]
            self.reg.append((s, e, t, np.concatenate([h, a])))
            out.append(len(self.reg) - 1)
        return torch.tensor(out, dtype=torch.float64)[:, None]

    def rollout(self, z, actions):
        out = []
        for j in range(actions.shape[1] // 8):
            z = self.predict(z, actions[:, 8 * j:8 * (j + 1)])
            out.append(z)
        return torch.stack(out, dim=1)

    def _truth(self, s, e, t, h):
        arrays, meta, ex = self._ep(s, e)
        T = int(meta["T"])
        xz = object_xz_frames(arrays, 2, T + 1)
        k = h.shape[0]
        if self.mode == "persist":
            return xz[t], arrays["proprio"][t]
        if t + k <= T and np.array_equal(h, ex[t:t + k]):
            return xz[t + k], arrays["proprio"][t + k]
        B = self.B
        m = np.flatnonzero((B["set_id"] == s) & (B["episode_index"] == e)
                           & (B["t"] == t))
        for i in m:
            for b in range(5):
                if k in (8, 16) and np.array_equal(h, B["actions"][i, b, :k]):
                    src = B["mid_xz"] if k == 8 else B["end_xz"]
                    return src[i, b], np.zeros(4, np.float32)
        return np.full((2, 2), 999.0), np.zeros(4, np.float32)

    def readout(self, z):
        lead = z.shape[:-1]
        out = []
        for i in z.reshape(-1).tolist():
            s, e, t, h = self.reg[int(i)]
            xz, prop = self._truth(s, e, t, h)
            _a, meta, _x = self._ep(s, e)
            v = np.zeros(STATE_DIM)
            for o, ob in enumerate(meta["scene"]["objects"]):
                c = ob["color_idx"]
                v[2 * c:2 * c + 2] = norm_pos(np.asarray(xz[o], np.float64))
            v[STATE_OBJ] = norm_pos(float(prop[0]))
            v[STATE_OBJ + 1] = norm_pos(float(prop[1]))
            v[STATE_OBJ + 2] = prop[3]
            out.append(v)
        return torch.tensor(np.array(out)).reshape(lead + (STATE_DIM,))


def _run(fx, mode, batch):
    stub = Stub(fx, mode)
    rep, C, BC = EV.evaluate(stub, fx["sets"], fx["branch"], "cpu", batch, 0)
    return stub, rep, C, BC


@pytest.fixture(scope="module")
def oracle(fx):
    return _run(fx, "oracle", 64)


def test_fixture_has_the_cases_the_bars_need(fx, oracle):
    _s, rep, C, BC = oracle
    b = rep["bars"]
    for key in ("a_i", "a_ii"):
        assert b[key]["moved"]["den"] > 0 and b[key]["still"]["den"] > 0
    assert b["a_iii"]["as_defined"]["den"] > 0
    assert b["f_i"]["den"] > 0 and b["f_ii"]["den"] > 0
    assert C["shake_excluded"].any() and (~C["shake_excluded"]).any()
    # a perturbed episode whose executed actions differ from the policy's
    arrays, _m = fx["eps"][1][0]
    assert not np.array_equal(arrays["exec_actions"], arrays["actions"])


def test_oracle_scores_every_bar(oracle):
    stub, rep, C, BC = oracle
    assert stub.bad == []          # frame t-1 and proprio t as specified
    b = rep["bars"]
    for nm, x in b["k_read"]["per_set"].items():
        assert x["rate"] == 1.0, nm
    for key in ("a_i", "a_ii"):
        for cls in ("moved", "still"):
            assert b[key][cls]["rate"] == 1.0
    for nm in ("as_defined", "close_pair"):
        if b["a_iii"][nm]["den"]:
            assert b["a_iii"][nm]["rate"] == 1.0
    assert b["a_iv"]["met"]
    assert b["f_i"]["rate"] == 1.0 and b["f_ii"]["rate"] == 1.0
    assert b["verdict"] == {"as_defined": EV.V_WORLD,
                            "close_pair": EV.V_WORLD}
    # every forecast exact at every horizon, shake windows included (the
    # oracle replays the executed actions; a wrong action -> 999 u -> miss)
    assert np.all(C["err"] < 1e-9)
    assert set(np.unique(C["h"])) <= set(HORIZONS)
    assert np.all(C["ol_err"] < 1e-9)
    assert rep["openloop"]["pert"]["skipped_shake_episodes"] == 3
    assert C["ol_set_id"].size == 2 * 4        # teach episodes only
    assert np.all(BC["fi_hit"] == BC["obj_distinct"])
    r = rep["branch"]["ranking"]
    if r["hit_at_1"]["den"]:
        assert r["hit_at_1"]["rate"] == 1.0
    # effector diagnostic read from the same latent
    for nm in ("teach", "pert"):
        assert rep["effector"][nm]["xz_err"]["max"] < 1e-9


def test_policy_actions_instead_of_executed_fail_the_oracle(fx):
    """Swap exec_actions for the policy's actions in the evaluator's view:
    the oracle (which checks against the executed ones) then misses."""
    orig = EV.exec_actions_of
    EV.exec_actions_of = lambda arrays: np.asarray(arrays["actions"],
                                                   np.float32)
    try:
        _s, rep, C, _BC = _run(fx, "oracle", 64)
    finally:
        EV.exec_actions_of = orig
    bad = ~(C["err"] < 1e-9)
    assert bad.any() and np.all(C["set_id"][bad] == 1)


def test_persistence_reproduces_the_floor(fx):
    _s, rep, C, BC = _run(fx, "persist", 50)
    np.testing.assert_allclose(C["err"], C["err_persist"], atol=1e-9)
    # identical cases to windows.py / floors.py, set by set
    for si, (nm, d) in enumerate(fx["sets"]):
        ref, _n = load_set_cases(d)
        rows = {k: v for k, v in C.items()
                if not k.startswith(("kread_", "ol_", "set_n", "set_d"))}
        mine = select(rows, C["set_id"] == si)
        for k in ("episode", "t", "h", "obj", "colour", "moved",
                  "shake_excluded", "regime", "identity_ok_window"):
            np.testing.assert_array_equal(mine[k], ref[k])
        np.testing.assert_allclose(mine["err_persist"], ref["err_persist"])
        for h in HORIZONS:
            fr = horizon_report(select(ref, ref["h"] == h))
            got = rep["forecast"][nm][str(h)]["no_shake"]
            assert got["moved"]["n"] == fr["moved"]
            assert got["still"]["n"] == fr["still"]
            if fr["moved"]:
                assert got["moved"]["err"]["median"] == pytest.approx(
                    fr["floors_moved"]["persist"]["median"])
    # A-iv: persistence sits exactly on the persistence floor -> missed
    for h in ("8", "16", "32"):
        x = rep["bars"]["a_iv"][h]
        assert x["median"] == pytest.approx(x["persist_median"])
    assert not rep["bars"]["a_iv"]["met"]


def test_batch_size_does_not_change_cases(fx, oracle):
    _s, _r, C2, _b = _run(fx, "oracle", 7)
    _s1, _r1, C1, _b1 = oracle
    for k in C1:
        np.testing.assert_array_equal(C1[k], C2[k])


@pytest.mark.parametrize("variant", ["jump", "step_dense", "slots"])
def test_outputs_recompute_bars_and_cli(fx, tmp_path, variant):
    from toy_wm.wm.model import build_model, save_checkpoint, wm_config
    torch.manual_seed(0)
    ck = str(tmp_path / "ckpt.pt")
    save_checkpoint(ck, build_model(wm_config(variant)),
                    {"step": 0, "seed": 0, "corpora": ["x"],
                     "corpus_report": {}})
    out = str(tmp_path / "eval")
    spec = ",".join(f"{n}:{d}" for n, d in fx["sets"])
    argv = ["evaluate", "--ckpt", ck, "--sets", spec, "--branch",
            fx["branch"], "--device", "cpu", "--batch", "32",
            "--max-episodes-per-set", "0", "--out", out]
    old = sys.argv
    sys.argv = argv
    try:
        EV.main()
        with pytest.raises(SystemExit, match="exists"):
            EV.main()
    finally:
        sys.argv = old
    with open(os.path.join(out, "eval.json")) as f:
        ev = json.load(f)
    assert ev["ckpt_meta"] == {"variant": variant, "seed": 0,
                               "corpora": ["x"], "step": 0}
    C = EV.load_npz(os.path.join(out, "cases.npz"))
    BC = EV.load_npz(os.path.join(out, "branch_cases.npz"))
    again = json.loads(json.dumps(EV.compute_bars(C, BC)))
    assert again == ev["bars"]
    assert C["err"].size == sum(
        ev["sets"][n]["cases"] for n, _d in fx["sets"])
    # the read script on the one output as three fake seeds, two arms
    rj = str(tmp_path / "read.json")
    sys.argv = ["r9_read", "--arm", f"A:{out},{out},{out}",
                "--arm", f"B:{out},{out},{out}", "--main", "A", "--out", rj]
    try:
        RD.main()
    finally:
        sys.argv = old
    with open(rj) as f:
        rd = json.load(f)
    assert rd["arms"]["A"]["per_seed"][0] == ev["bars"]
    assert rd["c_i"][0]["pooled"]["main_only"] == 0
    assert rd["c_i"][0]["word"] == "NULL"
    # sheets: rollouts and branch with this checkpoint
    sys.argv = ["wm_sheets", "rollouts", "--ckpt", ck, "--eval", out,
                "--sets", spec, "--n-sample", "2", "--n-worst", "2",
                "--seed", "0", "--device", "cpu", "--out",
                str(tmp_path / "roll")]
    try:
        SH.main()
        sys.argv = ["wm_sheets", "branch", "--ckpt", ck, "--branch",
                    fx["branch"], "--n", "3", "--seed", "0", "--device",
                    "cpu", "--out", str(tmp_path / "br")]
        SH.main()
    finally:
        sys.argv = old
    assert os.path.exists(tmp_path / "roll" / "sample_00.png")
    assert os.path.exists(tmp_path / "roll" / "worst_00.png")
    assert os.path.exists(tmp_path / "br" / "branch_00.png")


def _bars(**met):
    """A bars-shaped dict whose met flags are given (default True)."""
    def r(ok):
        return {"num": 1 if ok else 0, "den": 1, "rate": 1.0 if ok else 0.0,
                "threshold": 0.5, "met": ok, "radius": 1.0}
    m = {k: met.get(k, True) for k in RD.BAR_KEYS}
    return {"k_read": {"per_set": {"s": r(m["k_read"])}, "met": m["k_read"]},
            "a_i": {"h": 8, "moved": r(m["a_i"]), "still": r(True),
                    "met": m["a_i"]},
            "a_ii": {"h": 32, "moved": r(m["a_ii"]), "still": r(True),
                     "met": m["a_ii"]},
            "a_iii": {"as_defined": r(m["a_iii"]),
                      "close_pair": r(m["a_iii_close"])},
            "a_iv": {"met": m["a_iv"]},
            "f_i": r(m["f_i"]), "f_ii": r(m["f_ii"])}


def test_verdict_words_and_every_seed_rule():
    V = RD.arm_verdicts
    assert V([_bars()] * 3)["as_defined"] == EV.V_WORLD
    assert V([_bars(), _bars(), _bars(f_i=False)])["as_defined"] == EV.V_PRED
    assert V([_bars(f_i=False, f_ii=False)] * 3)["as_defined"] == EV.V_PRED
    assert V([_bars(), _bars(a_iv=False), _bars()])["as_defined"] == EV.V_ROLL
    assert V([_bars(a_ii=False)] * 3)["as_defined"] == EV.V_ROLL
    assert V([_bars(k_read=False), _bars(), _bars()])["as_defined"] \
        == EV.V_NONE
    assert V([_bars(a_i=False, f_i=False)] * 3)["as_defined"] == EV.V_NONE
    assert V([_bars(f_ii=False)] * 3)["as_defined"] == EV.V_PRED
    # identity: as defined vs close-pair give different words
    v = V([_bars(a_iii=False)] * 3)
    assert v["as_defined"] == EV.V_ROLL and v["close_pair"] == EV.V_WORLD
    v = V([_bars(), _bars(a_iii_close=False), _bars()])
    assert v["as_defined"] == EV.V_WORLD and v["close_pair"] == EV.V_ROLL


def test_mcnemar_and_c_i_pairing():
    assert RD.mcnemar_exact(0, 0) == 1.0
    assert RD.mcnemar_exact(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert RD.mcnemar_exact(3, 5) == RD.mcnemar_exact(5, 3)

    def bc(hits):
        n = len(hits)
        return {"anchor": np.arange(n), "alt": np.ones(n, int),
                "obj": np.zeros(n, int), "obj_distinct": np.ones(n, bool),
                "fi_hit": np.array(hits, bool), "true_diff": np.ones((n, 2))}
    a = {"name": "A", "_seeds": [{"BC": bc([1] * 20)}] * 3}
    b = {"name": "B", "_seeds": [{"BC": bc([0] * 20)}] * 3}
    c = RD.c_i(a, b)
    assert c["pooled"]["main_only"] == 60 and c["word"] == "LEVER"
    assert RD.c_i(b, a)["word"] == "NULL"       # ref better: not a lever
    other = bc([0] * 20)
    other["true_diff"] = other["true_diff"] * 2
    with pytest.raises(ValueError, match="truth differs"):
        RD.mcnemar_pair(bc([1] * 20), other)


def test_spearman_and_ranking():
    assert EV.spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]) == pytest.approx(1)
    assert EV.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1)
    assert EV.spearman([1, 1, 1, 1, 1], [1, 2, 3, 4, 5]) is None
    np.testing.assert_array_equal(EV._ranks(np.array([3., 1., 3., 2.])),
                                  [2.5, 0, 2.5, 1])
    t = np.array([[0, 5, 1, 1, 1], [0, 3, 2, 1, 1.]])
    p = np.array([[0, 4, 1, 1, 1], [0, 1, 9, 1, 1.]])
    r = EV.ranking(t, p)
    assert r["hit_at_1"] == {"num": 1, "den": 1, "rate": 1.0}


def test_close_pair_flags():
    c = {"window_id": np.array([0, 0, 1, 1, 2, 2]),
         "obj": np.array([0, 1, 1, 0, 0, 1]),
         "end_xz": np.array([[0, 0], [6, 0], [0, 0], [16.5, 0], [0, 0],
                             [0, 16.]])}
    assert list(EV.close_pair_flags(c)) == [True, True, False, False, True,
                                            True]


def test_marker_lands_on_object(fx):
    """The sheets' world-to-pixel mapping puts the TRUE position marker on
    the object in a true frame (every frame of every fixture episode where
    the effector is clear of the object)."""
    from toy_wm.world.constants import CONSTANTS as K
    from toy_wm.world.raster import OBJECT_COLORS
    n_checked = 0
    for set_eps in fx["eps"]:
        for arrays, meta in set_eps:
            T = int(meta["T"])
            xz = object_xz_frames(arrays, 2, T + 1)
            for t in range(0, T + 1, 5):
                for o, ob in enumerate(meta["scene"]["objects"]):
                    ex, ez = arrays["proprio"][t, :2]
                    if np.hypot(xz[t, o, 0] - ex, xz[t, o, 1] - ez) < \
                            K.effector_radius + 2.0:
                        continue
                    c, r = SH.world_to_px(xz[t, o, 0], xz[t, o, 1], 1)
                    px = arrays["obs"][t, int(r), int(c)]
                    assert tuple(px) == OBJECT_COLORS[ob["color_idx"]]
                    # and in an enlarged panel the same pixel
                    c4, r4 = SH.world_to_px(xz[t, o, 0], xz[t, o, 1], 4)
                    big = np.asarray(SH.enlarge(arrays["obs"][t], 4))
                    assert tuple(big[int(r4), int(c4)]) == tuple(px)
                    n_checked += 1
    assert n_checked > 50
    # a deliberately wrong mapping (z down) misses
    arrays, meta = fx["eps"][0][0]
    x, z = object_xz_frames(arrays, 2, 1)[0, 0]
    px = arrays["obs"][0, int(z * 2), int(x * 2)]
    assert tuple(px) != OBJECT_COLORS[meta["scene"]["objects"][0]
                                      ["color_idx"]]


def test_branch_truth_sheet(fx, tmp_path):
    old = sys.argv
    sys.argv = ["wm_sheets", "branch-truth", "--branch", fx["branch"],
                "--n", "4", "--seed", "0", "--out", str(tmp_path)]
    try:
        SH.main()
    finally:
        sys.argv = old
    with open(tmp_path / "selection.json") as f:
        sel = json.load(f)
    assert len(sel["anchors"]) == 4
    assert {a["set"] for a in sel["anchors"]} == {"teach", "pert"}
    assert os.path.exists(tmp_path / "branch_truth_00.png")
