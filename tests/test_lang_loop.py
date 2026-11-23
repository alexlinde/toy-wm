"""The System 2 -> policy loop (toy_wm/lang/loop.py, R8 amendment #11) and the
system evaluation entry point (toy_wm/lang/system.py): loop logic with
scripted fakes, the plan reset on a pair switch, pairing with the token-fed
run (collect --mode suite), oracle System 2 + teacher end to end, and a
plumbing run with a random-init policy and a briefly trained System 2."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data import collect  # noqa: E402
from toy_wm.data.rollout import rollout  # noqa: E402
from toy_wm.lang import loop as L  # noqa: E402
from toy_wm.lang import system as S  # noqa: E402
from toy_wm.lang import tasks as T  # noqa: E402
from toy_wm.world.constants import CONSTANTS as C  # noqa: E402
from toy_wm.world.scenes import load_suite  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE1 = os.path.join(REPO, "suites", "suite_f5_dev_v1.json")
SUITE2 = os.path.join(REPO, "suites", "suite_f5x2_dev_v1.json")
SUITE_STACK = os.path.join(REPO, "suites", "suite_f5_stack_v1.json")


def _scene(path, i):
    return collect.any_scene_from_dict(load_suite(path)["scenes"][i]["scene"])


class FakeS2:
    """Scripted System 2: one grounding answer; what-now answers in order;
    done answers in order (the last one repeats). Records every prompt."""

    pixel = False

    def __init__(self, grounding, whatnow, done):
        self.grounding = grounding
        self.whatnow, self.done = list(whatnow), list(done)
        self.n_w = self.n_d = 0
        self.frames, self.prompts = [], []

    def begin(self, world, info):
        pass

    def ask(self, kind, prompt, frame):
        self.frames.append(frame)
        self.prompts.append((kind, prompt))
        if kind == "grounding":
            return (), tuple(self.grounding.split())
        if kind == "whatnow":
            a = self.whatnow[min(self.n_w, len(self.whatnow) - 1)]
            self.n_w += 1
        else:
            a = self.done[min(self.n_d, len(self.done) - 1)]
            self.n_d += 1
        return (), tuple(a.split())


class FakeLow:
    pixel = False

    def __init__(self, grip):
        self.grip = grip
        self.pairs = []
        self.t = 0

    def begin(self, scene):
        self.pairs, self.t = [], 0

    def set_pair(self, pair):
        self.pairs.append((self.t, pair))

    def act(self, obs):
        self.t += 1
        return np.array([0.05, 0.0, self.grip], dtype=np.float32), 255


@pytest.fixture(scope="module")
def row1():
    sc = _scene(SUITE1, 0)
    return sc, L.instruction_clauses(C, sc, "train")


def _run(sc, clauses, s2, low):
    return L.run_episode(C, sc, low, s2, clauses, 8, False)


def test_true_pairs_and_words(row1):
    sc, clauses = row1
    tp = L.true_pairs(sc)
    assert len(tp) == 1 and len(clauses) == 1
    f0 = L.world_facts(C, L.World(sc, C), L.scene_info(
        collect.scene_dict_of(sc)))
    s = T.grounding_from_clauses(f0, clauses)
    assert s.answer == tp[0]                     # the words name the row
    assert L.instruction_clauses(C, sc, "train") == clauses   # seeded
    sc2 = _scene(SUITE2, 0)
    cl2 = L.instruction_clauses(C, sc2, "train")
    assert len(cl2) == 2 and "then" in T.clauses_prompt(cl2)
    f2 = L.world_facts(C, L.World(sc2, C),
                       L.scene_info(collect.scene_dict_of(sc2)))
    g2 = T.grounding_from_clauses(f2, cl2)
    assert g2.answer == L.true_pairs(sc2)[0] + ("then",) + L.true_pairs(
        sc2)[1]
    assert L.classify_grounding(g2.answer) == ("pairs", list(
        L.true_pairs(sc2)))
    assert L.classify_grounding(("red", "cyan", "then", "red")) == (
        "malformed", None)
    ho = L.instruction_clauses(C, sc2, "heldout_refs") if all(
        d != "pedestal" for _o, d in L.true_pairs(sc2)) else []
    assert all((cl[1], cl[4]) in T.HELDOUT_COMBOS for cl in ho)
    assert L.pair_ids(("pink", "pedestal")).tolist() == [3, 4]


class FramedS2(FakeS2):
    """A scripted System 2 that, like LearnedSystem2, reads frames."""

    pixel = True


def test_frames_reach_a_frame_reading_system2(row1):
    """The frame is rendered for a System 2 that reads frames even when
    nothing records observations and the low level is not a pixel policy
    (a learned System 2 over a teacher, record_obs False): every call gets
    the current observation, never None."""
    assert L.LearnedSystem2.pixel and not L.OracleSystem2.pixel
    sc, clauses = row1
    s2 = FramedS2(" ".join(L.true_pairs(sc)[0]), [" ".join(
        L.true_pairs(sc)[0]), "done"], ["no", "yes", "yes"])
    low = FakeLow(0.0)
    assert not low.pixel
    rec, arrays = _run(sc, clauses, s2, low)
    assert arrays["obs"].size == 0           # nothing recorded
    assert len(s2.frames) == rec["n_calls"] >= 4
    for fr in s2.frames:
        assert isinstance(fr, np.ndarray) and fr.dtype == np.uint8
        assert fr.shape == (128, 128, 3)
    # a System 2 that does not read frames still gets none rendered for it
    s3 = FakeS2(" ".join(L.true_pairs(sc)[0]), [" ".join(
        L.true_pairs(sc)[0]), "done"], ["yes"])
    _run(sc, clauses, s3, FakeLow(0.0))
    assert all(fr is None for fr in s3.frames)


def test_two_consecutive_yes(row1):
    """A done call counts on the second consecutive yes (K_DONE = 2): the
    lone yes at t = 8 does not count, the pair at t = 24, 32 does."""
    assert L.K_DONE == 2
    t_count = 32
    sc, clauses = row1
    pair = " ".join(L.true_pairs(sc)[0])
    s2 = FakeS2(pair, [pair, "done"], ["yes", "no", "yes", "yes", "no"])
    rec, arr = _run(sc, clauses, s2, FakeLow(0.0))
    counted = [x["t"] for x in rec["calls"] if x.get("counted")]
    assert counted == [t_count]
    assert rec["termination"] == "done" and rec["steps"] == t_count
    # nothing was delivered: the still period runs out unfired
    assert rec["still_steps"] == 2 * C.hold_steps and rec["false_done"]
    assert rec["T"] == t_count + 2 * C.hold_steps
    assert [x["t"] for x in rec["calls"] if x["kind"] == "whatnow"] == [
        0, t_count]
    # grounding once on the words, then what now on the canonical string
    assert s2.prompts[0] == ("grounding", T.clauses_prompt(clauses))
    canon = T.canonical_prompt(L.true_pairs(sc))
    assert [p for k_, p in s2.prompts if k_ == "whatnow"] == [canon, canon]
    assert rec["canonical"] == " ".join(canon)


def test_pair_switch_and_same_pair(row1):
    sc, clauses = row1
    low = FakeLow(0.0)
    truth = " ".join(L.true_pairs(sc)[0])
    s2 = FakeS2(truth, ["red cyan", "red cyan", "blue yellow", "none"],
                ["yes"])
    rec, _ = _run(sc, clauses, s2, low)
    # a done call counts on every second yes (the count restarts after a
    # what-now call): t16, t32, t48. set_pair only on a change: t0 red
    # cyan, t32 blue yellow; re-issue of the same pair at t16 keeps the plan
    assert low.pairs == [(0, ("red", "cyan")), (32, ("blue", "yellow"))]
    assert [i["fresh_plan"] for i in rec["issues"]] == [True, False, True]
    assert rec["termination"] == "refused"
    assert rec["refusal_reason"] == "whatnow_none"
    assert rec["steps"] == 48
    assert not rec["wrong_pair"]                 # grounding was right
    assert rec["whatnow_off_grounded"] == sum(
        p != L.true_pairs(sc)[0] for p in [("red", "cyan"), ("red", "cyan"),
                                           ("blue", "yellow")])


def test_refusals(row1):
    sc, clauses = row1
    truth = " ".join(L.true_pairs(sc)[0])
    for g, w, reason in (("none", "done", "grounding_none"),
                         ("cannot", "done", "grounding_cannot"),
                         ("red", "done", "grounding_malformed"),
                         (truth, "none", "whatnow_none"),
                         (truth, "cannot", "whatnow_cannot"),
                         (truth, "yellow red", "whatnow_malformed"),
                         (truth, "the blob", "whatnow_malformed")):
        rec, arr = _run(sc, clauses, FakeS2(g, [w], ["no"]), FakeLow(0.0))
        assert rec["termination"] == "refused" and rec["steps"] == 0
        assert rec["refusal_reason"] == reason
        assert not rec["success"] and not rec["false_done"]
        assert arr["actions"].shape == (0, 3)
        assert rec["n_calls"] == (1 if reason.startswith("grounding")
                                  else 2)
    # a wrong grounding answer is a wrong pair even if it runs
    rec, _ = _run(sc, clauses, FakeS2("pink pedestal", ["done"], ["no"]),
                  FakeLow(0.0))
    assert rec["wrong_pair"] and rec["grounded_pairs"] == [["pink",
                                                            "pedestal"]]


def test_timeout_and_cadence(row1):
    sc, clauses = row1
    rec, arr = _run(sc, clauses, FakeS2("red cyan", ["red cyan"], ["no"]),
                    FakeLow(0.0))
    assert rec["termination"] == "timeout" and rec["steps"] == C.t_max
    assert [x["t"] for x in rec["calls"] if x["kind"] == "done"] == list(
        range(8, C.t_max + 1, 8))
    assert rec["n_calls"] == 2 + C.t_max // 8
    assert len(arr["priv_state"]) == C.t_max + 1


def test_hold_keeps_grip_and_false_done(row1):
    sc, clauses = row1
    pair = " ".join(L.true_pairs(sc)[0])
    rec, arr = _run(sc, clauses, FakeS2(pair, [pair, "done"], ["yes"]),
                    FakeLow(1.0))
    hold = arr["actions"][16:]           # done counted at t16
    assert len(hold) == 2 * C.hold_steps == rec["still_steps"]
    assert (hold[:, :2] == 0).all() and (hold[:, 2] == 1.0).all()
    assert rec["false_done"] and not rec["success"]       # nothing moved
    # done at t = 0: hold with the start grip, a false done
    rec0, arr0 = _run(sc, clauses, FakeS2(pair, ["done"], ["no"]),
                      FakeLow(1.0))
    assert rec0["steps"] == 0 and rec0["T"] == 2 * C.hold_steps
    assert (arr0["actions"][:, 2] == 0.0).all()           # start grip open
    assert rec0["false_done"]


def test_missed_done_and_oracle_success():
    """The teacher delivers; a System 2 that never says yes misses it; the
    oracle declares it. Row 2 of the dev suite: the teacher places on the
    pedestal (no residual sliding at the declaration)."""
    sc = _scene(SUITE1, 2)
    clauses = L.instruction_clauses(C, sc, "train")
    pair = " ".join(L.true_pairs(sc)[0])
    rec, _ = _run(sc, clauses, FakeS2(pair, [pair], ["no"]),
                  L.TeacherLow("teacher:auto4_v2"))
    assert rec["termination"] == "timeout" and rec["missed_done"]
    assert rec["max_rule_run"] >= L.MISSED_DONE_RUN
    assert rec["done_false_no"] > 0 and rec["tracker_fired_t"] >= 0
    rec2, _ = _run(sc, clauses, L.OracleSystem2(C),
                   L.TeacherLow("teacher:auto4_v2"))
    assert rec2["termination"] == "done" and rec2["success"]
    # the still period ends when the standard tracker fires
    assert C.hold_steps <= rec2["still_steps"] < 2 * C.hold_steps
    assert not rec2["false_done"] and not rec2["wrong_pair"]
    assert rec2["done_false_yes"] == rec2["done_false_no"] == 0
    assert rec2["whatnow_wrong"] == 0


def _random_policy_ckpt(path):
    from toy_wm.train.model import PolicyModel, config_for, config_to_dict
    torch.manual_seed(0)
    m = PolicyModel(config_for(16))
    torch.save({"arm": "dp", "config": config_to_dict(m.cfg),
                "model_state": m.state_dict(), "ema_state": None}, path)
    return path


@pytest.fixture(scope="module")
def policy_ckpt(tmp_path_factory):
    return _random_policy_ckpt(str(tmp_path_factory.mktemp("pol") / "p.pt"))


def test_pair_switch_resets_plan(policy_ckpt, row1):
    sc, _ = row1
    low = L.CheckpointLow(L.load_policy_model(policy_ckpt, "cpu"), "cpu")
    low.begin(sc)
    w = L.World(sc, C)
    low.set_pair(("red", "cyan"))
    pol = low.policy
    for _ in range(8):
        a, _ph = low.act(w.render_obs(), w.proprio())
        w.step(a)
    assert pol.replan_count == 1
    assert pol.buffer == []                     # boundary: chunk used up
    low.set_pair(("blue", "pedestal"))
    assert low.policy is pol                    # same noise stream
    assert pol.buffer == []
    assert pol.instr.tolist() == [[2, 4]]
    low.act(w.render_obs(), w.proprio())
    assert pol.replan_count == 2 and len(pol.buffer) == 7


def test_token_fed_pairing(policy_ckpt):
    """One correct pair, no done: the loop's actions are collect --mode
    suite's (same seed path, re-plan counter) step for step;
    the same holds for the teacher up to the tracker's end."""
    sc = _scene(SUITE1, 1)
    clauses = L.instruction_clauses(C, sc, "train")
    pair = " ".join(L.true_pairs(sc)[0])
    collect._POLICY_SCENE["scene"] = sc
    ref = rollout(sc, collect.make_policy("ckpt:" + policy_ckpt,
                                          sc.seed_path, "cpu"),
                  C, 0.0, sc.seed_path, False, None, None, None)
    low = L.CheckpointLow(L.load_policy_model(policy_ckpt, "cpu"), "cpu")
    rec, arr = _run(sc, clauses, FakeS2(pair, [pair], ["no"]), low)
    assert ref.T == rec["steps"] == C.t_max     # random policy: timeout
    assert np.array_equal(ref.actions, arr["actions"])
    assert np.array_equal(ref.priv_state, arr["priv_state"])
    collect._POLICY_SCENE["scene"] = sc
    tref = rollout(sc, collect.make_policy("teacher:auto4_v2", sc.seed_path,
                                           ""), C, 0.0, sc.seed_path, False,
                   None, None, None)
    rec, arr = _run(sc, clauses, FakeS2(pair, [pair], ["no"]),
                    L.TeacherLow("teacher:auto4_v2"))
    assert tref.success and rec["tracker_fired_t"] == tref.t_success
    assert np.array_equal(tref.actions, arr["actions"][:tref.T])


def _sys_args(suite, rows, out, pol, lang, max_trace):
    return ["--suite", suite, "--policy-ckpt", pol, "--lang-ckpt", lang,
            "--refs", "train", "--max-trace", str(max_trace), "--rows", rows,
            "--device", "cpu", "--out", out]


def test_oracle_teacher_end_to_end(tmp_path):
    """Oracle System 2 + the single-instruction teacher on 2 single and 2
    two-instruction rows: the right pairs in the right order, no refusal,
    episodes stored in the collect schema."""
    from toy_wm.data.schema import read_episode
    out1 = str(tmp_path / "s1")
    r1 = S.main(_sys_args(SUITE1, "1:3", out1, "teacher:auto4_v2",
                          "oracle", 120))
    out2 = str(tmp_path / "s2")
    r2 = S.main(_sys_args(SUITE2, "4:6", out2, "teacher:auto4_v2",
                          "oracle", 120))
    for res, out in ((r1, out1), (r2, out2)):
        agg = res["aggregate"]["overall"]
        assert agg["n"] == 2 and agg["refused"] == 0
        assert agg["done_false_yes"] == agg["done_false_no"] == 0
        assert agg["whatnow_wrong"] == 0
        idx = json.load(open(os.path.join(out, "index.json")))
        for row, ep in zip(res["rows"], idx["episodes"]):
            arr, meta = read_episode(os.path.join(out, ep["episode_id"]
                                                  + ".npz"))
            assert len(arr["obs"]) == row["T"] + 1
            assert meta["system"]["record"]["words"] == row["words"]
            assert [tuple(i["pair"]) for i in row["issues"]][:len(
                row["true_pairs"])] == [tuple(p) for p in row["true_pairs"]]
    assert r1["aggregate"]["overall"]["successes"] == 2
    assert all(r["termination"] == "done" for r in r2["rows"])
    # resumable: the same arguments run nothing new; other ones are refused
    again = S.main(_sys_args(SUITE1, "1:3", out1, "teacher:auto4_v2",
                             "oracle", 120))
    assert again["rows"] == r1["rows"]
    with pytest.raises(ValueError, match="other arguments"):
        S.main(_sys_args(SUITE1, "1:3", out1, "teacher:auto4_v2", "oracle",
                         60))


def test_stack_rows_oracle_teacher(tmp_path):
    """R9 #44: on stacking-census rows the words name the stack (an object
    destination), the true pair maps to DEST_OBJ, and oracle System 2 +
    the teacher stack the object (the loop's done truth and the still
    period's StackTracker agree)."""
    sc = _scene(SUITE_STACK, 0)
    (oc, dw), = L.true_pairs(sc)
    assert dw in T.OBJ_COLOURS and dw != oc
    assert L.pair_ids((oc, dw))[1] == L.DEST_OBJ
    clauses = L.instruction_clauses(C, sc, "train")
    assert T.is_stack_clause(clauses[0])
    out = str(tmp_path / "stk")
    res = S.main(_sys_args(SUITE_STACK, "0:2", out, "teacher:auto4_v2",
                           "oracle", 120))
    agg = res["aggregate"]["overall"]
    assert agg["n"] == 2 and agg["refused"] == 0
    assert agg["successes"] == 2 and agg["false_done"] == 0
    assert agg["done_false_yes"] == agg["done_false_no"] == 0
    for row in res["rows"]:
        assert row["true_pairs"][0][1] in T.OBJ_COLOURS
        assert [tuple(i["pair"]) for i in row["issues"]][0] == tuple(
            row["true_pairs"][0])


def test_learned_plumbing(policy_ckpt, tmp_path):
    """A System 2 trained for a few steps driving a random-init policy:
    the plumbing runs end to end (outcomes are failures)."""
    from toy_wm.lang import train as lang_train
    d = str(tmp_path / "corpus")
    collect.run_collection("demos", None, 2, "lang_loop_test/c", ["all"],
                           "teacher:auto4_v2", 0.0, d, "", "commanded",
                           None, None, None, None)
    lo = str(tmp_path / "lang")
    lang_train.main([
        "--corpus", d, "--eval-corpus", d, "--steps", "3", "--batch", "2",
        "--lr", "5e-4", "--seed", "0", "--device", "cpu", "--out", lo,
        "--mix", "grounding:0.3,done:0.3,question:0.2,whatnow:0.2",
        "--whatnow-none-permille", "30", "--whatnow-x2-permille", "500",
        "--whatnow-x2-own-permille", "750", "--whatnow-s1-two-permille",
        "500", "--done-contact-weight", "4", "--grounding-two-permille",
        "300", "--whatnow-stack-permille", "0",
        "--whatnow-stack-two-permille", "0", "--done-stack-permille", "0",
        "--grounding-stack-permille", "250",
        "--grounding-refusal-permille", "250", "--question-new-permille",
        "300", "--question-stacked-permille", "0",
        "--eval-every", "3", "--eval-samples", "2",
        "--done-pos-frac", "0.5", "--done-near-weight", "4",
        "--done-near-band", "2", "--perception-warmup-steps", "0",
        "--num-workers", "0", "--load-workers", "1", "--amp", "off"])
    out = str(tmp_path / "sys")
    res = S.main(_sys_args(SUITE2, "0:1", out, policy_ckpt,
                           os.path.join(lo, "ckpt.pt"), 3))
    row = res["rows"][0]
    assert row["termination"] in L.TERMINATIONS and not row["success"]
    assert row["calls"][0]["kind"] == "grounding"
    assert row["calls"][0]["prompt"] == row["words"]
    assert os.path.exists(os.path.join(out, row["episode_id"] + ".npz"))
