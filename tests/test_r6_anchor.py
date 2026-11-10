"""r6_anchor: verdict fixture matrix (B10, incl. MIXED), plan/rewrite,
resume guard, compare on tmp fixtures. Never touches runs/."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parent.parent / "scripts" / "r6_anchor.py"
_spec = importlib.util.spec_from_file_location("r6_anchor", _p)
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)

GOOD_CELLS = {"c1": {"p": 0.5, "delta": 2, "n": 108},
              "c2": {"p": 0.2, "delta": -3, "n": 108}}
SAME = {"b": 10, "c": 2, "p": 0.04}
GOOD_CON = {"k1": {"orig": {"b": 10, "c": 2, "p": 0.04},
                   "re": {"b": 9, "c": 3, "p": 0.07 - 0.03}},
            "k2": {"orig": {"b": 3, "c": 4, "p": 1.0},
                   "re": {"b": 2, "c": 5, "p": 0.45}}}


def V(det=(True, True), cells=GOOD_CELLS, con=GOOD_CON):
    return ra.anchor_verdict(list(det), cells, con)["verdict"]


def test_all_pass():
    assert V() == "ANCHOR_PASS"


def test_det_failure_dominates():
    assert V(det=(True, False)) == "INSTRUMENT_FAIL"
    bad = dict(GOOD_CELLS, c1={"p": 0.0001, "delta": 50, "n": 108})
    assert V(det=(False, True), cells=bad) == "INSTRUMENT_FAIL"


def test_cell_drift_findings_intact():
    bad = dict(GOOD_CELLS, c1={"p": 0.001, "delta": 1, "n": 108})
    assert V(cells=bad) == "ANCHOR_DRIFT"
    big = dict(GOOD_CELLS, c1={"p": 0.9, "delta": 12, "n": 108})
    assert V(cells=big) == "ANCHOR_DRIFT"


def test_finding_sign_flip():
    con = dict(GOOD_CON, k1={"orig": SAME, "re": {"b": 2, "c": 9, "p": 0.07}})
    assert V(con=con) == "ANCHOR_FAIL"


def test_mixed_drift_plus_lost_significance():
    bad = dict(GOOD_CELLS, c1={"p": 0.001, "delta": 1, "n": 108})
    con = dict(GOOD_CON, k1={"orig": SAME, "re": {"b": 6, "c": 4, "p": 0.75}})
    assert V(cells=bad, con=con) == "ANCHOR_FAIL"


def test_lost_significance_alone_fails():
    con = dict(GOOD_CON, k1={"orig": SAME, "re": {"b": 6, "c": 4, "p": 0.75}})
    assert V(con=con) == "ANCHOR_FAIL"


def test_orig_nonsignificant_need_not_stay_significant_or_lose():
    con = {"k": {"orig": {"b": 3, "c": 2, "p": 1.0},
                 "re": {"b": 9, "c": 1, "p": 0.02}}}
    assert V(con=con) == "ANCHOR_PASS"


def test_boundaries():
    assert ra.cell_pass(0.01, 0, 100)             # p exactly 0.01
    assert not ra.cell_pass(0.0099999, 0, 100)
    assert ra.cell_pass(0.5, 10, 100)              # |d| exactly 10%
    assert ra.cell_pass(0.5, -10, 100)
    assert not ra.cell_pass(0.5, 11, 100)
    assert ra.cell_pass(0.5, 108 * 0.1 // 1, 108)  # 10 <= 10.8
    assert ra.finding_pass({"b": 5, "c": 1, "p": 0.0493},
                           {"b": 5, "c": 1, "p": 0.0499})
    assert not ra.finding_pass({"b": 5, "c": 1, "p": 0.0493},
                               {"b": 5, "c": 1, "p": 0.05})
    assert ra.finding_pass({"b": 5, "c": 1, "p": 0.05},   # orig not <0.05
                           {"b": 5, "c": 1, "p": 0.9})


def test_empty_inputs_raise():
    with pytest.raises(ValueError):
        ra.anchor_verdict([], GOOD_CELLS, GOOD_CON)


def test_mcnemar():
    assert ra.mcnemar_exact(0, 0) == 1.0
    assert abs(ra.mcnemar_exact(10, 2) - 0.03857421875) < 1e-9


def test_rewrite_argv():
    argv = ["--mode", "suite", "--suite", "/home/ubuntu/toy-wm/suites/s.json",
            "--policy", "ckpt-oracle:/home/ubuntu/toy-wm/runs/r3/u_s0/"
            "ckpt_060000.pt", "--out", "/home/ubuntu/toy-wm/runs/r3/u_s0/h",
            "--device", "cuda:0"]
    new, probs = ra.rewrite_argv(argv, "/repo", "/repo/runs/r6_anchor/x", "cpu")
    assert probs == []
    assert new[new.index("--device") + 1] == "cpu"
    assert new[new.index("--out") + 1] == "/repo/runs/r6_anchor/x"
    assert "/repo/suites/s.json" in new
    assert ra.ckpt_of_argv(["--policy", "ckpt-instrnull:/a/b.pt"]) == "/a/b.pt"
    _, probs = ra.rewrite_argv(["--out", "x"], "/repo", "o", "cpu")
    assert probs


def test_cell_keys():
    assert ra.cell_key("r3", "united", "heldout_f2", "A") == "r3/united/f2"
    assert ra.cell_key("r3", "spec_push2", "heldout_f2", "A") == "r3/spec/f2"
    assert ra.cell_key("r3", "spec_push2_rec", "heldout_f2", "A") == \
        "r3/spec_push2_rec/f2"
    assert ra.cell_key("r3", "united_ihl", "heldout_f2_oracle", "A") == \
        "r3/united_ihl_oracle/f2"
    assert ra.cell_key("r4", "marker_dp", "heldout", "o1_tile_b") == \
        "r4/marker_dp/heldout"
    assert ra.cell_key("r4", "marker_dp", "heldout", "o0_ped") == \
        "r4/marker_dp/trained"
    assert ra.cell_key("r4", "tape_dp", "heldout_null", "o0_ped") == \
        "r4/tape_dp/heldout_null"
    assert ra.cell_key("r45", "t3_ssm_aux", "heldout", "x") == "r45/t3/ssm_aux"


# ------------------------------------------------------- fixture runs tree

def _write_eval(d, scene_succ, argv, chash="H", flip_hash=None):
    os.makedirs(d, exist_ok=True)
    rows = [{"scene_id": s, "scene_hash": (flip_hash if flip_hash == s
                                           else "h" + s),
             "band": "o1_tile_b" if s.endswith("0") else "o0_ped",
             "success": v} for s, v in scene_succ.items()]
    json.dump({"argv": argv, "constants_hash": chash,
               "episodes": [{} for _ in rows],
               "truth": {"rows": rows}}, open(d + "/index.json", "w"))


def _argv(rung, run, ed):
    return ["/home/ubuntu/toy-wm/toy_wm/data/collect.py", "--mode", "suite",
            "--suite", "/home/ubuntu/toy-wm/suites/suite_dev_v1.json",
            "--policy", f"ckpt:/home/ubuntu/toy-wm/runs/{rung}/{run}/"
            "ckpt_060000.pt", "--action-noise", "0.0", "--out",
            f"/home/ubuntu/toy-wm/runs/{rung}/{run}/{ed}",
            "--device", "cuda:0"]


def _tree(tmp_path):
    repo = tmp_path / "repo"
    (repo / "suites").mkdir(parents=True)
    (repo / "suites" / "suite_dev_v1.json").write_text("{}")
    runs = repo / "runs"
    (runs / "r4").mkdir(parents=True)
    for rung, run, ed in [("r45", "t3_ssm_aux_s0", "heldout"),
                          ("r45", "t3_ssm_s0", "heldout"),
                          ("r45", "t9_other_s0", "heldout"),
                          ("r3", "united_s0", "heldout_f1"),
                          ("r3", "united_s0", "confusion_f1_tok1")]:
        d = runs / rung / run
        (d).mkdir(parents=True, exist_ok=True)
        (d / "ckpt_060000.pt").write_bytes(b"ck" + run.encode())
        _write_eval(str(d / ed), {"s0": True, "s1": False, "s2": True},
                    _argv(rung, run, ed))
    return str(repo), str(runs)


def test_discover_and_plan(tmp_path):
    repo, runs = _tree(tmp_path)
    full = ra.discover(runs, "full")
    assert ("r3", "united_s0", "confusion_f1_tok1") not in full
    assert len(full) == 4
    core = ra.discover(runs, "core")
    assert ("r45", "t9_other_s0", "heldout") not in core
    assert ("r3", "united_s0", "heldout_f1") in core
    plan = ra.build_plan(runs, repo, "core", "cpu", lambda p: "dp",
                         ra.sha256_file)
    assert plan["n_items"] == 3 and plan["n_episodes"] == 9
    assert plan["anomalies"] == []
    it = plan["items"][0]
    assert it["out_dir"].startswith(repo + "/runs/r6_anchor/")
    assert "cpu" in it["collect_args"] and len(it["ckpt_sha256"]) == 64


def test_plan_anomaly_missing_index(tmp_path):
    repo, runs = _tree(tmp_path)
    os.remove(runs + "/r3/united_s0/heldout_f1/index.json")
    plan = ra.build_plan(runs, repo, "core", "cpu", lambda p: "l1", ra.sha256_file)
    assert any("missing index.json" in x for x in plan["anomalies"])


def test_resume_guard(tmp_path):
    item = {"out_dir": str(tmp_path / "o"), "n_rows": 3}
    assert ra.item_state(item) == "todo"
    os.makedirs(item["out_dir"])
    assert ra.item_state(item) == "partial"
    _write_eval(item["out_dir"], {"a": True, "b": False}, [])
    assert ra.item_state(item) == "partial"        # wrong row count
    _write_eval(item["out_dir"], {"a": True, "b": False, "c": True}, [])
    assert ra.item_state(item) == "done"


def test_run_refuses_partial_and_sentinel(tmp_path):
    repo, runs = _tree(tmp_path)
    plan = ra.build_plan(runs, repo, "core", "cpu", lambda p: "dp", ra.sha256_file)
    os.makedirs(plan["items"][0]["out_dir"])
    pj = tmp_path / "plan.json"
    json.dump(plan, open(pj, "w"))
    lg = tmp_path / "log.txt"

    class A:
        plan = str(pj)
        workers = 1
        torch_threads = 1
        log = str(lg)
    assert ra.cmd_run(A) == 1
    assert lg.read_text().strip().splitlines()[-1].startswith(
        "R6_ANCHOR_FAILED")


def test_run_all_done_sentinel(tmp_path):
    repo, runs = _tree(tmp_path)
    plan = ra.build_plan(runs, repo, "core", "cpu", lambda p: "dp", ra.sha256_file)
    for it in plan["items"]:
        _write_eval(it["out_dir"], {"s0": True, "s1": False, "s2": True}, [])
    pj = tmp_path / "plan.json"
    json.dump(plan, open(pj, "w"))

    class A:
        plan = str(pj)
        workers = 2
        torch_threads = 1
        log = str(tmp_path / "log.txt")
    assert ra.cmd_run(A) == 0
    assert (tmp_path / "log.txt").read_text().strip().splitlines()[-1] == \
        "R6_ANCHOR_DONE"


def test_compare_item_det_failures(tmp_path):
    item = {"rung": "r3", "run": "united_s0", "evaldir": "heldout_f1",
            "head_type": "dp", "orig_index": str(tmp_path / "o/index.json"),
            "out_dir": str(tmp_path / "n")}
    sc = {"s0": True, "s1": False, "s2": True}
    _write_eval(str(tmp_path / "o"), sc, [])
    _write_eval(item["out_dir"], {"s0": True, "s1": True, "s2": False}, [])
    s, _, _ = ra.compare_item(item)
    assert s["det_ok"] and s["b_orig_only"] == 1 and s["c_reeval_only"] == 1
    assert s["agree"] == 1
    _write_eval(item["out_dir"], sc, [], flip_hash="s1")
    assert not ra.compare_item(item)[0]["det_ok"]
    _write_eval(item["out_dir"], {"s0": True, "sX": True}, [])
    assert not ra.compare_item(item)[0]["det_ok"]
    _write_eval(item["out_dir"], sc, [], chash="OTHER")
    assert not ra.compare_item(item)[0]["det_ok"]


def test_build_compare_end_to_end(tmp_path):
    scenes = [f"s{i}" for i in range(10)]
    items_data = []
    for rung, rt, ed, aux_gain in [("r45", "t3_ssm_aux", "heldout", True),
                                   ("r45", "t3_ssm", "heldout", False),
                                   ("r3", "spec_push2", "heldout_f2", True),
                                   ("r3", "united", "heldout_f2", False),
                                   ("r3", "united_ihl", "heldout_f2", False)]:
        for s in range(3):
            o = {x: {"scene_id": x, "scene_hash": "h", "band": "A",
                     "success": (i < 8 if aux_gain else i < 3)}
                 for i, x in enumerate(scenes)}
            n = {x: dict(r) for x, r in o.items()}
            item = {"rung": rung, "run": f"{rt}_s{s}", "evaldir": ed,
                    "head_type": "dp"}
            items_data.append((item, {"det_ok": True}, o, n))
    out = ra.build_compare(items_data)
    assert out["verdict"]["verdict"] == "ANCHOR_PASS"
    assert out["head_type_agreement_informational"]["dp"][
        "fraction_identical"] == 1.0
    assert out["cells"]["r45/t3/ssm_aux"]["n"] == 30
    con = out["verdict"]["contrast_detail"]["r45 t3: ssm_aux vs ssm"]
    assert con["orig"] == con["re"] and con["orig"]["b"] == 15
    # drop a contrast item -> loud failure
    with pytest.raises(SystemExit):
        ra.build_compare([x for x in items_data
                          if x[0]["run"] != "t3_ssm_s2"])


def test_rewrite_argv_on_box_root():
    """On the GPU box the repo lives at the ORIGINAL root: no false alarm,
    device passes through unchanged."""
    argv = ["--mode", "suite", "--suite", f"{ra.ORIG_ROOT}/suites/s.json",
            "--policy", f"ckpt:{ra.ORIG_ROOT}/runs/r3/u_s0/ckpt_060000.pt",
            "--out", f"{ra.ORIG_ROOT}/runs/r3/u_s0/h", "--device", "cuda:0"]
    new, probs = ra.rewrite_argv(argv, ra.ORIG_ROOT,
                                 f"{ra.ORIG_ROOT}/runs/r6_anchor/x", "cuda:0")
    assert probs == []
    assert new[new.index("--device") + 1] == "cuda:0"


def test_constants_ok_accepts_only_the_declared_transition():
    v2, v3 = sorted(next(iter(ra.DECLARED_HASH_TRANSITIONS)))[::-1] \
        if False else next(iter(ra.DECLARED_HASH_TRANSITIONS))
    assert ra.constants_ok(v3, v3) and ra.constants_ok(v2, v2)
    assert ra.constants_ok(v2, v3)          # declared v2 -> v3
    assert not ra.constants_ok(v3, v2)      # reverse is NOT declared
    assert not ra.constants_ok(v2, "0" * 64)
