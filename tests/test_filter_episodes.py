"""scripts/filter_episodes.py: exclusion by a gate entry and first-N subsets
(R9 amendment #28), on small synthetic sets (index.json + empty .npz)."""

import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO, "scripts", "filter_episodes.py")


def _set(d, ids, fails=()):
    os.makedirs(d)
    eps, truth = [], []
    for j, i in enumerate(ids):
        open(os.path.join(d, f"{i}.npz"), "wb").write(i.encode())
        eps.append({"episode_id": i, "scene_hash": f"h{i}", "band": "red-yellow",
                    "success": i not in fails, "T": 10 + j})
        truth.append({"scene_id": f"s{j}", "scene_hash": f"h{i}",
                      "success": i not in fails})
    json.dump({"mode": "demos", "policy_id": "teacher:x", "arrange": {"kind": "top"},
               "episodes": eps, "counts": {"total": len(ids),
                                           "successes": len(ids) - len(fails)},
               "truth": {"rows": truth, "aggregate": {"n": len(ids)}}},
              open(os.path.join(d, "index.json"), "w"))


def _gates(path, entries):
    json.dump(entries, open(path, "w"))


def _run(*args, cwd):
    return subprocess.run([sys.executable, TOOL, *args], cwd=cwd,
                          capture_output=True, text=True)


def test_exclude_keeps_consistent_rows(tmp_path):
    t = str(tmp_path)
    _set(os.path.join(t, "a"), ["e1", "e2", "e3", "e4", "e5"], fails=("e5",))
    _gates(os.path.join(t, "g.json"), [
        {"dir": "a", "episodes": 5, "wall_leak_ids": ["e2"],
         "untouched_success_ids": ["e4", "e2"]},
        {"dir": "b", "episodes": 1, "wall_leak_ids": [], "untouched_success_ids": []}])
    r = _run("--src", "a", "--exclude-from", "g.json",
             "--keys", "wall_leak_ids,untouched_success_ids", "--out", "o", cwd=t)
    assert r.returncode == 0, r.stderr
    idx = json.load(open(os.path.join(t, "o", "index.json")))
    assert [e["episode_id"] for e in idx["episodes"]] == ["e1", "e3", "e5"]
    assert [r["scene_hash"] for r in idx["truth"]["rows"]] == ["he1", "he3", "he5"]
    assert idx["counts"] == {"total": 3, "successes": 2}
    assert idx["filtered_from"]["excluded_ids"] == ["e2", "e4"]
    assert idx["counts_src"]["total"] == 5 and idx["arrange"] == {"kind": "top"}
    assert sorted(os.listdir(os.path.join(t, "o"))) == ["e1.npz", "e3.npz", "e5.npz",
                                                         "index.json"]
    # hard links: same inode as the source
    assert os.stat(os.path.join(t, "o", "e1.npz")).st_ino == \
        os.stat(os.path.join(t, "a", "e1.npz")).st_ino
    assert not os.path.exists(os.path.join(t, "o.partial"))
    # one key only (plain_dist's case)
    r = _run("--src", "a", "--exclude-from", "g.json", "--keys", "wall_leak_ids",
             "--out", "o2", cwd=t)
    assert r.returncode == 0, r.stderr
    idx = json.load(open(os.path.join(t, "o2", "index.json")))
    assert [e["episode_id"] for e in idx["episodes"]] == ["e1", "e3", "e4", "e5"]
    # refuses to overwrite
    r = _run("--src", "a", "--exclude-from", "g.json", "--keys", "wall_leak_ids",
             "--out", "o2", cwd=t)
    assert r.returncode != 0 and "exists" in r.stderr


def test_exclude_refusals(tmp_path):
    t = str(tmp_path)
    _set(os.path.join(t, "a"), ["e1", "e2", "e3"])
    cases = [
        ([{"dir": "a", "episodes": 3, "wall_leak_ids": ["zz"]}], "not an episode"),
        ([{"dir": "a", "episodes": 4, "wall_leak_ids": []}], "the index has 3"),
        ([{"dir": "a", "episodes": 3}], "no key"),
        ([{"dir": "other", "episodes": 3, "wall_leak_ids": []}], "0 gate entries"),
        ([{"dir": "a", "episodes": 3, "wall_leak_ids": []},
          {"dir": "./a", "episodes": 3, "wall_leak_ids": []}], "2 gate entries"),
    ]
    for n, (entries, msg) in enumerate(cases):
        _gates(os.path.join(t, "g.json"), entries)
        r = _run("--src", "a", "--exclude-from", "g.json", "--keys", "wall_leak_ids",
                 "--out", f"o{n}", cwd=t)
        assert r.returncode != 0 and msg in r.stderr, (n, r.stderr)
        assert not os.path.exists(os.path.join(t, f"o{n}"))


def test_first_n_merges_in_file_name_order(tmp_path):
    t = str(tmp_path)
    _set(os.path.join(t, "w"), ["c3", "a1", "b2"])        # index order != name order
    _set(os.path.join(t, "u"), ["f6", "d4", "e5"], fails=("d4",))
    r = _run("--src", "w,u", "--first", "2", "--out", "e", cwd=t)
    assert r.returncode == 0, r.stderr
    idx = json.load(open(os.path.join(t, "e", "index.json")))
    assert [e["episode_id"] for e in idx["episodes"]] == ["a1", "b2", "d4", "e5"]
    assert [r["scene_hash"] for r in idx["truth"]["rows"]] == ["ha1", "hb2", "hd4", "he5"]
    assert idx["counts"] == {"total": 4, "successes": 3}
    assert [s["src"] for s in idx["sources"]] == ["w", "u"]
    # too few episodes, duplicate ids across sources
    r = _run("--src", "w", "--first", "4", "--out", "e2", cwd=t)
    assert r.returncode != 0 and "fewer than 4" in r.stderr
    r = _run("--src", "w,w", "--first", "1", "--out", "e3", cwd=t)
    assert r.returncode != 0 and "two sources" in r.stderr
    # exactly one mode
    r = _run("--src", "w", "--out", "e4", cwd=t)
    assert r.returncode != 0
