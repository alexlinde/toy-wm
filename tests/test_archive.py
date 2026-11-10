"""archive_runs: manifest, compare logic, push/verify guards (no network)."""
import importlib.util
import io
import json
import subprocess
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parent.parent / "scripts" / "archive_runs.py"
_spec = importlib.util.spec_from_file_location("archive_runs", _p)
ar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ar)


def _tree(root: Path):
    (root / "a" / "b").mkdir(parents=True)
    (root / "top.txt").write_text("hello")
    (root / "a" / "x.pt").write_bytes(b"\x00\x01")
    (root / "a" / "b" / "y.json").write_text("{}")


def _manifest(tmp_path):
    root = tmp_path / "src"
    _tree(root)
    man = ar.build_manifest(root, "nm", "abc", "host", "now")
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(man))
    return root, man, mp


def test_manifest_correctness(tmp_path):
    root, man, _ = _manifest(tmp_path)
    assert man["manifest_schema"] == 1 and man["n_files"] == 3
    assert list(man["files"]) == ["a/b/y.json", "a/x.pt", "top.txt"]
    assert man["total_bytes"] == 5 + 2 + 2
    import hashlib
    assert man["files"]["top.txt"] == {"sha256": hashlib.sha256(b"hello").hexdigest(), "bytes": 5}
    assert man["source_root"] == str(root.resolve())


def test_symlink_errors(tmp_path):
    root = tmp_path / "s"
    _tree(root)
    (root / "ln").symlink_to(root / "top.txt")
    with pytest.raises(RuntimeError, match="symlink"):
        ar.scan_tree(root)


def test_compare_mixed():
    f = lambda s, b=1: {"sha256": s, "bytes": b}
    exp = {"a": f("1"), "b": f("2"), "c": f("3"), "d": f("4")}
    act = {"a": f("1"), "b": f("X"), "c": f("3", 9), "e": f("5")}
    d = ar.compare_files(exp, act)
    assert d == {"missing": ["d"], "extra": ["e"], "mismatched": ["b", "c"]}
    assert not ar.is_clean(d)
    assert ar.is_clean(ar.compare_files(exp, dict(exp)))


def test_version_selection():
    assert ar.next_version([]) == 0
    assert ar.next_version(["gs://b/p/n/v0/", "gs://b/p/n/v2/", "gs://b/p/n/v10/"]) == 11


class FakeRun:
    def __init__(self, listings):
        self.listings, self.calls = listings, []

    def __call__(self, args, cwd):
        self.calls.append((args, cwd))
        if args[:2] == ["storage", "ls"]:
            out = self.listings.get(args[2], [])
            if not out:
                return subprocess.CompletedProcess(args, 1, "", "One or more URLs matched no objects")
            return subprocess.CompletedProcess(args, 0, "\n".join(out), "")
        return subprocess.CompletedProcess(args, 0, "", "")


def test_push_dry_run_and_version(tmp_path):
    _, _, mp = _manifest(tmp_path)
    run = FakeRun({"gs://B/P/nm/": ["gs://B/P/nm/v0/", "gs://B/P/nm/v1/"]})
    out = io.StringIO()
    assert ar.cmd_push(run, mp, "B", "P", True, out) == 0
    assert "version: v2" in out.getvalue()
    assert all(c[0][:2] == ["storage", "ls"] for c in run.calls)


def test_push_refuses_nonempty(tmp_path):
    _, _, mp = _manifest(tmp_path)
    run = FakeRun({"gs://B/P/nm/": ["gs://B/P/nm/v0/"], "gs://B/P/nm/v1/": ["gs://B/P/nm/v1/junk"]})
    run.listings["gs://B/P/nm/"] = ["gs://B/P/nm/v0/"]
    # force collision: pretend v1 chosen but non-empty
    run.listings["gs://B/P/nm/v1/"] = ["gs://B/P/nm/v1/junk"]
    with pytest.raises(RuntimeError, match="non-empty"):
        ar.cmd_push(run, mp, "B", "P", False, io.StringIO())
    assert not any(c[0][:2] == ["storage", "cp"] for c in run.calls)


def test_push_refuses_hash_mismatch(tmp_path):
    root, _, mp = _manifest(tmp_path)
    (root / "top.txt").write_text("HELLO")
    run = FakeRun({})
    with pytest.raises(RuntimeError, match="mismatch"):
        ar.cmd_push(run, mp, "B", "P", False, io.StringIO())
    assert not any(c[0][:2] == ["storage", "cp"] for c in run.calls)


def test_push_uploads_manifest_last_and_preserves_paths(tmp_path):
    root, _, mp = _manifest(tmp_path)
    run = FakeRun({})
    ar.cmd_push(run, mp, "B", "P", False, io.StringIO())
    cps = [c for c in run.calls if c[0][:2] == ["storage", "cp"]]
    assert cps[-1][0][-1] == "gs://B/P/nm/v0/MANIFEST.json"
    assert all("--no-clobber" in c[0] for c in cps)
    dests = {c[0][-1]: c[0][3:-1] for c in cps[:-1]}
    assert dests["gs://B/P/nm/v0/a/b/"] == ["a/b/y.json"]
    assert dests["gs://B/P/nm/v0/"] == ["top.txt"]
    assert all(c[1] == str(root) for c in cps[:-1])


def test_verify_logic(tmp_path):
    _, man, _ = _manifest(tmp_path)

    def make_run(mutate):
        def run(args, cwd):
            d = Path(args[-1])
            _tree(d)
            (d / "MANIFEST.json").write_text(json.dumps(man))
            mutate(d)
            return subprocess.CompletedProcess(args, 0, "", "")
        return run

    out = io.StringIO()
    assert ar.cmd_verify(make_run(lambda d: None), "B", "P", "nm", "v0", tmp_path / "d1", out) == 0
    assert "verified 3/3 files" in out.getvalue()

    def bad(d):
        (d / "a" / "x.pt").unlink()
        (d / "top.txt").write_text("zzzzz")
        (d / "extra.bin").write_text("e")
    out = io.StringIO()
    assert ar.cmd_verify(make_run(bad), "B", "P", "nm", "v0", tmp_path / "d2", out) == 1
    s = out.getvalue()
    assert "missing: a/x.pt" in s and "extra: extra.bin" in s and "mismatched: top.txt" in s

    (tmp_path / "d3").mkdir()
    (tmp_path / "d3" / "f").write_text("x")
    with pytest.raises(RuntimeError, match="non-empty"):
        ar.cmd_verify(make_run(lambda d: None), "B", "P", "nm", "v0", tmp_path / "d3", io.StringIO())
