"""Pins the word logic of research/artifacts/r9n_read.py (R9 #30)."""
import importlib.util
import os
import sys

import pytest

ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "artifacts")
sys.path.insert(0, ART)
SPEC = importlib.util.spec_from_file_location("r9n_read", os.path.join(ART, "r9n_read.py"))
N = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(N)


def mk(g, l, n):
    return {"n": n, "gained": g, "lost": l, "p": N.M.mcnemar_exact(g, l), "points": 100.0 * (g - l) / n}


def test_holds_needs_pooled_p_and_every_seed_higher():
    assert N.set_holds([mk(40, 20, 1080)] * 3)["holds"]
    # pooled strongly significant, but one seed is not higher
    t = N.set_holds([mk(90, 20, 1080), mk(60, 20, 1080), mk(20, 20, 1080)])
    assert t["pooled"]["p"] < 0.01 and not t["holds"]
    # every seed higher but pooled p above 0.01
    t = N.set_holds([mk(12, 9, 1080), mk(11, 9, 1080), mk(10, 9, 1080)])
    assert all(t["each_seed_higher"]) and not t["holds"]
    # significant in the wrong direction never holds
    assert not N.set_holds([mk(20, 60, 1080)] * 3)["holds"]


def test_holds_refuses_fewer_than_three_seeds():
    with pytest.raises(SystemExit):
        N.set_holds([mk(40, 20, 1080)] * 2)


def test_word():
    assert N.word({"dist": True, "top": True}) == "LEARNED CHOOSER HELPS"
    assert N.word({"dist": True, "top": False}) == "PARTIAL"
    assert N.word({"dist": False, "top": True}) == "PARTIAL"
    assert N.word({"dist": False, "top": False}) == "NO"


def test_share():
    assert N.share(mk(59, 31, 1080), mk(69, 17, 1080)) == pytest.approx(28 / 52)
