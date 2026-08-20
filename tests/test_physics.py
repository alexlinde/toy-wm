from toy_wm.world.constants import CONSTANTS
from toy_wm.world.probes import (probe_latch, probe_push, probe_settle,
                                 probe_tunneling)


def test_settle():
    ok, details = probe_settle(CONSTANTS)
    assert ok, details


def test_tunneling():
    ok, details = probe_tunneling(CONSTANTS)
    assert ok, details


def test_push_controllability():
    ok, details = probe_push(CONSTANTS)
    assert ok, details


def test_latch():
    ok, details = probe_latch(CONSTANTS)
    assert ok, details
