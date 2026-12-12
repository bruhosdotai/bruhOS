import threading

import pytest

from bruhos.body.tonypi import TonyPiBody

ACTION_PATH = "/home/pi/TonyPi/ActionGroups"


def make_body(agc, action_path=ACTION_PATH):
    body = TonyPiBody.__new__(TonyPiBody)
    body.actions = {"wave": "wave_group", "stand": "stand_group"}
    body.agc = agc
    body.action_path = action_path
    body._lock = threading.Lock()
    body._halted = threading.Event()
    body.holding = None
    return body


class PathSdk:
    def __init__(self):
        self.calls = []

    def runActionGroup(self, group, path=None):
        self.calls.append((group, path))


class NoPathSdk:
    def __init__(self):
        self.calls = []

    def runActionGroup(self, group):
        self.calls.append(group)


class InternalTypeErrorSdk:
    """Accepts ``path`` but fails inside the SDK, after motion may have started."""

    def __init__(self):
        self.calls = []

    def runActionGroup(self, group, path=None):
        self.calls.append((group, path))
        raise TypeError("servo frame parse failed")


def test_action_path_passed_once():
    agc = PathSdk()
    assert make_body(agc).act("wave") is True
    assert agc.calls == [("wave_group", ACTION_PATH)]


def test_sdk_without_path_parameter_still_works():
    agc = NoPathSdk()
    assert make_body(agc).act("wave") is True
    assert agc.calls == ["wave_group"]


def test_internal_type_error_does_not_rerun_the_action():
    agc = InternalTypeErrorSdk()
    with pytest.raises(TypeError, match="servo frame parse failed"):
        make_body(agc).act("wave")
    assert agc.calls == [("wave_group", ACTION_PATH)]
