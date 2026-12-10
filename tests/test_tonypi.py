"""TonyPi body: action-group dispatch must run a group exactly once."""

import threading

import pytest

from bruhos.body.tonypi import TonyPiBody


def _body(agc, action_path="/actions"):
    body = TonyPiBody.__new__(TonyPiBody)
    body.actions = {"forward": "walk_forward", "stand": "stand"}
    body.action_path = action_path
    body.agc = agc
    body._lock = threading.Lock()
    body._halted = threading.Event()
    body.holding = None
    return body


def test_internal_type_error_does_not_run_the_action_group_twice():
    calls = []

    class AGC:
        def runActionGroup(self, group, path=None):
            calls.append((group, path))
            raise TypeError("SDK bug after the motion already started")

    with pytest.raises(TypeError, match="SDK bug"):
        _body(AGC()).act("forward")
    assert calls == [("walk_forward", "/actions")]


def test_sdk_without_path_argument_is_called_without_it():
    calls = []

    class AGC:
        def runActionGroup(self, group):
            calls.append(group)

    assert _body(AGC()).act("forward") is True
    assert calls == ["walk_forward"]


def test_sdk_with_path_argument_receives_the_configured_path():
    calls = []

    class AGC:
        def runActionGroup(self, group, path=None):
            calls.append((group, path))

    assert _body(AGC()).act("forward") is True
    assert calls == [("walk_forward", "/actions")]
