"""`TonyPiBody.act()` must return False on a hardware failure, not raise.

Failing-test-first for a reproduced defect: `act()` only caught the
`TypeError` from the path-kwarg fallback, so any other exception from
`runActionGroup` (a serial glitch, a missing group file, ...) escaped
through `run_skill` and killed the whole episode with a traceback. The
`Body` contract is "returns False if the body could not run it", and the
sim / eliza bodies already do that -- the runtime records FAILED and can
replan only if `act()` returns instead of raising.
"""

import threading

import pytest

from bruhos.body.tonypi import TonyPiBody
from bruhos.brain.base import Planner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation, SkillCall
from bruhos.skills import SkillContext, run_skill


class FakeAGC:
    """Stands in for the Hiwonder ActionGroupControl SDK."""

    def __init__(self, fail_with=None, reject_path=False):
        self.calls: list[tuple[str, dict]] = []
        self.fail_with = fail_with
        self.reject_path = reject_path

    def runActionGroup(self, group, **kw):
        self.calls.append((group, kw))
        if self.reject_path and kw:
            raise TypeError("runActionGroup() takes no keyword argument 'path'")
        if self.fail_with is not None:
            raise self.fail_with


def _body(agc, action_path=None):
    body = TonyPiBody.__new__(TonyPiBody)
    body._halted = threading.Event()
    body._lock = threading.Lock()
    body.actions = {"wave": "wave", "grab": "grab"}
    body.action_path = action_path
    body.agc = agc
    body.holding = None
    body.frame = 0
    body.name = "tonypi"
    body.turn_step_deg = 15.0
    body.observe = lambda: Observation(t=0.0, frame=0)
    return body


def test_act_returns_false_on_hardware_failure():
    body = _body(FakeAGC(fail_with=RuntimeError("serial glitch")))
    assert body.act("wave") is False
    assert body.holding is None


def test_act_returns_false_when_path_fallback_also_fails():
    body = _body(FakeAGC(fail_with=RuntimeError("no such group"), reject_path=True),
                 action_path="/some/path")
    assert body.act("wave") is False


def test_act_still_uses_path_and_falls_back_without_it():
    agc = FakeAGC()
    body = _body(agc, action_path="/some/path")
    assert body.act("wave") is True
    assert agc.calls == [("wave", {"path": "/some/path"})]

    agc = FakeAGC(reject_path=True)
    body = _body(agc, action_path="/some/path")
    assert body.act("wave") is True
    assert agc.calls == [("wave", {"path": "/some/path"}), ("wave", {})]


def test_grab_skill_fails_not_crashes_on_hardware_failure():
    body = _body(FakeAGC(fail_with=RuntimeError("serial glitch")))
    outcome = run_skill(SkillContext(body), SkillCall("grab"))
    assert outcome.status.value == "failed"


class _GrabPlanner(Planner):
    name = "grab-stub"
    version = "0"

    def plan(self, instruction, obs, catalog):
        return [SkillCall("grab")]


def test_episode_survives_hardware_failure():
    body = _body(FakeAGC(fail_with=RuntimeError("serial glitch")))
    ep = Runtime(body, _GrabPlanner()).run("grab")
    assert not ep.success
    assert ep.end_reason.startswith("grab failed")
