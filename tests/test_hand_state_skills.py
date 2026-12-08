"""grab/release must consult the observed hand state, not just act().

Failing-test-first for a reproduced defect: on the sim, ``release`` with an
empty hand fails ("hand empty") and ``grab`` with a full hand fails
("hand full"), because ``SimBody.act()`` refuses the no-op. But
``TonyPiBody`` / ``ElizaBridgeBody`` return ``True`` whenever the action
group exists -- they cannot know whether the hand was empty or full -- so
the same skills report success for a no-op on hardware:

- ``release`` with an empty hand returns OK "released None" and even runs
  the release action group;
- ``grab`` with a full hand returns OK "holding object" and runs the grab
  group again.

That is a false success in the trace (and in an eval run on hardware: a
bare "Drop it" with an empty hand ends the episode "completed"), and the
runtime never gets the FAILED outcome it needs to replan. The skills
already observe the hand state -- ``release`` reads it as ``before`` --
so they must fail fast on the observed state before acting, the same way
the sim does. A fall is still reported first, so a fallen robot keeps the
FALLEN outcome the runtime needs to recover.
"""

import pytest

from bruhos.body.base import Body
from bruhos.schemas import Imu, Observation, SkillCall, Status
from bruhos.sim.kinematic import SimBody, World, WorldObject
from bruhos.skills import SkillContext, run_skill


class AlwaysRunsBody(Body):
    """Mimics TonyPi / Eliza: act() returns True whenever the group exists.

    The body tracks the hand itself ("object" / None) but cannot refuse a
    no-op: release runs with an empty hand, grab runs with a full hand.
    """

    name = "always-runs"

    def __init__(self, holding=None, fallen=False):
        self._holding = holding
        self._fallen = fallen
        self.acted: list[str] = []

    def observe(self):
        return Observation(t=0, frame=0, imu=Imu(fallen=self._fallen), holding=self._holding)

    def act(self, primitive):
        self.acted.append(primitive)
        if primitive == "grab":
            self._holding = "object"
        elif primitive == "release":
            self._holding = None
        return True

    def halt(self):
        pass


def _run(body, skill, args=None):
    return run_skill(SkillContext(body), SkillCall(skill, args or {}))


def test_release_with_empty_hand_fails_without_acting():
    body = AlwaysRunsBody(holding=None)
    out = _run(body, "release")
    assert out.status is Status.FAILED
    assert out.detail == "hand empty"
    assert body.acted == []


def test_release_while_holding_succeeds():
    body = AlwaysRunsBody(holding="red_block")
    out = _run(body, "release")
    assert out.status is Status.OK
    assert out.data == {"released": "red_block"}
    assert body.acted == ["release"]


def test_grab_with_full_hand_fails_without_acting():
    body = AlwaysRunsBody(holding="red_block")
    out = _run(body, "grab")
    assert out.status is Status.FAILED
    assert out.detail == "hand full"
    assert body.acted == []


def test_grab_with_empty_hand_succeeds():
    body = AlwaysRunsBody(holding=None)
    out = _run(body, "grab")
    assert out.status is Status.OK
    assert body.acted == ["grab"]


def test_release_while_fallen_reports_fallen_not_hand_empty():
    body = AlwaysRunsBody(holding=None, fallen=True)
    out = _run(body, "release")
    assert out.status is Status.FALLEN
    assert body.acted == []


def test_grab_while_fallen_reports_fallen_not_hand_full():
    body = AlwaysRunsBody(holding="red_block", fallen=True)
    out = _run(body, "grab")
    assert out.status is Status.FALLEN
    assert body.acted == []


def _sim_with_block_in_reach():
    world = World(objects=[WorldObject("block", "red", 0.1, 0.0)])
    return SimBody(world)


def test_sim_release_empty_hand_still_fails():
    assert _run(_sim_with_block_in_reach(), "release").status is Status.FAILED


def test_sim_grab_full_hand_still_fails():
    body = _sim_with_block_in_reach()
    assert _run(body, "grab").status is Status.OK
    out = _run(body, "grab")
    assert out.status is Status.FAILED
    assert out.detail == "hand full"


def test_sim_release_after_grab_still_succeeds():
    body = _sim_with_block_in_reach()
    assert _run(body, "grab").status is Status.OK
    out = _run(body, "release")
    assert out.status is Status.OK
    assert out.data == {"released": "red_block"}
