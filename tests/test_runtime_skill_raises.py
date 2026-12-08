"""A skill that raises must fail the skill, not kill the episode.

``Runtime._run`` called ``run_skill`` with no guard: if the body raised (e.g. a
hardware fault the body did not convert to ``False``), the exception propagated
out of ``Runtime.run()`` -- the CLI dumped a traceback and the episode never got
a FAILED outcome, a replan chance, or an end_reason. The runtime already treats
a FAILED outcome (replan once, then ``"<skill> failed: ..."``) and already
catches brain failures in ``_plan``; dispatch deserves the same treatment.
The same hole existed in ``_recover``: a raising ``stand_up`` killed the
episode instead of burning one recovery attempt.
"""
from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.brain.base import Planner
from bruhos.runtime import Runtime
from bruhos.schemas import SkillCall
from bruhos.sim.kinematic import SimBody, World


class RaisingForwardBody(SimBody):
    """Sim body whose forward primitive raises, like a motor driver fault."""

    def act(self, primitive: str) -> bool:
        if primitive == "forward":
            raise RuntimeError("motor driver fault")
        return super().act(primitive)


class FlakyForwardBody(SimBody):
    """Raises on the first forward only, then works -- the replan must succeed."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._raised_once = False

    def act(self, primitive: str) -> bool:
        if primitive == "forward" and not self._raised_once:
            self._raised_once = True
            raise RuntimeError("motor driver fault")
        return super().act(primitive)


class RaisingStandUpBody(SimBody):
    """Sim body whose stand-up primitives raise."""

    def act(self, primitive: str) -> bool:
        if primitive in {"stand_up_front", "stand_up_back"}:
            raise RuntimeError("recovery servo fault")
        return super().act(primitive)


class FixedPlanner(Planner):
    name = "fixed"

    def __init__(self, plan):
        self._plan = plan

    def plan(self, instruction, obs, catalog):
        return list(self._plan)


def test_raising_skill_fails_the_skill_not_the_episode():
    ep = Runtime(RaisingForwardBody(), RulesPlanner()).run("Walk toward the red block.")
    assert not ep.success
    assert ep.end_reason == "walk_toward failed: raised RuntimeError: motor driver fault"
    failed = [s for s in ep.steps if s.outcome["status"] == "failed"]
    assert failed and failed[0].call["skill"] == "walk_toward"
    assert "motor driver fault" in failed[0].outcome["detail"]


def test_raising_skill_gets_one_replan_then_succeeds():
    ep = Runtime(FlakyForwardBody(), FixedPlanner(
        [SkillCall("walk_toward", {"target": "red_block"})])).run("Walk toward the red block.")
    assert ep.success, ep.end_reason
    assert ep.end_reason == "completed"
    assert any(s.outcome["status"] == "failed" for s in ep.steps)


def test_raising_stand_up_burns_recovery_budget():
    world = World.tabletop()
    world.fallen, world.fell_forward = True, False
    ep = Runtime(RaisingStandUpBody(world), RulesPlanner()).run("Wave hello.")
    assert not ep.success
    assert ep.end_reason == "fallen, recovery budget exhausted"
    assert ep.recoveries == 3
    assert all(s.outcome["status"] == "failed" for s in ep.steps if s.kind == "recovery")
