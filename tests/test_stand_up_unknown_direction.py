"""A sim fall with unknown direction must still be recoverable.

``World(fallen=True)`` leaves ``fell_forward`` at its default None. The old
``_stand_up`` rejected both directions for that state, so ``stand_up`` always
failed and ``Runtime._recover`` burned the whole recovery budget on a robot
that was never broken — only its fall direction was unrecorded.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import SkillCall, Status
from bruhos.sim.kinematic import SimBody, World
from bruhos.skills import SkillContext, run_skill


def test_stand_up_recovers_from_a_fall_of_unknown_direction():
    body = SimBody(World(fallen=True))  # fell_forward defaults to None
    out = run_skill(SkillContext(body), SkillCall("stand_up"))
    assert out.status is Status.OK
    assert "stood_up" in body.world.events
    assert not body.world.fallen


def test_stand_up_still_picks_the_matching_direction_when_known():
    for fell_forward, via in ((True, "stand_up_front"), (False, "stand_up_back")):
        body = SimBody(World(fallen=True, fell_forward=fell_forward))
        out = run_skill(SkillContext(body), SkillCall("stand_up"))
        assert out.status is Status.OK
        assert out.data["via"] == via


def test_runtime_recovers_from_an_initial_fall_of_unknown_direction():
    body = SimBody(World(fallen=True))
    ep = Runtime(body, RulesPlanner()).run("Stand up.")
    assert ep.success, ep.end_reason
    assert "stood_up" in body.world.events
