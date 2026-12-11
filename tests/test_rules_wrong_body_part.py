"""An action named with the wrong body part must not be planned as-is.

The rules planner matches the verb and drops the instrument phrase,
so it performs the action with a different body part than the one
named and the episode reports success:

- "Kick the ball with your hand"       -> [walk_toward(ball), kick(foot)]
- "Wave with your foot"                -> [wave]            (hand wave)
- "Pick up the red block with your mouth" -> [walk_toward, grab] (hand)

No skill takes a body-part argument that could honour a hand-kick, a
foot-wave, or a mouth-grab, so the honest answer is no plan. This is
not the named-foot direction of open #486 ("kick with your right foot
to the left" picks which foot; here the named part cannot kick at
all) or the without-constraint of open #470 ("without using your
hand" forbids a means; here a wrong means is prescribed). The
correct body part, a plain instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_wrong_body_part_plans_nothing():
    for text in (
        "Kick the ball with your hand.",
        "Kick the ball with your head.",
        "Kick the ball using your arm.",
        "Wave with your foot.",
        "Wave with your leg.",
        "Pick up the red block with your mouth.",
        "Pick up the red block with your foot.",
        "Grab the red block with your teeth.",
    ):
        assert _plan(text) == [], text


def test_hand_kick_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Kick the ball with your hand.")
    assert not ep.success
    assert body.world.events == []


def test_correct_body_part_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Kick the ball with your foot.")] == [
        "walk_toward",
        "kick",
    ]
    assert [c.skill for c in _plan("Kick the ball with your left foot.")] == [
        "walk_toward",
        "kick",
    ]
    assert [c.skill for c in _plan("Wave with your hand.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block with your hand.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop waving your foot.")] == ["stop"]
