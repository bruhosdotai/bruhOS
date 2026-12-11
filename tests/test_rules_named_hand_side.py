"""A named hand side must not be certified by a hand-less skill.

The rules planner matches the verb and drops which hand was named, so
it performs the action with whichever hand the primitive uses and the
episode reports success:

- "Wave with your left hand."                  -> [wave]
- "Wave your right hand."                      -> [wave]
- "Pick up the red block with your left hand." -> [walk_toward, grab]

The wave and grab skills take no hand argument, so no skill can
express the named side and no plan is the honest answer. This is
disjoint from the two-limb action of open #513 ("both hands" -- the
count; here a single, specific side) and the wrong body part of open
#494 ("wave with your foot" -- a part that cannot wave; here the part
is correct, only its side cannot be honoured). One unnamed hand, a
named foot for kick (which does take a foot argument), and a stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_named_hand_side_plans_nothing():
    for text in (
        "Wave with your left hand.",
        "Wave with your right hand.",
        "Wave your left hand.",
        "Use your left hand to wave.",
        "Pick up the red block with your left hand.",
        "Grab the red block with your right hand.",
        "Take the red block with your left hand.",
    ):
        assert _plan(text) == [], text


def test_left_hand_wave_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave with your left hand.")
    assert not ep.success
    assert body.world.events == []


def test_unnamed_hand_and_named_foot_unchanged():
    assert [c.skill for c in _plan("Wave with your hand.")] == ["wave"]
    assert [c.skill for c in _plan("Wave hello.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Kick the ball with your left foot.")] == [
        "walk_toward", "kick"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
