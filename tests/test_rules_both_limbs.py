"""A two-limb action must not be certified as a one-limb action.

The rules planner matches the verb and drops "both", so it performs
the action with one limb and the episode reports success:

- "Kick the ball with both feet." -> [walk_toward, kick(foot=right)]
- "Wave with both hands."         -> [wave]

The kick skill takes a single foot argument (left or right) and the
wave skill is a single wave primitive; no skill argument can express
both limbs, so no plan is the honest answer. This is disjoint from
the wrong body part of open #494 ("kick with your hand" -- a part
that cannot kick at all; here both named parts are the correct ones,
only the count cannot be honoured) and the named-foot direction of
open #486. One correct limb, a plain instruction, and a stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_both_limbs_plans_nothing():
    for text in (
        "Kick the ball with both feet.",
        "Kick with both feet.",
        "Kick the ball with both legs.",
        "Wave with both hands.",
        "Wave both hands.",
        "Wave with both arms.",
        "Use both hands to wave.",
        "Kick the ball with both your feet.",
        "Kick the ball with both of your feet.",
        "Wave with both your hands.",
        "Wave with both of your hands.",
        "Wave both of your arms.",
    ):
        assert _plan(text) == [], text


def test_both_feet_kick_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Kick the ball with both feet.")
    assert not ep.success
    assert body.world.events == []


def test_one_limb_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Kick the ball with your left foot.")] == [
        "walk_toward", "kick"]
    assert [c.skill for c in _plan("Wave with your hand.")] == ["wave"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
