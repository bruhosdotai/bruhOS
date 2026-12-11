"""A command word used as a noun is not a command.

The rules planner matches the command word inside a compound noun or
a statement of fact and performs it:

- "There is a stop sign."        -> [stop]     (halts, success)
- "A drop of water fell."       -> [release]
- "Stand-up comedy is funny."   -> [stand_up]
- "The wave was big."           -> [wave]
- "The kick was strong."        -> [kick]

"Stop sign", "stand-up comedy" and "a drop of ..." name things, and
"the wave was ..." states a fact; neither instructs the robot. This
is not the locative stop of open #292 ("stop at the red block" is a
destination) or the word mention of open #490 (spelling/defining a
word). A real instruction around the compound ("pick up the red
block near the stop sign") and plain imperatives are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_noun_statement_plans_nothing():
    for text in (
        "There is a stop sign.",
        "The red block is near the stop sign.",
        "The stop sign is red.",
        "Walk to the stop sign.",
        "A drop of water fell.",
        "Stand-up comedy is funny.",
        "The wave was big.",
        "A wave crashed.",
        "That is a wave.",
        "The kick was strong.",
        "The drop zone is over there.",
        "The wave pool is big.",
        "The kick drum is loud.",
    ):
        assert _plan(text) == [], text


def test_stop_sign_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("There is a stop sign.")
    assert not ep.success
    assert body.world.events == []


def test_real_instruction_and_imperatives_unchanged():
    assert [c.skill for c in _plan("Pick up the red block near the stop sign.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Do the wave.")] == ["wave"]
    assert [c.skill for c in _plan("Kick the ball.")] == ["walk_toward", "kick"]
    assert [c.skill for c in _plan("Stand up.")] == ["stand_up"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
