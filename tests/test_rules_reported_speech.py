"""Reported speech is not a fresh instruction to this robot.

The rules planner matches the action verb inside a report of what
someone else said and performs it now, reporting success:

- "She said wave."                        -> [wave]
- "He told me to wave."                   -> [wave]
- "She told him to pick up the red block." -> [walk_toward, grab]
- "They told us to stand up."             -> [stand_up]
- "He wants me to kick the ball."         -> [walk_toward, kick]

The speaker is reporting an instruction, not giving one. This is not
the third-party imperative of open #447 ("tell him to wave" asks the
robot to relay an order now; here the order was given in the past,
to someone else) or the say/repeat mention of open #455. A greeting,
a direct request and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_reported_speech_plans_nothing():
    for text in (
        "She said wave.",
        "He said to kick the ball.",
        "He told me to wave.",
        "She told him to pick up the red block.",
        "They told us to stand up.",
        "She asked me to wave.",
        "He wants me to kick the ball.",
        "My teacher told me to wave.",
        "She says wave.",
        "He tells me to wave.",
        "She asks me to kick the ball.",
        "He is telling me to wave.",
    ):
        assert _plan(text) == [], text


def test_she_said_wave_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("She said wave.")
    assert not ep.success
    assert body.world.events == []


def test_greeting_request_and_stop_unchanged():
    assert [c.skill for c in _plan("Say hello.")] == ["wave"]
    assert [c.skill for c in _plan("I want you to wave.")] == ["wave"]
    assert [c.skill for c in _plan("Please wave.")] == ["wave"]
    assert [c.skill for c in _plan("Mom said stop.")] == ["stop"]
