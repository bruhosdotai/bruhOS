"""A cancelled or not-required action must not be performed.

The rules planner matches the action verb and drops the words that
withdraw the requirement, so it does the very thing that was just
called off — and the episode reports success:

- "No need to wave"               -> [wave]
- "Cancel the wave"               -> [wave]
- "You do not have to kick the ball" -> [walk_toward, kick]

This is not the negated command of open #354 ("don't wave" — a
prohibition): here the speaker withdraws the requirement itself, so
there is nothing left to plan. A plain instruction and a stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_cancelled_instruction_plans_nothing():
    for text in (
        "No need to wave.",
        "Cancel the wave.",
        "The wave is cancelled.",
        "You do not have to wave.",
        "You don't have to kick the ball.",
        "It is not necessary to pick up the red block.",
        "You need not wave.",
        "No need to pick up the red block.",
    ):
        assert _plan(text) == [], text


def test_no_need_to_wave_does_not_wave():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("No need to wave.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
