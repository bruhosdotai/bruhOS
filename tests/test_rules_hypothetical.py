"""A hypothetical ("suppose you wave") is not an instruction to act.

The rules planner matches the action verb inside a hypothetical and
performs it for real:

- "Suppose you wave"             -> [wave]
- "What if you wave?"            -> [wave]
- "In theory, pick up the block" -> [walk_toward, grab]

A hypothetical asks the speaker to consider a scenario, not to run
it, so it gets no plan. This is not the pretend/simulation request
of open #452 ("pretend to wave" — act it out) or the how/why
explanation question of open #457: here nothing is asked to be
performed or explained at all. A direct imperative and a stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_hypothetical_plans_nothing():
    for text in (
        "Suppose you wave.",
        "Imagine you wave.",
        "What if you wave?",
        "What would happen if you wave?",
        "Hypothetically, wave.",
        "In theory, pick up the red block.",
        "Theoretically, kick the ball.",
        "For the sake of argument, wave.",
    ):
        assert _plan(text) == [], text


def test_suppose_you_wave_does_not_wave():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Suppose you wave.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_direct_instruction_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
