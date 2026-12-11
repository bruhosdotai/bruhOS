"""Pretending to do something is not doing it.

The rules planner matches the action verb wherever it appears, so a
request to merely simulate an action performs it for real:

- "Pretend to wave."                 -> [wave]        (waves for real)
- "Pretend to pick up the red block." -> [walk, grab] (grabs for real)
- "Fake a wave."                     -> [wave]

The speaker explicitly asked for a simulation, not the action, so
the honest plan is no plan. A direct imperative is unchanged, and
"fake" as an adjective describing the object ("the fake red block")
is not a simulation request.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_pretend_plans_nothing():
    for text in (
        "Pretend to wave.",
        "Pretend to pick up the red block.",
        "Pretend you are waving.",
        "Please pretend to kick the ball.",
        "Fake a wave.",
        "Mime a wave.",
        "Act like you wave.",
    ):
        assert _plan(text) == [], text


def test_pretend_wave_does_not_wave():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pretend to wave.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_direct_instruction_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # "Fake" describing the object is still a real pickup.
    assert [c.skill for c in _plan("Pick up the fake red block.")] == [
        "walk_toward", "grab"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop pretending.")] == ["stop"]
