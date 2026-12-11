"""A conditional instruction must not be executed unconditionally.

The rules planner matches the action branch and drops the condition,
so it acts whether or not the condition holds and reports success:

- "Wave if the box is empty."                       -> [wave]
- "Pick up the red block only if it is blue."       -> [walk, grab]
- "Put the red block in the box unless it is full." -> [detect, walk,
                                                        grab, walk, release]
- "In case you see a red block, pick it up."        -> [detect] only

The planner cannot evaluate a condition, so a conditional instruction
gets no plan. A polite hedge ("if you can", "if possible") is a plain
request and is unchanged, as is an unconditional instruction; a stop
still halts immediately.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_conditional_instruction_plans_nothing():
    for text in (
        "Wave if the box is empty.",
        "Pick up the red block if you see it.",
        "Pick up the red block only if it is blue.",
        "Unless I say otherwise, wave.",
        "Put the red block in the box unless it is full.",
        "In case you see a red block, pick it up.",
        "Provided that the line is visible, follow it.",
        "As long as the box is open, put the red block in the box.",
    ):
        assert _plan(text) == [], text


def test_conditional_wave_does_not_wave_unconditionally():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave if the box is empty.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_unconditional_and_polite_hedge_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave if you can.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block if possible.")] == [
        "walk_toward", "grab"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop if you see a red block.")] == ["stop"]
