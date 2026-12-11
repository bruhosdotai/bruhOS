"""A compound instruction must not plan only half of it.

The rules planner matches a single intent branch, so the second half of
a two-action instruction is silently dropped (or, when the wave branch
wins, the first half is) and the episode still reports success:

- "Wave and then pick up the red block." -> [wave] (nothing picked up)
- "Pick up the red block and then wave." -> [wave] (nothing picked up)
- "Follow the line and wave."            -> [follow_line]
- "Kick the ball and wave."              -> [walk_toward(ball), kick]
- "Walk to the red block and then to the blue block."
                                          -> [walk_toward(red_block)]

The planner cannot sequence two independent actions in one plan, so no
plan is the honest answer. Sequences the existing branches already
cover in full are unchanged: walking to an object and picking it up is
the pickup plan, and picking an object up and putting it in the box is
the delivery plan.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_compound_instruction_plans_nothing():
    for text in (
        "Wave and then pick up the red block.",
        "Pick up the red block and then wave.",
        "Wave hello and pick up the red block.",
        "Follow the line and wave.",
        "Kick the ball and wave.",
        "Walk to the red block and then to the blue block.",
        "Look at the red block and then the blue block.",
        "Put the red block in the box and wave.",
        "Pick up the red block and follow the line.",
        # "pick it up" is not the literal "pick up" the pickup branch
        # matches, so only the walk was planned.
        "Walk to the red block and pick it up.",
    ):
        assert _plan(text) == [], text


def test_wave_then_pickup_does_not_succeed_without_picking_up():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Wave and then pick up the red block.")
    assert not ep.success
    assert body.world.holding is None


def test_fully_covered_sequences_unchanged():
    # Walk-to + pick-up is exactly the pickup plan.
    plan = _plan("Walk to the red block and pick up the red block.")
    assert [(c.skill, c.args) for c in plan] == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    # Pick-up + put-in-box is exactly the delivery plan.
    plan = _plan("Pick up the red block and put it in the box.")
    assert [c.skill for c in plan] == [
        "detect", "walk_toward", "grab", "walk_toward", "release"]
    # Single actions are unchanged.
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Follow the line.")] == ["follow_line"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop and wave.")] == ["stop"]
