"""A deferred or conditional instruction must not run immediately.

The rules planner matches the action branch and drops the timing, so a
"later" instruction executes now and the episode reports success:

- "Pick up the red block tomorrow."     -> [walk_toward, grab] (now)
- "Wave in five minutes."               -> [wave]              (now)
- "When I say go, pick up the red block." -> [walk_toward, grab] (before "go")

The planner cannot schedule or wait for a trigger, so no plan is the
honest answer. Immediate instructions are unchanged -- including the
"in the box" delivery phrasing -- and a stop still halts immediately.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_deferred_instruction_plans_nothing():
    for text in (
        "Pick up the red block tomorrow.",
        "Pick up the red block later.",
        "Wave in five minutes.",
        "Pick up the red block in 5 minutes.",
        "Wave tonight.",
        "Pick up the red block next week.",
        "When I say go, pick up the red block.",
        "Pick up the red block when I say go.",
        "When the light turns green, wave.",
        "Pick up the red block after I leave.",
    ):
        assert _plan(text) == [], text


def test_tomorrow_pickup_does_not_run_now():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Pick up the red block tomorrow.")
    assert not ep.success
    assert body.world.holding is None


def test_immediate_instruction_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # "in the box" is a destination, not a delay.
    assert [c.skill for c in _plan("Put the red block in the box.")] == [
        "detect", "walk_toward", "grab", "walk_toward", "release"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop tomorrow.")] == ["stop"]
