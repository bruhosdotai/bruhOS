"""Walking halfway to a target is not walking to it.

The rules planner drops the fractional distance and plans a full
approach, so the robot arrives at the target the speaker told it to
stop short of, and the episode reports success:

- "Walk halfway to the red block."  -> [walk_toward red_block] (all the way)
- "Go halfway to the box."          -> [walk_toward box]
- "Walk partway toward the blue block." -> [walk_toward blue_block]

walk_toward takes a target and a stop distance, but the planner
cannot turn "halfway" into metres without knowing the distance, so
a fractional approach gets no plan. A plain approach is unchanged,
and a stop still halts immediately.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_halfway_plans_nothing():
    for text in (
        "Walk halfway to the red block.",
        "Go halfway to the box.",
        "Walk partway toward the blue block.",
        "Move halfway to the ball.",
        "Walk half way to the red block.",
        "Walk half of the way to the red block.",
        "Please walk halfway to the red block.",
    ):
        assert _plan(text) == [], text


def test_halfway_walk_does_not_certify_success():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Walk halfway to the red block.")
    assert not ep.success


def test_plain_approach_unchanged():
    assert [c.skill for c in _plan("Walk to the red block.")] == ["walk_toward"]
    assert [c.skill for c in _plan("Go to the box.")] == ["walk_toward"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop halfway to the red block.")] == ["stop"]
