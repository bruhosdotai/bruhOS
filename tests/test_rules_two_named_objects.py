"""Two named objects must not be planned as only the first one.

The rules planner resolves a single target, so the second named object
is silently dropped and the episode still reports success:

- "Pick up the red block and the blue block." -> [walk_toward(red), grab]
- "Put the red block and the blue block in the box."
                                              -> delivers only the red one
- "Walk to the red block and the blue block." -> [walk_toward(red)]

One grab cannot hold two objects and the planner cannot sequence two
deliveries, so no plan is the honest answer. This is distinct from the
compound-instruction guard (#438): there is no second verb here, only a
second named target. A single named object -- including a delivery
whose destination is the box -- is unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_two_named_objects_plan_nothing():
    for text in (
        "Pick up the red block and the blue block.",
        "Pick up the red and blue blocks.",
        "Put the red block and the blue block in the box.",
        "Walk to the red block and the blue block.",
        "Look at the red block and the blue block.",
        "Find the red block and the blue block.",
        "Kick the yellow ball and the red ball.",
    ):
        assert _plan(text) == [], text


def test_two_block_delivery_does_not_succeed_with_one():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Put the red block and the blue block in the box.")
    assert not ep.success
    assert not any(e.startswith("in_box:") for e in body.world.events)


def test_single_named_object_unchanged():
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    assert [c.skill for c in _plan("Put the red block in the box.")] == [
        "detect", "walk_toward", "grab", "walk_toward", "release"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
