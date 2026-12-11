"""A superlative/ordinal target must not be planned as the nearest object.

Failing-test-first for a reproduced defect: the rules planner drops
selection words it does not know and keeps only colour/noun, so

- "Pick up the farthest block." -> walk_toward(block), grab
- "Pick up the leftmost block." -> walk_toward(block), grab
- "Pick up the second red block." -> walk_toward(red_block), grab

``Observation.find`` resolves a bare noun to the *nearest* match, so
the farthest/leftmost/second object is planned as its opposite and
the episode reports success holding the wrong object. The skill
catalog has no superlative or ordinal argument, and the planner only
sees the current field of view, so it cannot faithfully pick the
farthest or second object either. The honest answer is no plan.

Boundary: "nearest"/"closest" are deliberately not guarded -- nearest
is exactly what ``find`` resolves to, so those instructions already
plan faithfully. A plain "left" is not guarded either ("kick with
your left foot" is a foot, not a selection).
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_superlative_or_ordinal_target_is_not_planned_as_nearest():
    for text in (
        "Pick up the farthest block.",
        "Pick up the furthest block.",
        "Pick up the leftmost block.",
        "Pick up the rightmost block.",
        "Pick up the biggest block.",
        "Pick up the smallest block.",
        "Pick up the second red block.",
        "Pick up the third block.",
        "Walk to the farthest box.",
        "Put the largest block in the box.",
    ):
        assert _plan(text) == [], text


def test_farthest_pickup_does_not_grab_the_nearest_in_sim():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up the farthest block.")
    assert ep.plan == []
    assert ep.end_reason == "no plan for instruction"
    assert ep.success is False
    assert body.world.holding is None
    assert not any(e.startswith("grab:") for e in body.world.events)


def test_nearest_and_plain_instructions_still_plan():
    assert [(c.skill, dict(c.args)) for c in _plan("Pick up the nearest block.")] == [
        ("walk_toward", {"target": "block"}), ("grab", {})]
    assert [(c.skill, dict(c.args)) for c in _plan("Pick up the closest red block.")] == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    assert [(c.skill, dict(c.args)) for c in _plan("Kick the ball with your left foot.")] == [
        ("walk_toward", {"target": "ball", "stop_distance_m": 0.12}),
        ("kick", {"foot": "left"})]
    assert [(c.skill, dict(c.args)) for c in _plan("Stop.")] == [("stop", {})]
