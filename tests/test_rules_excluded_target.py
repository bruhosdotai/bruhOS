"""An excluded object must not become the planned target.

Failing-test-first for a reproduced defect: the rules planner picks the
first colour/noun it sees as the target and never looks at exclusion
phrases, so the one object the instruction rules out is the one it
plans for:

- "Pick up any block except the red one." -> walk_toward(red_block), grab
- "Pick up a block other than the red one." -> walk_toward(red_block), grab
- "Pick up a non-red block." -> walk_toward(red_block), grab
- "Put any block except the red one in the box." -> delivers red_block

Run end to end, the robot grabs (or delivers) exactly the excluded
object and the episode reports success. The skill catalog has no
exclusion argument -- ``walk_toward(block)`` resolves to the nearest
block, which may be the excluded one -- so the planner cannot express
"any block but that one". The honest answer is no plan, the same
answer it gives for other instructions it cannot perform.

Boundary: a negated command ("Don't pick up the red block.") is open
PR #354 / #117's branch, not this one; the markers here are the
exclusion phrases (except / other than / besides / anything but /
non-<colour> / isn't / not the <object>), which none of those cover.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_excluded_object_is_not_planned_as_the_target():
    for text in (
        "Pick up any block except the red one.",
        "Pick up a block other than the red one.",
        "Pick up any block besides the red one.",
        "Pick up anything but the red block.",
        "Grab a block, not the red one.",
        "Pick up a non-red block.",
        "Pick up the block that isn't red.",
        "Walk to any block except the red one.",
        "Look at a block other than the red one.",
        "Put any block except the red one in the box.",
    ):
        assert _plan(text) == [], text


def test_excluded_pickup_does_not_grab_in_sim():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up any block except the red one.")
    assert ep.plan == []
    assert ep.end_reason == "no plan for instruction"
    assert ep.success is False
    assert body.world.holding is None
    assert not any(e.startswith("grab:") for e in body.world.events)


def test_plain_instructions_still_plan():
    assert [(c.skill, dict(c.args)) for c in _plan("Pick up the red block.")] == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    assert [(c.skill, dict(c.args)) for c in _plan("Walk to the box.")] == [
        ("walk_toward", {"target": "box"})]
    assert [(c.skill, dict(c.args)) for c in _plan("Stop.")] == [("stop", {})]
