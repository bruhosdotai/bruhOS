"""A mid-sentence negation must not plan the forbidden action.

Failing-test-first for a reproduced defect: the rules planner only
guards a negation at the start of the instruction (open PR #354),
so a prohibition after a comma / "but" / "and" is planned as a
command instead:

- "Walk to the box, don't kick the ball." plans
  [walk_toward ball, kick] -- the robot walks to the ball and kicks
  the very thing it was told not to kick, instead of the box.
- "Pick up the red block, but do not kick it." plans [kick] -- the
  pickup is dropped entirely and the forbidden kick runs instead.

A negated clause after a clause boundary must be stripped before
planning, and the rest of the instruction planned as normal. A
leading negation ("Don't kick the ball.") is #354's branch, not this
PR's, so it is deliberately not asserted here.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def _skills(plan):
    return [(c.skill, dict(c.args)) for c in plan]


def test_mid_sentence_negation_is_not_planned():
    assert _skills(_plan("Walk to the box, don't kick the ball.")) == [
        ("walk_toward", {"target": "box"})]
    assert _skills(_plan("Go to the box and never kick the ball.")) == [
        ("walk_toward", {"target": "box"})]
    assert _skills(_plan("Pick up the red block, but do not kick it.")) == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]


def test_mid_sentence_negation_keeps_the_other_command():
    assert _skills(_plan("Kick the ball, don't drop it.")) == [
        ("walk_toward", {"target": "ball", "stop_distance_m": 0.12}),
        ("kick", {"foot": "right"})]
    plan = _skills(_plan("Put the red block in the box, don't wave."))
    assert ("wave", {}) not in plan
    assert plan[0] == ("detect", {"target": "red_block"})


def test_plain_commands_still_plan():
    assert _skills(_plan("Walk to the box.")) == [
        ("walk_toward", {"target": "box"})]
    assert _skills(_plan("Kick the ball.")) == [
        ("walk_toward", {"target": "ball", "stop_distance_m": 0.12}),
        ("kick", {"foot": "right"})]


def test_mid_sentence_negation_does_not_kick_at_runtime():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Walk to the box, don't kick the ball.")
    assert ep.success
    assert not any(s.call["skill"] == "kick" for s in ep.steps)
    assert not any(e.startswith("kicked:") for e in body.world.events)
