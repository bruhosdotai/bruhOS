"""A negated command must not plan the forbidden action.

Failing-test-first for a reproduced defect: the rules planner's verb
branches claim any instruction that contains their trigger words, so
"Don't pick up the red block." plans [walk_toward red_block, grab] and
the episode reports success while the robot grabs the very object it
was told not to touch. The same happens for every other command verb:
"Never kick the ball." kicks it, "Don't stand up." stands up,
"Don't drop the red block." releases it, "Don't put the red block in
the box." delivers it. A negated command is a prohibition, not a
command: the planner now strips the negated verb clause and plans the
rest of the instruction, and returns no plan when nothing remains.
A plain "Pick up the red block." still plans the pickup, and a negated
stop ("Don't stop.") is left to open PR #255, which owns that branch.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody, World


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def _skills(plan):
    return [(c.skill, dict(c.args)) for c in plan]


def test_negated_command_has_no_plan():
    for text in (
        "Don't pick up the red block.",
        "Do not pick up the red block.",
        "Never pick up the red block.",
        "Please don't pick up the red block.",
        "Don't walk to the box.",
        "Never kick the ball.",
        "Don't stand up.",
        "Do not stand up.",
        "Don't grab the ball.",
        "Don't drop the red block.",
        "Don't follow the line.",
        "Don't wave.",
        "Never look at the red block.",
        "Don't put the red block in the box.",
    ):
        assert _plan(text) == [], text


def test_negated_command_then_other_work_still_plans():
    assert _skills(_plan("Don't pick up the red block, just wave.")) == [
        ("wave", {})]
    assert _skills(_plan("Don't walk to the box, pick up the red block instead.")) == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]


def test_plain_command_still_plans():
    assert _skills(_plan("Pick up the red block.")) == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    assert _skills(_plan("Stop.")) == [("stop", {})]


def test_negated_pickup_does_not_grab_in_sim():
    body = SimBody(World.tabletop())
    ep = Runtime(body, RulesPlanner()).run("Don't pick up the red block.")
    assert ep.plan == []
    assert ep.end_reason == "no plan for instruction"
    assert ep.success is False
    assert body.world.holding is None
