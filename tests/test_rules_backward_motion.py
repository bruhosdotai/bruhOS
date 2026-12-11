"""Backward motion must not plan as forward motion.

The rules planner dropped "backwards" / "in reverse", so "Follow the
line backwards." planned follow_line and the episode succeeded by
walking the line forward to its end, and "Walk backwards to the box."
planned walk_toward(box) facing the box. No skill moves the robot
backward, so no plan is the honest answer.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody, World


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_backward_motion_plans_nothing():
    for text in (
        "Follow the line backwards.",
        "Follow the line backward.",
        "Follow the line in reverse.",
        "Walk backwards to the red block.",
        "Walk backward to the box.",
        "Go backwards to the box.",
        "Move backwards toward the red block.",
        "Come backwards to the box.",
        "Walk in reverse to the box.",
        "Move the red block backwards to the box.",
    ):
        assert _plan(text) == [], text


def test_follow_line_backwards_does_not_walk_it_forward():
    world = World.tabletop(line_m=0.6)
    body = SimBody(world)
    ep = Runtime(body, RulesPlanner()).run("Follow the line backwards.")
    assert not ep.success
    assert world.line_m == 0.6
    assert world.x == 0.0


def test_forward_and_back_phrasings_unchanged():
    assert [c.skill for c in _plan("Follow the line.")] == ["follow_line"]
    assert [c.skill for c in _plan("Follow the line forward.")] == ["follow_line"]
    # "Walk back to X" is returning to a place, not walking backward.
    plan = _plan("Walk back to the red block.")
    assert [(c.skill, c.args) for c in plan] == [
        ("walk_toward", {"target": "red_block"})]
    assert _plan("Walk forward to the red block.")
    assert _plan("Put the red block back in the box.")
    # A backward fall is recovered by the stand_up branch, which runs first.
    assert [c.skill for c in _plan("You fell backward. Stand up.")] == ["stand_up"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
