""""Follow <object>" must approach the object, not follow the floor line.

Failing-test-first for a reproduced defect: the rules planner's follow
branch claims any instruction containing "follow", so "Follow the red
block." plans [follow_line] and the episode fails with "no line in view"
even though the red block is on the table in front of the robot. The
instruction names an object; the planner must walk toward that object.
Only a bare line reference ("Follow the line.", "Follow the red line.",
"Follow me.") keeps the floor-line skill. There is no follow-object
skill in the v0.1 whitelist, so walk_toward is the nearest available
skill for an object target.
"""

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody, World


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def _skills(plan):
    return [(c.skill, dict(c.args)) for c in plan]


@pytest.mark.parametrize("text,target", [
    ("Follow the red block.", "red_block"),
    ("Follow the green block.", "green_block"),
    ("Follow the ball.", "ball"),
    ("Follow the yellow ball.", "yellow_ball"),
    ("Follow the box.", "box"),
])
def test_follow_object_walks_toward_it(text, target):
    assert _skills(_plan(text)) == [("walk_toward", {"target": target})]


@pytest.mark.parametrize("text", [
    "Follow the line.",
    "Follow the red line.",
    "Follow me.",
])
def test_follow_line_still_follows_the_line(text):
    assert _skills(_plan(text)) == [("follow_line", {})]


def test_follow_object_reaches_it_in_sim():
    body = SimBody(World.tabletop(line_m=0.0))
    ep = Runtime(body, RulesPlanner()).run("Follow the red block.")
    assert ep.success
    dist, _ = body.world.relative(body.world.get("red_block"))
    assert dist <= 0.15


def test_follow_line_still_works_in_sim():
    body = SimBody(World.tabletop(line_m=0.6))
    ep = Runtime(body, RulesPlanner()).run("Follow the line.")
    assert ep.success
