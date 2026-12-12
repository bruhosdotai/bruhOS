"""A locative stop ("Stop at the red block.") is a destination, not a bare halt.

Failing-test-first for a reproduced defect: the rules planner's stop branch
claims any instruction containing a stop word, so "Stop at the red block."
plans [stop] and the episode reports success with end reason "stopped" while
the robot never moves. The stop word here leads a locative phrase ("at/by/
near/beside/next to/in front of <target>"): the robot must walk to the
target first and halt there. This is the leading-locative sibling of the
trailing-stop fix (open #246) and the negated-stop fix (open #255), which
cover different shapes.
"""

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody, World


def _plan(text):
    return [(c.skill, c.args) for c in RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])]


@pytest.mark.parametrize("text,target", [
    ("Stop at the red block.", "red_block"),
    ("Stop by the box.", "box"),
    ("Stop near the ball.", "ball"),
    ("Stop next to the box.", "box"),
    ("Stop beside the red block.", "red_block"),
    ("Stop in front of the red block.", "red_block"),
    ("Halt at the red block.", "red_block"),
    ("Freeze near the ball.", "ball"),
    ("Please stop at the red block.", "red_block"),
])
def test_locative_stop_walks_to_the_target_first(text, target):
    assert _plan(text) == [("walk_toward", {"target": target}), ("stop", {})]


@pytest.mark.parametrize("text", [
    "Stop.",
    "Stop walking.",
    "Stop following the line.",
    "Stop at the line.",
    "Stop at the red block and wave.",
])
def test_non_locative_stop_still_halts_in_place(text):
    assert _plan(text) == [("stop", {})]


def test_locative_stop_end_to_end():
    body = SimBody(World.tabletop())
    ep = Runtime(body, RulesPlanner()).run("Stop at the red block.")
    assert ep.success
    assert ep.end_reason == "stopped"
    dist, _ = body.world.relative(body.world.get("red_block"))
    assert dist <= 0.15, f"robot stopped {dist:.2f} m from the red block"
