""" "Around/past X" asks the robot to bypass X; the whitelist has no bypass
skill, so the rules planner must not plan walk_toward(X) -- approaching and
stopping at the very obstacle it was told to go around or past.
"""

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation


def _skills(instruction: str) -> list[tuple[str, dict]]:
    plan = RulesPlanner().plan(instruction, Observation(t=0.0, frame=0), [])
    return [(c.skill, c.args) for c in plan]


@pytest.mark.parametrize("instruction", [
    "Go around the box.",
    "Walk around the red block.",
    "Come around the box.",
    "Move around the box.",
    "Go past the box.",
    "Walk past the red block.",
    "Go around the side of the box.",
    "Move past the red block to the box.",
    "Go around the box and pick up the red block.",
    "Go straight past the box.",
    "Walk right past the box.",
])
def test_around_or_past_an_object_is_not_planned_as_walking_toward_it(instruction):
    assert _skills(instruction) == []


@pytest.mark.parametrize("instruction,expected", [
    ("Go to the box.", [("walk_toward", {"target": "box"})]),
    ("Walk to the red block.", [("walk_toward", {"target": "red_block"})]),
    ("Look around.", [("detect", {})]),
    ("Go around and pick up the red block.",
     [("walk_toward", {"target": "red_block"}), ("grab", {})]),
    ("Pick up the red block and go around the box.",
     [("walk_toward", {"target": "red_block"}), ("grab", {})]),
    ("Pick up the red block.", [("walk_toward", {"target": "red_block"}), ("grab", {})]),
])
def test_other_instructions_plan_as_before(instruction, expected):
    assert _skills(instruction) == expected
