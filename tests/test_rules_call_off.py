import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation


def plan(text):
    return [c.skill for c in RulesPlanner().plan(text, Observation(t=0, frame=0), [])]


@pytest.mark.parametrize("text", [
    "Call off the wave.",
    "Call off the kick.",
    "Put off the wave.",
    "Put off kicking the ball.",
    "Hold off on kicking the ball.",
    "The wave is called off.",
    "Call the wave off.",
    "Call the kick off.",
    "Call it off.",
])
def test_called_off_instruction_plans_nothing(text):
    assert plan(text) == []


@pytest.mark.parametrize("text,want", [
    ("Wave.", ["wave"]),
    ("Kick the ball.", ["walk_toward", "kick"]),
    ("Put the red block in the box.",
     ["detect", "walk_toward", "grab", "walk_toward", "release"]),
    ("Hold the red block.", ["walk_toward", "grab"]),
    ("Stop.", ["stop"]),
])
def test_plain_instruction_unchanged(text, want):
    assert plan(text) == want
