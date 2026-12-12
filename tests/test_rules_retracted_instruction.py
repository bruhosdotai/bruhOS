import pytest

from bruhos.brain import make_planner
from bruhos.schemas import Observation


def _plan(text):
    return [c.skill for c in make_planner("rules").plan(text, Observation(t=0.0, frame=0), [])]


@pytest.mark.parametrize("text", [
    "Wave. Never mind.",
    "Kick the ball, forget it.",
    "Never mind the wave.",
    "Forget about the wave.",
    "Ignore that instruction to kick the ball.",
    "Disregard the wave.",
    "Scratch that, forget the kick.",
    "Ignore that instruction to put the red block in the box.",
    "Ignore that instruction to bring the red block to the box.",
    "Ignore that instruction to throw the red block in the box.",
])
def test_retracted_instruction_plans_nothing(text):
    assert _plan(text) == []


@pytest.mark.parametrize("text,want", [
    ("Wave.", ["wave"]),
    ("Kick the ball.", ["walk_toward", "kick"]),
    ("Forget the ball and wave.", ["wave"]),
    ("Stop.", ["stop"]),
    ("Put the red block in the box.", ["detect", "walk_toward", "grab", "walk_toward", "release"]),
])
def test_unretracted_instruction_unchanged(text, want):
    assert _plan(text) == want
