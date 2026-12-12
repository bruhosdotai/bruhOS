"""'Away from X' must not plan motion toward (or facing) X.

The whitelist has no retreat/turn-away skill, so the rules planner must
refuse these instructions instead of dropping the word "away" and
planning the exact opposite of what was asked.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation

OBS = Observation(t=0.0, frame=1)


def plan(text):
    return [str(c) for c in RulesPlanner().plan(text, OBS, [])]


def test_away_from_is_not_planned_as_toward():
    for text in [
        "Walk away from the box.",
        "Go away from the red block.",
        "Move away from the red block.",
        "Walk slowly away from the box.",
        "Get away from the box.",
    ]:
        assert plan(text) == [], text


def test_away_from_is_not_planned_as_facing():
    for text in [
        "Look away from the box.",
        "Face away from the box.",
        "Turn away from the box.",
    ]:
        assert plan(text) == [], text


def test_toward_and_look_at_still_plan():
    assert plan("Walk to the box.") == ["walk_toward(target=box)"]
    assert plan("Look at the box.") == ["look_at(target=box)"]


def test_away_as_result_still_plans():
    # "away" describing where the object ends up is not a retreat order.
    assert plan("Take the red block away from the box.") == [
        "walk_toward(target=red_block)", "grab()"]
    assert plan("Kick the ball away.") == [
        "walk_toward(target=ball, stop_distance_m=0.12)", "kick(foot=right)"]
    assert plan("Put the red block away in the box.") == [
        "detect(target=red_block)", "walk_toward(target=red_block)", "grab()",
        "walk_toward(target=box)", "release()"]
