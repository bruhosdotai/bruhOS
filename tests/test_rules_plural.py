from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation


def _plan(text):
    return [str(c) for c in RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])]


def test_plural_nouns_resolve_like_singular():
    assert _plan("Walk to the boxes.") == ["walk_toward(target=box)"]
    assert _plan("Go to the bins.") == ["walk_toward(target=box)"]
    assert _plan("Find the blocks.") == ["detect(target=block)"]
    assert _plan("Grab the cubes.") == ["walk_toward(target=block)", "grab()"]
    assert _plan("Look at the balls.") == ["look_at(target=ball)"]


def test_plural_ball_is_walked_to_before_kicking():
    assert _plan("Kick the balls.") == [
        "walk_toward(target=ball, stop_distance_m=0.12)", "kick(foot=right)"]


def test_plural_box_is_a_delivery_destination():
    assert _plan("Put the red block in the boxes.") == [
        "detect(target=red_block)", "walk_toward(target=red_block)", "grab()",
        "walk_toward(target=box)", "release()"]


def test_singular_nouns_unchanged():
    assert _plan("Walk to the box.") == ["walk_toward(target=box)"]
    assert _plan("Kick the ball.") == [
        "walk_toward(target=ball, stop_distance_m=0.12)", "kick(foot=right)"]
