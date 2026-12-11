"""'Get closer/near/to X' moves the robot toward X; it must not grab X.

The pickup branch treats a bare "get" as "fetch", so a locative "get"
planned walk_toward + grab -- closing the hand on (or failing on) an
object the instruction only asked to approach.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation

OBS = Observation(t=0.0, frame=1)


def plan(text):
    return [str(c) for c in RulesPlanner().plan(text, OBS, [])]


def test_locative_get_walks_without_grabbing():
    for text, target in [
        ("Get closer to the box.", "box"),
        ("Get close to the red block.", "red_block"),
        ("Get near the ball.", "ball"),
        ("Get next to the box.", "box"),
        ("Get beside the red block.", "red_block"),
        ("Get in front of the box.", "box"),
        ("Get behind the box.", "box"),
        ("Get over to the red block.", "red_block"),
        ("Get to the box.", "box"),
        ("Get up close to the box.", "box"),
    ]:
        assert plan(text) == [f"walk_toward(target={target})"], text


def test_get_with_an_object_still_picks_it_up():
    assert plan("Get the red block.") == ["walk_toward(target=red_block)", "grab()"]
    assert plan("Get up.") == ["stand_up()"]


def test_explicit_grab_after_getting_close_still_grabs():
    assert plan("Get closer to the red block and grab it.") == [
        "walk_toward(target=red_block)", "grab()"]
