from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=1), [])


def test_floor_line_is_not_a_detectable_target():
    # The line is reported as a LineReading, never as a Detection, so a
    # scan for it can only turn a full revolution and fail. Walking to,
    # looking at, or finding it gets no plan, like other impossible
    # requests; a colour prefix names the same tape.
    for text in ("Walk to the line.", "Go to the red line.", "Look at the line.",
                 "Face the line.", "Find the line."):
        assert _plan(text) == [], text


def test_following_the_line_and_real_targets_still_plan():
    assert [c.skill for c in _plan("Follow the line.")] == ["follow_line"]
    plan = _plan("Walk to the red block.")
    assert [(c.skill, c.args) for c in plan] == [("walk_toward", {"target": "red_block"})]
