"""A desire/intention question must not be executed as a command.

The rules planner matches the action verb inside the question and
performs it, so asking what the robot wants or intends makes it act
and the episode reports success:

- "Do you want to wave?"                        -> [wave]
- "Would you like to pick up the red block?"    -> [walk_toward, grab]
- "Are you going to kick the ball?"             -> [walk_toward, kick]
- "Should you stand up?"                        -> [stand_up]

No skill answers a question, so no plan is the honest answer. This
is disjoint from the ability/permission question of open #485 ("are
you able to wave", "may I wave"), the which/should-I choice of open
#478, and the how/why explanation of open #457. A polite request
("can you wave"), a direct desire statement ("I want you to wave"),
and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_desire_question_plans_nothing():
    for text in (
        "Do you want to wave?",
        "Would you like to pick up the red block?",
        "Are you going to kick the ball?",
        "Should you stand up?",
        "Do you wish to wave?",
        "Would you rather wave or kick the ball?",
        "Hey, do you want to wave?",
        "So, do you want to wave?",
        "Well, would you like to wave?",
        "Robot, do you want to wave?",
        "Hey, should you stand up?",
        "Would you like a kick?",
        "Do you want a wave?",
        "Do you wanna wave?",
        "Would you want to wave?",
        "Are you planning to wave?",
    ):
        assert _plan(text) == [], text


def test_do_you_want_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Do you want to wave?")
    assert not ep.success
    assert body.world.events == []


def test_request_statement_and_stop_unchanged():
    # A polite request is still a request, not a desire question.
    assert [c.skill for c in _plan("Can you wave?")] == ["wave"]
    assert [c.skill for c in _plan("I want you to wave.")] == ["wave"]
    assert [c.skill for c in _plan("Please wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
