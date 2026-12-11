"""A "do you want me to ...?" question assigns the action to the speaker.

The rules planner matches the action verb inside the question and
performs it itself, so asking whether the speaker should act makes
the robot act and the episode reports success:

- "Do you want me to wave?"                    -> [wave]
- "Do you want me to pick up the red block?"   -> [walk_toward, grab]
- "Would you like me to kick the ball?"        -> [walk_toward, kick]

No skill answers a question, and the action on offer is the
speaker's (or a third party's), not the robot's, so no plan is the
honest answer. This is disjoint from the desire question about the
robot itself in open #504 ("do you want to wave" -- the robot is the
would-be actor; here "me/us/him/her/them" is), from the speaker
statement of open #495 ("I will wave"), and from the should-I choice
of open #478. Asking the robot to act ("I want you to wave", "can
you wave"), a plain instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_want_me_to_question_plans_nothing():
    for text in (
        "Do you want me to wave?",
        "Do you want me to pick up the red block?",
        "Would you like me to kick the ball?",
        "Do you wish me to stand up?",
        "Hey, do you want me to wave?",
        "Would you like us to wave?",
        "Do you want him to wave?",
        "Do you really want me to wave?",
        "Would you please like me to wave?",
        "Do you actually wish me to stand up?",
    ):
        assert _plan(text) == [], text


def test_want_me_to_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Do you want me to wave?")
    assert not ep.success
    assert body.world.events == []


def test_request_to_robot_and_stop_unchanged():
    assert [c.skill for c in _plan("I want you to wave.")] == ["wave"]
    assert [c.skill for c in _plan("Can you wave?")] == ["wave"]
    assert [c.skill for c in _plan("Please wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
