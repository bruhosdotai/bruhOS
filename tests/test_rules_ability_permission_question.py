"""An ability/permission question must not be executed as a command.

The rules planner matches the action verb inside the question and
performs it, so asking whether the robot can act -- or whether the
speaker may -- makes the robot act, and the episode reports success:

- "Are you able to wave?" -> [wave]
- "May I pick up the red block?" -> walk_toward(red_block), grab
- "Can I kick the ball?" -> walk_toward(ball), kick

No skill answers a question, so an ability/permission question gets
no plan. This is not the how/why explanation question of open #457,
the which/should-I choice question of open #478, or the past-tense
question of open #447. A polite request to the robot ("Can you
wave?"), permission granted to the robot ("You may wave."), a plain
instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_ability_permission_question_plans_nothing():
    for text in (
        "Are you able to wave?",
        "Are you able to pick up the red block?",
        "Are you allowed to wave?",
        "Is it possible for you to wave?",
        "May I pick up the red block?",
        "Can I kick the ball?",
        "Am I allowed to wave?",
    ):
        assert _plan(text) == [], text


def test_may_i_episode_grabs_nothing():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("May I pick up the red block?")
    assert not ep.success
    assert not body.world.holding


def test_request_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Can you wave?")] == ["wave"]
    assert [c.skill for c in _plan("You may wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
