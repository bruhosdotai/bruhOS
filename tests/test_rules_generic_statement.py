"""A generic/habitual statement must not be executed as a command.

The rules planner matches the verb and drops the generic subject, so a
statement about what robots/people generally do -- or what a third
party is doing -- makes this robot perform it and report success:

- "Robots wave hello."              -> [wave]
- "People wave to greet each other." -> [wave]
- "A robot waves hello."            -> [wave]
- "He is waving hello."             -> [wave]

No skill answers a statement, so no plan is the honest answer. This is
disjoint from the someone/everyone addressee of open #505 (an
instruction addressed to a group; here nobody is instructed at all),
the reported speech of open #500, and the vocative name of open #499.
A direct imperative and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_generic_statement_plans_nothing():
    for text in (
        "Robots wave hello.",
        "People wave to greet each other.",
        "A robot waves hello.",
        "The robot waves hello.",
        "Robots kick balls.",
        "People usually wave hello.",
        "He is waving hello.",
        "She waves hello every day.",
        "They wave hello.",
        "You always wave hello.",
        "Robots follow the line.",
        "A robot follows the line.",
        "He follows the line.",
        "She is following the line.",
        "They follow the line.",
        "They are following the line.",
        "You always follow the line.",
    ):
        assert _plan(text) == [], text


def test_generic_statement_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Robots wave hello.")
    assert not ep.success
    assert body.world.events == []


def test_direct_instruction_and_stop_unchanged():
    assert [c.skill for c in _plan("Wave hello.")] == ["wave"]
    assert [c.skill for c in _plan("Please wave.")] == ["wave"]
    assert [c.skill for c in _plan("Robot, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Kick the ball.")] == ["walk_toward", "kick"]
    assert [c.skill for c in _plan("Follow the line.")] == ["follow_line"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
