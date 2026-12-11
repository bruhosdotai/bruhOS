"""An instruction addressed to a named person is not for this robot.

The rules planner drops the vocative name and performs the action
itself, reporting success:

- "Alice, wave."                -> [wave]            (robot waves)
- "Bob, pick up the red block." -> [walk_toward, grab]
- "Mary, kick the ball."        -> [walk_toward, kick]
- "Sarah, stand up."            -> [stand_up]

The comma vocative names who should act, and it is not the robot.
This is not the speaker-action of open #495 ("I will wave" assigns
the action to the speaker; here it is assigned to a named third
person) or the third-party pronoun of open #447 ("tell him to
wave"). Discourse openers ("quickly,", "please,", "now,"), addressing
the robot itself ("robot, wave") and a plain imperative are
unchanged, and a stop still halts immediately.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_vocative_name_plans_nothing():
    for text in (
        "Alice, wave.",
        "Bob, pick up the red block.",
        "Mary, kick the ball.",
        "John, walk to the box.",
        "Sarah, stand up.",
        "Hey Alice, wave.",
        "Wave, Alice.",
        "Emily, wave.",
        "Wave, Lily.",
        "Molly, kick the ball.",
    ):
        assert _plan(text) == [], text


def test_alice_wave_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Alice, wave.")
    assert not ep.success
    assert body.world.events == []


def test_opener_robot_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Quickly, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Please, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Slowly, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Carefully, pick up the red block.")] == [
        "walk_toward", "grab"]
    assert [c.skill for c in _plan("Now, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Robot, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave, please.")] == ["wave"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Alice, stop.")] == ["stop"]
