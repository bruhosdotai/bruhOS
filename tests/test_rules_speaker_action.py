"""An action the speaker assigns to themselves (or to nobody) is not a command.

The rules planner matches the action verb wherever it appears, so a
statement about what the speaker will do -- or an instruction that
nobody act -- makes the robot perform it and report success:

- "I will wave"                        -> [wave]
- "I am going to pick up the red block" -> [walk_toward, grab]
- "Nobody wave"                        -> [wave]   (the opposite)
- "It's my turn to wave"              -> [wave]

Neither sentence instructs this robot, so it gets no plan. This is
not the past-tense/third-party instruction of open #447 ("did you
wave?", "tell him to wave" assign the action to the robot's past or
to a third party; here the speaker claims it, or nobody may do it).
Asking the robot ("I want you to wave", "please wave"), a plain
instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_speaker_or_nobody_action_plans_nothing():
    for text in (
        "I will wave.",
        "I am going to pick up the red block.",
        "I'm going to wave.",
        "I want to wave.",
        "Let me pick up the red block.",
        "It's my turn to wave.",
        "My turn to kick the ball.",
        "Nobody wave.",
        "No one pick up the red block.",
    ):
        assert _plan(text) == [], text


def test_speaker_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("I will wave.")
    assert not ep.success
    assert body.world.events == []


def test_asking_the_robot_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("I want you to wave.")] == ["wave"]
    assert [c.skill for c in _plan("I need you to pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Please wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("I will stop.")] == ["stop"]
