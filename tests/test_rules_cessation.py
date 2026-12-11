"""A cessation ("wave no more") must halt, not perform the action.

The rules planner matches the action verb and drops the cessation
words, so it does the very thing it was told to stop doing and the
episode reports success:

- "Wave no more."   -> [wave]
- "Wave no longer." -> [wave]
- "No longer wave." -> [wave]
- "Kick no more."   -> [kick]

A cessation is a stop instruction for that action, so the honest plan
is [stop] -- the same plan "Stop waving." already gets. This is
disjoint from the negated command of open #354 ("don't wave" /
"never wave" -- a prohibition before the fact; here an ongoing action
is called off) and the cancelled requirement of open #467 ("no need
to wave"). A plain instruction and a plain stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_cessation_plans_a_stop():
    for text in (
        "Wave no more.",
        "Wave no longer.",
        "No longer wave.",
        "No more waving.",
        "Kick no more.",
        "Kick the ball no longer.",
        "Drop it no more.",
        "Follow the line no more.",
        "No longer stand up.",
        "No more standing up.",
        "Stand up no more.",
    ):
        assert [c.skill for c in _plan(text)] == ["stop"], text


def test_wave_no_more_episode_does_not_wave():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave no more.")
    assert "wave" not in body.world.events
    assert ep.success


def test_plain_instruction_and_stop_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave hello.")] == ["wave"]
    assert [c.skill for c in _plan("Kick the ball.")] == ["walk_toward", "kick"]
    assert [c.skill for c in _plan("Stop waving.")] == ["stop"]
    assert [c.skill for c in _plan("Stand up.")] == ["stand_up"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
