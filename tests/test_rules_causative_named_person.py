"""A causative naming another person must not be performed by the robot.

The rules planner drops the causative verb and the person's name and
performs the embedded action itself, reporting success:

- "Make Alice wave."              -> [wave]
- "Let Alice wave."               -> [wave]
- "Teach Alice to wave."          -> [wave]
- "Have Alice kick the ball."     -> [walk_toward, kick]
- "Get Alice to pick up the red block." -> [walk_toward, grab]

No skill makes another person act, so no plan is the honest answer.
This is disjoint from the relay of open #503 ("tell Alice to wave" --
a message to pass on; here the person is made/allowed/taught to act),
the vocative of open #499 ("Alice, wave"), and the speaker-assigned
action of open #495 ("let me wave"). "Make sure to wave", "let go",
a direct imperative, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_causative_named_person_plans_nothing():
    for text in (
        "Make Alice wave.",
        "Let Alice wave.",
        "Teach Alice to wave.",
        "Have Alice kick the ball.",
        "Get Alice to pick up the red block.",
        "Make Bob stand up.",
        "Let him wave.",
        "Teach Sarah to follow the line.",
    ):
        assert _plan(text) == [], text


def test_make_alice_wave_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Make Alice wave.")
    assert not ep.success
    assert body.world.events == []


def test_direct_instruction_and_idioms_unchanged():
    assert [c.skill for c in _plan("Wave hello.")] == ["wave"]
    assert [c.skill for c in _plan("Make sure to wave.")] == ["wave"]
    assert [c.skill for c in _plan("Let go of the block.")] == ["release"]
    assert [c.skill for c in _plan("Get the red block.")] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
