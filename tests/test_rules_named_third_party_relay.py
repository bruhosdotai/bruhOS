"""An instruction to relay to a named person is not for this robot.

The rules planner drops the relay verb and the person's name and
performs the embedded action itself, reporting success:

- "Tell Alice to wave."                 -> [wave]
- "Ask Bob to pick up the red block."   -> [walk_toward, grab]
- "Remind Sarah to stand up."           -> [stand_up]
- "Tell Alice hello."                   -> [wave]
- "Ask Alice where the red block is."   -> [detect]

No skill relays a message to a person, so no plan is the honest
answer. This is the named-person counterpart of the pronoun relay in
open #447 ("tell him to wave"), the vocative address of open #499
("Alice, wave"), and the reported speech of open #500 ("she told him
to wave" -- past, to someone else; here the speaker asks the robot to
relay an order now). Asking the robot itself, a direct instruction,
and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_named_third_party_relay_plans_nothing():
    for text in (
        "Tell Alice to wave.",
        "Ask Bob to pick up the red block.",
        "Remind Sarah to stand up.",
        "Please tell Mary to kick the ball.",
        "Tell Alice hello.",
        "Ask Alice where the red block is.",
        "Ask Mary if she can wave.",
        "Hey, tell Alice to wave.",
        "Could you tell Alice to wave?",
        "Tell Dr Smith to wave.",
        "Tell Mary Jane to stand up.",
        "Tell Alice wave hello.",
        "Ask Bob kick the ball.",
    ):
        assert _plan(text) == [], text


def test_tell_alice_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Tell Alice to wave.")
    assert not ep.success
    assert body.world.events == []


def test_direct_instruction_and_stop_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Please pick up the red block.")] == [
        "walk_toward", "grab"]
    # The relay target can be the robot itself.
    assert [c.skill for c in _plan("Ask the robot to wave.")] == ["wave"]
    # A stop still halts immediately, whoever it is addressed to.
    assert [c.skill for c in _plan("Tell Bob to stop.")] == ["stop"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
