"""A question about the past, or an instruction for someone else, is not a command.

The rules planner matches the action verb wherever it appears, so it
executes sentences that never asked the robot to act:

- "Did you wave?"                       -> [wave]        (waves now)
- "Did you pick up the red block?"      -> [walk, grab]  (grabs now)
- "Tell him to wave."                   -> [wave]        (robot waves itself)
- "Tell her to pick up the red block."  -> [walk, grab]

A past-tense question asks about something already done, and
"tell/ask him/her/them to ..." assigns the action to a third party.
Neither is an instruction to this robot, so no plan is the honest
answer. A polite request ("Can you wave?") and a direct imperative
are unchanged, and a stop still halts immediately.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_past_question_and_third_party_plan_nothing():
    for text in (
        "Did you wave?",
        "Didn't you wave?",
        "Did you pick up the red block?",
        "Have you picked up the red block?",
        "Had you kicked the ball?",
        "Tell him to wave.",
        "Tell her to pick up the red block.",
        "Ask them to kick the ball.",
        "Please tell him to follow the line.",
    ):
        assert _plan(text) == [], text


def test_did_you_wave_does_not_wave_now():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Did you wave?")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_direct_request_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Can you wave?")] == ["wave"]
    assert [c.skill for c in _plan("Could you pick up the red block?")] == [
        "walk_toward", "grab"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Did you stop?")] == ["stop"]
