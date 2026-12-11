"""A how/why explanation question is not an instruction to act.

The rules planner matches the action verb inside the question and
performs it instead of answering:

- "How do you wave?"                    -> [wave]
- "Why did you wave?"                   -> [wave]
- "Show me how to pick up the red block" -> [walk_toward, grab]
- "Explain how to wave"                 -> [wave]

No skill answers a question, so an explanation question gets no plan
rather than the action it asks about. A polite request ("Can you
wave?") and a direct imperative are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_explanation_question_plans_nothing():
    for text in (
        "How do you wave?",
        "Why did you wave?",
        "How would you pick up the red block?",
        "Why do you follow the line?",
        "Show me how to wave.",
        "Explain how to pick up the red block.",
        "Do you know how to wave?",
        "What does wave mean?",
        "Please explain how to kick the ball.",
        "How do you stand up?",
        "Why did you stand up?",
        "How can you wave?",
        "How could you pick up the red block?",
    ):
        assert _plan(text) == [], text


def test_how_do_you_wave_does_not_wave_now():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("How do you wave?")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_polite_request_and_imperative_unchanged():
    assert [c.skill for c in _plan("Can you wave?")] == ["wave"]
    assert [c.skill for c in _plan("Could you pick up the red block?")] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stand up.")] == ["stand_up"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
