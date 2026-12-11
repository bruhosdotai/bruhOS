"""A past-time instruction must not be performed now and certified.

The rules planner matches the action verb and drops the past-time
marker, so it does the action now and the episode reports success for
a time that has already passed:

- "Wave yesterday."                  -> [wave]  (now)
- "Kick the ball yesterday."         -> [walk_toward, kick]
- "Pick up the red block last night." -> [walk_toward, grab]
- "You waved hello yesterday."       -> [wave]  (again, now)

The planner cannot act in the past, so no plan is the honest answer.
This is disjoint from the deferred instruction of open #444
("tomorrow" / "later" -- a future time; here the time is past) and
the past-tense question of open #447 ("did you wave?" -- a question;
here a past-time imperative or statement). A relative clause about
the past ("pick up the block you dropped yesterday") is a present
instruction and stays planned, as do "today", a plain instruction,
and a stop.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_past_time_plans_nothing():
    for text in (
        "Wave yesterday.",
        "Wave hello yesterday.",
        "Kick the ball yesterday.",
        "Pick up the red block last night.",
        "Follow the line yesterday.",
        "Stand up yesterday.",
        "You waved hello yesterday.",
        "Wave last week.",
    ):
        assert _plan(text) == [], text


def test_wave_yesterday_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave yesterday.")
    assert not ep.success
    assert body.world.events == []


def test_present_instruction_unchanged():
    assert [c.skill for c in _plan("Wave today.")] == ["wave"]
    assert [c.skill for c in _plan("Wave hello.")] == ["wave"]
    assert [c.skill for c in _plan(
        "Pick up the block you dropped yesterday.")] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Kick the ball.")] == ["walk_toward", "kick"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
