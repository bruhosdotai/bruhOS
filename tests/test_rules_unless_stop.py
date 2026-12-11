"""A stop word inside an unless-clause must not hijack the plan.

The stop branch matches "stop" wherever it appears, so the condition
that was supposed to end the action became the whole plan and the
episode reported success without acting:

- "Wave unless I say stop." -> [stop]
- "Pick up the red block unless I say stop." -> [stop]
- "Keep waving unless I say stop." -> [stop]

No skill takes a termination condition and the planner cannot watch
for one, so an unless-stop instruction gets no plan. This is the
residue the conditional guard in open #449 cannot reach (it sits
after the stop branch, so a stop word fires first) and is distinct
from the until-termination of open #451 ("wave until I say stop").
A leading stop ("Stop unless I say go.") is a halt now and stays,
as do a plain instruction and a plain stop.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_unless_stop_plans_nothing():
    for text in (
        "Wave unless I say stop.",
        "Pick up the red block unless I say stop.",
        "Keep waving unless I say stop.",
        "Kick the ball unless I say halt.",
        "Put the red block in the box unless I say freeze.",
    ):
        assert _plan(text) == [], text


def test_unless_stop_episode_does_not_succeed():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave unless I say stop.")
    assert not ep.success


def test_leading_stop_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Stop unless I say go.")] == ["stop"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
