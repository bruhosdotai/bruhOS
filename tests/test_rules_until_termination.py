"""An "until ..." termination condition is not a single fixed-length run.

The rules planner matches the action verb (or a stop word inside the
until-clause) and drops the condition that was supposed to end the
action:

- "Wave until I say stop."                 -> [stop]        (never waves)
- "Walk toward the red block until ..."    -> [stop]        (never walks)
- "Follow the line until you reach ..."    -> [follow_line] (fixed steps)
- "Hold the red block until I say drop"    -> [release]     (drops it now)

No skill takes a termination condition, and the planner cannot watch
for one, so an instruction with an until-clause gets no plan rather
than the opposite action or a fixed-length run certified as success.
A leading stop ("Stop until I tell you to move") still halts now.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_until_termination_plans_nothing():
    for text in (
        "Wave until I say stop.",
        "Keep waving until I tell you to stop.",
        "Walk toward the red block until I say stop.",
        "Follow the line until you reach the box.",
        "Follow the line until you see the red block.",
        "Hold the red block until I say drop it.",
        "Wave until the box is empty.",
        "Please wave until I say stop.",
    ):
        assert _plan(text) == [], text


def test_wave_until_stop_does_not_certify_success():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave until I say stop.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Follow the line.")] == ["follow_line"]
    assert [c.skill for c in _plan("Walk to the red block.")] == ["walk_toward"]
    # A leading stop is a halt now, until-clause or not.
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
    assert [c.skill for c in _plan("Stop until I tell you to move.")] == ["stop"]
    assert [c.skill for c in _plan("Freeze until I say go.")] == ["stop"]
