"""An explicit duration must not be planned as a single fixed-length run.

The rules planner matches one intent branch and drops the duration, so
the episode reports success after one fixed-length primitive:

- "Wave for ten seconds."            -> [wave]        (one wave)
- "Follow the line for one minute."  -> [follow_line] (one pass)
- "Hold the red block for 30 seconds." -> [walk, grab]

No skill takes a duration argument, so the planner cannot honor an
explicit "for <length>" and no plan is the honest answer. A vague or
brief span ("for a moment", "for a second") and an instruction with no
duration are unchanged, and a stop still halts immediately.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_explicit_duration_plans_nothing():
    for text in (
        "Wave for ten seconds.",
        "Wave for 10 seconds.",
        "Wave for a minute.",
        "Wave for half a minute.",
        "Follow the line for one minute.",
        "Follow the line for 2 minutes.",
        "Hold the red block for thirty seconds.",
        "Hold the red block for an hour.",
        "Wave for the next ten seconds.",
    ):
        assert _plan(text) == [], text


def test_wave_for_ten_seconds_does_not_succeed_waving_once():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave for ten seconds.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_no_explicit_duration_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave for a moment.")] == ["wave"]
    assert [c.skill for c in _plan("Wave for a second.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop for ten seconds.")] == ["stop"]
