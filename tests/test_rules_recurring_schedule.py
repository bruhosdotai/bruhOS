"""A recurring schedule ("wave every day") is not a single run now.

The rules planner matches the action verb and drops the recurrence,
so the episode reports success after doing it once, immediately:

- "Wave every day"                -> [wave] (once, now)
- "Pick up the red block hourly"  -> [walk_toward, grab]
- "Wave whenever I clap"          -> [wave] (before any clap)

No skill repeats on a schedule or trigger, so a recurring
instruction gets no plan. This is not the explicit count of open
#443 ("twice" — how many in this episode), the unbounded repetition
of open #459 ("continuously" — no end within one run), or the
deferred instruction of open #444 ("tomorrow" — one run, later):
this is the same action again and again on a cycle. A single run
and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_recurring_schedule_plans_nothing():
    for text in (
        "Wave every day.",
        "Wave every morning.",
        "Pick up the red block every hour.",
        "Wave daily.",
        "Kick the ball weekly.",
        "Wave whenever I clap.",
        "Wave each time I say go.",
        "Wave every time you see the red block.",
    ):
        assert _plan(text) == [], text


def test_wave_every_day_does_not_certify_success():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave every day.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_single_run_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave once.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
