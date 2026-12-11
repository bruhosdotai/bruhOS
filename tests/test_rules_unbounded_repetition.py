"""An unbounded repetition ("continuously") is not a single run.

The rules planner matches the action verb and drops the word that
says to keep doing it, so the episode reports success after once:

- "Wave continuously"    -> [wave] (waves once)
- "Wave nonstop"         -> [wave]
- "Kick the ball repeatedly" -> [walk_toward, kick] (kicks once)
- "Wave over and over"   -> [wave]

No skill repeats until told to stop, so an unbounded repetition gets
no plan. This is not the explicit count of open #443 ("twice",
"three times"): that names how many, this names no end at all. A
single run and a leading stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_unbounded_repetition_plans_nothing():
    for text in (
        "Wave continuously.",
        "Wave nonstop.",
        "Wave non-stop.",
        "Kick the ball repeatedly.",
        "Wave over and over.",
        "Wave again and again.",
        "Follow the line continuously.",
        "Pick up the red block repeatedly.",
    ):
        assert _plan(text) == [], text


def test_wave_continuously_does_not_certify_success():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave continuously.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_single_run_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave once.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
