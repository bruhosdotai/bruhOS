"""An explicit repetition count must not be planned as a single run.

The rules planner matches one intent branch and drops the count, so the
episode reports success after doing the action once:

- "Wave twice."                 -> [wave]        (waved once)
- "Kick the ball three times."  -> [walk, kick]  (kicked once)
- "Pick up the red block twice."-> [walk, grab]  (grabbed once)

The planner has no repetition semantics (a second grab would even fail
with a full hand), so no plan is the honest answer. A single run --
explicit "once" / "one time" or no count at all -- is unchanged, and a
stop still halts immediately.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_repeated_instruction_plans_nothing():
    for text in (
        "Wave twice.",
        "Wave two times.",
        "Wave 2 times.",
        "Kick the ball three times.",
        "Pick up the red block twice.",
        "Put the red block in the box twice.",
        "Follow the line twice.",
        "Wave a couple of times.",
        "Wave several times.",
    ):
        assert _plan(text) == [], text


def test_wave_twice_does_not_succeed_waving_once():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave twice.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_single_run_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave once.")] == ["wave"]
    assert [c.skill for c in _plan("Wave one time.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    # A stop still halts immediately (safety branch runs first).
    assert [c.skill for c in _plan("Stop twice.")] == ["stop"]
