"""Two actions at once ("while ...") are not the one action matched first.

The rules planner matches a single intent branch and drops the action
that was supposed to happen at the same time:

- "Wave while walking to the red block"  -> [wave]        (never walks)
- "Pick up the red block while waving"   -> [walk_toward, grab] (never waves)
- "Kick the ball while waving"           -> [walk_toward, kick]

No plan runs two skills simultaneously, so a while-clause naming a
second action gets no plan. A while-clause naming a state ("while
standing", "while holding the red block") and a leading stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_simultaneous_while_plans_nothing():
    for text in (
        "Wave while walking to the red block.",
        "Pick up the red block while waving.",
        "Walk to the red block while waving.",
        "Kick the ball while waving.",
        "Follow the line while waving.",
        "Wave while you walk to the red block.",
        "Pick up the red block while you wave.",
        "Wave while you are walking to the red block.",
        "Walk to the red block while you are waving.",
        "Wave while you're walking to the red block.",
    ):
        assert _plan(text) == [], text


def test_wave_while_walking_does_not_certify_success():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Wave while walking to the red block.")
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_state_while_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Wave while standing.")] == ["wave"]
    assert [c.skill for c in _plan("Wave while holding the red block.")] == ["wave"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
