"""A before/after sequence loses one action, or runs in the wrong order.

The rules planner matches a single intent branch, so a two-action
instruction joined by "before"/"after" silently drops half of it — and
the episode still reports success:

- "Wave before picking up the red block"  -> [wave] (nothing picked up)
- "Wave after picking up the red block"   -> [wave] (pickup never happens)
- "After you wave, pick up the red block" -> [wave] (nothing picked up)
- "Before you wave, pick up the red block" -> [wave] (wrong action first,
  and the pickup never happens)

The planner cannot sequence two independent actions in one plan, so no
plan is the honest answer. This is not the compound instruction of
open #438, which joins two actions with "and"/"then", or the
simultaneous "while" clause of open #458: here the ordering word is
"before"/"after" and in the fronted form the branch that matches is
the one that was supposed to run second. A single action and a stop
are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_before_after_sequence_plans_nothing():
    for text in (
        "Wave before picking up the red block.",
        "Pick up the red block before waving.",
        "Wave after picking up the red block.",
        "After you wave, pick up the red block.",
        "Before you wave, pick up the red block.",
        "Kick the ball after waving.",
        "Wave before kicking the ball.",
        "Follow the line after waving.",
    ):
        assert _plan(text) == [], text


def test_wave_before_pickup_does_not_succeed_empty_handed():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Wave before picking up the red block."
    )
    assert not ep.success
    assert not body.world.holding


def test_single_action_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
