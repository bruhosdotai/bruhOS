"""A first/second sequence must not be planned as only one half.

The rules planner matches a single intent branch, so an ordered
two-step instruction joined by "first ... second ..." (no "and" or
"then") plans only one action and the episode reports success with
the other step dropped:

- "First wave, second pick up the red block" -> [wave]
- "First pick up the red block, second wave" -> [wave]
- "First wave. Second, kick the ball"        -> [walk_toward, kick]

No single plan covers both steps, so the honest answer is no plan.
This is not the compound instruction of open #438 (its splitter only
joins clauses on "and"/"then"), the before/after sequence of open
#471, or the ordinal target of open #434 ("the second block" names
which object, not a step order). A lone "first" or "second", a plain
instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_first_second_sequence_plans_nothing():
    for text in (
        "First wave, second pick up the red block.",
        "First pick up the red block, second wave.",
        "First wave. Second, kick the ball.",
        "Wave first, pick up the red block second.",
        "Firstly wave, secondly pick up the red block.",
        "First kick the ball, second put the red block in the box.",
    ):
        assert _plan(text) == [], text


def test_first_second_episode_does_not_certify_half():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "First wave, second pick up the red block."
    )
    assert not ep.success
    assert body.world.events == []


def test_lone_ordinal_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("First, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Wave first.")] == ["wave"]
    assert [c.skill for c in _plan("Second, wave.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("First stop, second wave.")] == ["stop"]
