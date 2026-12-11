"""A negative quantifier (neither/none/no + object) must not be acted on.

The rules planner matches the verb and the object noun and drops the
quantifier that says no object at all is wanted, so it performs the
action on an object and the episode reports success:

- "Pick up neither block."      -> [walk_toward(block), grab]
- "Kick no ball."               -> [walk_toward(ball), kick]
- "Put no block in the box."    -> full delivery of a block
- "Put none of the blocks in the box." -> full delivery of a block

There is nothing to pick up, kick, or deliver, so no plan is the
honest answer. This is not the negated command of open #354/#380
("don't pick up the red block" forbids the action on a named
object; here the quantifier says the object set is empty), the
excluded object of open #433 (any object except one), or the
every/each/all quantifier of open #473 (all objects, planned as
one). A positive choice ("any block"), a plain instruction, and a
stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_negative_quantifier_plans_nothing():
    for text in (
        "Pick up neither block.",
        "Kick neither ball.",
        "Put neither block in the box.",
        "Pick up no block.",
        "Pick up no red block.",
        "Kick no ball.",
        "Put no block in the box.",
        "Put none of the blocks in the box.",
    ):
        assert _plan(text) == [], text


def test_neither_block_is_not_grabbed():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up neither block.")
    assert not ep.success
    assert not body.world.holding


def test_positive_choice_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Pick up any block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Wave, no problem.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
