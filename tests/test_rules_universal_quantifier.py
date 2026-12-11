"""A universal quantifier ("every/each/all") is planned as one object.

The rules planner resolves a single target and drops the quantifier, so
an instruction about every object is certified after handling one:

- "Pick up every block"              -> [walk_toward(block), grab]
- "Pick up each red block"           -> [walk_toward(red_block), grab]
- "Kick all the balls"               -> [kick] (one kick, no approach)
- "Put every block in the box"       -> delivers one block

No skill iterates over every matching object and the planner cannot
sequence repeated pickups in one plan, so no plan is the honest
answer. This is not the two named objects of open #445 (two specific
objects, not a quantified set), the counted repetition of open #443
("wave twice" repeats one action), or the recurring schedule of open
#466 ("every day" is a time, not an object). A singular choice ("any
block"), a plain instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_universal_quantifier_plans_nothing():
    for text in (
        "Pick up every block.",
        "Pick up each block.",
        "Pick up each red block.",
        "Pick up every red block.",
        "Kick all the balls.",
        "Kick every ball.",
        "Put every block in the box.",
        "Walk to each block.",
    ):
        assert _plan(text) == [], text


def test_pick_up_every_block_does_not_succeed_with_one():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up every block.")
    assert not ep.success
    assert not body.world.holding


def test_singular_choice_unchanged():
    assert [c.skill for c in _plan("Pick up any block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
