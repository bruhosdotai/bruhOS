"""A comparative target must not resolve to the nearest object.

The comparative is dropped, _target() keeps only the colour/noun,
and Observation.find resolves that to the nearest match whatever
its size or weight -- and the episode reports success. In the
relative-clause form the comparison object itself is grabbed:

- "Pick up the bigger block." -> walk_toward(block), grab
- "Pick up the heavier block." -> walk_toward(block), grab
- "Pick up the block that is bigger than the red block."
  -> walk_toward(red_block), grab

The catalog target cannot express a comparison and the planner
cannot rank the objects itself, so no plan is the honest answer.
This is not the superlative of open #434 ("the biggest block") or
the defining adjective of open #439 ("the big block"); the
comparative forms are covered by neither. "The nearest block"
(nearest is what find() already resolves to), a plain instruction,
and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_comparative_target_plans_nothing():
    for text in (
        "Pick up the bigger block.",
        "Pick up the heavier block.",
        "Pick up the smaller red block.",
        "Pick up the block that is bigger than the red block.",
        "Kick the bigger ball.",
        "Put the lighter block in the box.",
    ):
        assert _plan(text) == [], text


def test_bigger_block_episode_grabs_nothing():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up the bigger block.")
    assert not ep.success
    assert not body.world.holding


def test_nearest_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Pick up the nearest block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
