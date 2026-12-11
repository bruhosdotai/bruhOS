"""An another/other/different/remaining target must not resolve to nearest.

The selection word is dropped, _target() keeps only the noun, and
Observation.find resolves that to the nearest match -- which is
exactly the object "another"/"the other one" excludes, or an
arbitrary one of the remainder -- and the episode reports success:

- "Pick up another block." -> walk_toward(block), grab
- "Pick up the other block." -> walk_toward(block), grab
- "Put another block in the box." -> full delivery of the nearest block

The planner has no discourse state (which object was already used)
and the catalog target cannot express exclusion, so no plan is the
honest answer. This is not the spatial relation of open #436
("the block behind the box") or the excluded colour of open #433.
"Any block"/"a block" (nearest satisfies them), a plain instruction,
and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_another_other_target_plans_nothing():
    for text in (
        "Pick up another block.",
        "Pick up the other block.",
        "Pick up the other red block.",
        "Pick up a different block.",
        "Pick up the remaining block.",
        "Put another block in the box.",
        "Kick another ball.",
    ):
        assert _plan(text) == [], text


def test_another_block_episode_grabs_nothing():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up another block.")
    assert not ep.success
    assert not body.world.holding


def test_any_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Pick up any block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Pick up a block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
