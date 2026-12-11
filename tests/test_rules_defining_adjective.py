"""A size/pattern/shade adjective must not be dropped from the target.

The catalog target is only colour + noun, so a defining adjective the
planner does not know is silently dropped and ``Observation.find``
resolves the remainder to the *nearest* match:

- "Pick up the small block."    -> walk_toward(block), grab (nearest,
  whatever its size)
- "Pick up the big red block."  -> walk_toward(red_block), grab
- "Pick up the striped block."  -> walk_toward(block), grab
- "Pick up the dark red block." -> walk_toward(red_block), grab

The episode then reports success holding an object that may be the
opposite of the one named. No skill argument can express size,
pattern, or shade, so no plan is the honest answer. This is the
positive-adjective counterpart of the superlative guard ("biggest" /
"smallest"); a plain colour+noun target is unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody, World, WorldObject


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_defining_adjective_target_plans_nothing():
    for text in (
        "Pick up the small block.",
        "Pick up the big red block.",
        "Pick up the large block.",
        "Pick up the tiny block.",
        "Pick up the huge block.",
        "Pick up the striped block.",
        "Pick up the spotted ball.",
        "Pick up the dark red block.",
        "Pick up the light blue block.",
        "Walk to the small box.",
        "Put the big block in the box.",
        "Find the striped block.",
    ):
        assert _plan(text) == [], text


def test_small_block_pickup_does_not_grab_the_nearest_in_sim():
    # The near block is the wrong one for "the small block" as far as
    # the planner can know: it has no size to resolve against, so it
    # must not grab the nearest and call it success.
    world = World(objects=[
        WorldObject("block", "red", 0.3, 0.0),
        WorldObject("block", "blue", 0.7, 0.0),
        WorldObject("box", None, 0.9, 0.3),
    ])
    body = SimBody(world)
    ep = Runtime(body, RulesPlanner()).run("Pick up the small block.")
    assert not ep.success
    assert world.holding is None


def test_plain_targets_unchanged():
    plan = _plan("Pick up the red block.")
    assert [(c.skill, c.args) for c in plan] == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    assert _plan("Put the red block in the box.")
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
    # "left" is a foot, not a defining adjective.
    assert [c.skill for c in _plan("Kick the ball with your left foot.")] == [
        "walk_toward", "kick"]
