"""A spatially-defined target must not resolve to the nearest object.

The rules planner dropped relation phrases ("behind the box", "next to
the red ball", "on the left"), so the target resolved through
Observation.find to the nearest matching object -- or, when the landmark
carried a colour, to the landmark's colour+noun. The episode then
succeeded holding the wrong object. The catalog target is a bare name
with no relation argument, so no plan is the honest answer.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody, World, WorldObject


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_spatially_defined_target_plans_nothing():
    for text in (
        "Pick up the block behind the box.",
        "Pick up the block next to the red ball.",
        "Pick up the block beside the ball.",
        "Pick up the block on the left.",
        "Pick up the block on the right.",
        "Pick up the block in the middle.",
        "Pick up the block in front of the box.",
        "Pick up the block under the table.",
        "Find the block between the red block and the blue block.",
        "Walk to the block behind the box.",
        "Look at the block on the right.",
        "Pick up the block closest to the box.",
    ):
        assert _plan(text) == [], text


def test_block_on_the_left_does_not_grab_the_nearer_right_block():
    world = World(objects=[
        WorldObject("block", "blue", 0.4, -0.2),   # nearer, on the right
        WorldObject("block", "red", 0.6, 0.3),     # farther, on the left
        WorldObject("box", None, 0.9, 0.0),
    ])
    body = SimBody(world)
    ep = Runtime(body, RulesPlanner()).run("Pick up the block on the left.")
    assert not ep.success
    assert world.holding is None
    assert not any(e.startswith("grab:") for e in world.events)


def test_plain_and_pronoun_targets_unchanged():
    plan = _plan("Pick up the red block.")
    assert [(c.skill, c.args) for c in plan] == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    # In front of / behind the robot itself is reachable by scanning.
    assert _plan("Pick up the block in front of you.")
    assert _plan("Look at the red block behind you.")
    assert _plan("Pick up the block on the table.")
    # Nearest-to-the-robot is what find() resolves, so it stays planned.
    assert _plan("Pick up the nearest block.")
    # Earlier branches keep their meaning.
    assert [c.skill for c in _plan("Kick the ball with your left foot.")] == [
        "walk_toward", "kick"]
    assert [c.skill for c in _plan("Follow the line.")] == ["follow_line"]
    assert _plan("Put the red block in the box.")
