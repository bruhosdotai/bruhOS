"""A possessive/material/shape target must not resolve to the nearest object.

The catalog target is only colour + noun, so an owner, material, shape,
or identity qualifier is silently dropped and ``Observation.find``
resolves the remainder to the *nearest* match:

- "Pick up my block."            -> walk_toward(block), grab (nearest)
- "Pick up her red block."       -> walk_toward(red_block), grab
- "Pick up the wooden block."    -> walk_toward(block), grab
- "Pick up the plastic red block." -> walk_toward(red_block), grab
- "Kick my ball."                -> walk_toward(ball), kick

The episode then reports success holding (or kicking) an object that
may belong to someone else or be made of something else entirely. No
skill argument can express owner/material/shape/identity, so no plan
is the honest answer. This is disjoint from the size/pattern/shade
adjectives of open #439 (big/small/striped/dark) and from the
another/other exclusion of open #483; a plain colour+noun target and
an adjective box destination (open #68) are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_possessive_material_target_plans_nothing():
    for text in (
        "Pick up my block.",
        "Pick up his block.",
        "Pick up her red block.",
        "Pick up their block.",
        "Pick up the wooden block.",
        "Pick up the metal block.",
        "Pick up the plastic red block.",
        "Pick up the round block.",
        "Pick up the square block.",
        "Pick up my favorite block.",
        "Pick up the same block.",
        "Kick my ball.",
        "Find the metal ball.",
        "Put the wooden block in the box.",
        "Pick up Alice's block.",
        "Kick Alice's ball.",
        "Pick up the block made of wood.",
        "Pick up the red block made of plastic.",
        "Pick up the block that is mine.",
        "Pick up the ball that belongs to Alice.",
        "Pick up my own red block.",
        "Pick up her own block.",
    ):
        assert _plan(text) == [], text


def test_my_block_pickup_does_not_grab_the_nearest_in_sim():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up my block.")
    assert not ep.success
    assert body.world.holding is None
    assert body.world.events == []


def test_plain_targets_unchanged():
    plan = _plan("Pick up the red block.")
    assert [(c.skill, c.args) for c in plan] == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    # Box destinations are not guarded here: the box is the one
    # destination (its adjective form is open #68, not this guard).
    assert _plan("Put the red block in the box.")
    assert [c.skill for c in _plan("Kick the ball with your left foot.")] == [
        "walk_toward", "kick"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
