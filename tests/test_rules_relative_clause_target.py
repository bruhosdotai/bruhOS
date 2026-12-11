"""A target identified only by a relative clause must not resolve to nearest.

The catalog target is only colour + noun, so a clause that picks the
object out by an earlier act of pointing, mentioning, or seeing is
silently dropped and ``Observation.find`` resolves the remainder to
the *nearest* match:

- "Pick up the block I pointed at."   -> walk_toward(block), grab
- "Pick up the block I mentioned."    -> walk_toward(block), grab
- "Pick up the block you saw earlier." -> walk_toward(block), grab

The episode then reports success holding whichever block was nearest,
not the one that was pointed at or mentioned. No skill argument can
express that history, so no plan is the honest answer. This is
disjoint from the spatial-relation target of open #436 ("the block
behind the box" -- a present spatial relation; here the object is
identified by a past act) and from the possessive/material target of
open #502. A plain colour+noun target, a colour relative clause the
catalog can express, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_relative_clause_target_plans_nothing():
    for text in (
        "Pick up the block I pointed at.",
        "Pick up the block I mentioned.",
        "Pick up the block you saw earlier.",
        "Pick up the red block that I pointed at.",
        "Find the ball we talked about.",
        "Grab the cube she showed you.",
        "Kick the ball he chose.",
        "Walk to the block they selected.",
        "Pick up the block I was pointing at.",
        "Pick up the block that was pointed at.",
        "Grab the ball she was showing you.",
        "Find the cube that was mentioned.",
    ):
        assert _plan(text) == [], text


def test_pointed_at_pickup_does_not_grab_the_nearest_in_sim():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up the block I pointed at.")
    assert not ep.success
    assert body.world.holding is None
    assert body.world.events == []


def test_plain_targets_unchanged():
    plan = _plan("Pick up the red block.")
    assert [(c.skill, c.args) for c in plan] == [
        ("walk_toward", {"target": "red_block"}), ("grab", {})]
    # A colour the catalog can express still resolves.
    assert [c.skill for c in _plan("Pick up the block that is red.")] == [
        "walk_toward", "grab"]
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
