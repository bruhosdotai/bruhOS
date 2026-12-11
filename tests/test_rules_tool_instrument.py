"""An action named with a tool must not be performed bare-handed/footed.

The rules planner matches the verb and drops the instrument phrase,
so it performs the action with its own hand or foot and the episode
reports success:

- "Pick up the red block with a spoon." -> walk_toward, grab (hand)
- "Pick up the block using tongs."      -> walk_toward, grab (hand)
- "Kick the ball with a stick."        -> walk_toward, kick (foot)

No skill takes a tool argument, and the robot holds no spoon, tongs,
or stick to act with, so no plan is the honest answer. This is
disjoint from the wrong-body-part instrument of open #494 ("kick
with your hand" -- a body part that cannot kick; here a separate
tool is prescribed). The correct body part, a plain instruction,
and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_tool_instrument_plans_nothing():
    for text in (
        "Pick up the red block with a spoon.",
        "Pick up the block using tongs.",
        "Grab the block with chopsticks.",
        "Kick the ball with a stick.",
        "Pick up the block with a magnet.",
        "Grab the ball using a net.",
        "Put the red block in the box with a shovel.",
        "Pick up the red block with my spoon.",
        "Pick up the block with spoons.",
        "Kick the ball with their stick.",
        "Grab the block using her tongs.",
    ):
        assert _plan(text) == [], text


def test_spoon_pickup_does_not_grab_bare_handed_in_sim():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Pick up the red block with a spoon.")
    assert not ep.success
    assert body.world.holding is None
    assert body.world.events == []


def test_plain_and_body_part_unchanged():
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward", "grab"]
    assert [c.skill for c in _plan(
        "Pick up the red block with your hand.")] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Kick the ball with your left foot.")] == [
        "walk_toward", "kick"]
    assert [c.skill for c in _plan("Wave with your hand.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
