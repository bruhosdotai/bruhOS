"""A "without ..." constraint forbids the very means the plan uses.

The rules planner matches the action verb and drops the constraint, so
it performs the forbidden means and the episode reports success:

- "Pick up the red block without walking" -> [walk_toward, grab]
- "Kick the ball without walking to it"   -> [walk_toward, kick]
- "Pick up the red block without touching it" -> [walk_toward, grab]
- "Wave without moving your arm"          -> [wave]

No skill can pick up, kick, or wave while honouring a ban on walking,
moving, approaching, touching, or grabbing, so the honest answer is no
plan. This is not the negated command of open #354/#380 ("don't kick"
forbids the action itself; here the action is wanted but its only
available means is forbidden) or the excluded object of open #433
(which object, not which means). A constraint the plan already
satisfies ("without dropping it", "without kicking" while waving), a
plain instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_without_constraint_plans_nothing():
    for text in (
        "Pick up the red block without walking.",
        "Pick up the red block without moving.",
        "Kick the ball without walking to it.",
        "Pick up the red block without touching it.",
        "Put the red block in the box without walking.",
        "Grab the red block without approaching it.",
        "Wave without moving your arm.",
        "Pick up the red block without using your hands.",
    ):
        assert _plan(text) == [], text


def test_pickup_without_walking_does_not_walk_and_grab():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Pick up the red block without walking."
    )
    assert not ep.success
    assert not body.world.holding


def test_satisfied_constraint_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Wave without kicking.")] == ["wave"]
    assert [
        c.skill for c in _plan("Pick up the red block without dropping it.")
    ] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
