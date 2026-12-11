"""An avoided object must not become the planned target.

The rules planner ignores "avoid/avoiding ..." and ``_target`` picks
the colour/noun inside the avoidance clause, so the robot walks to
exactly the object it was told to avoid and the episode reports
success:

- "Walk to the box avoiding the red block" -> [walk_toward(red_block)]
- "Avoid the red block and walk to the box" -> [walk_toward(red_block)]
- "Kick the ball avoiding the red block"    -> [walk_toward(red_ball), kick]

No skill takes an avoidance argument, so even when the main target is
parsed correctly ("pick up the blue block avoiding the red block") the
plan cannot honour the constraint; the honest answer is no plan.
This is not the excluded object of open #433 ("any block except the
red one" rules an object out of a choice; here a route/action must
steer clear of it) or the without-constraint of open #470 (a forbidden
means, not a forbidden object). A plain instruction and a stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_avoiding_plans_nothing():
    for text in (
        "Walk to the box avoiding the red block.",
        "Go to the box avoiding the red block.",
        "Avoid the red block and walk to the box.",
        "Walk to the box, avoid the red block.",
        "Kick the ball avoiding the red block.",
        "Pick up the blue block avoiding the red block.",
        "Walk to the red block avoiding the ball.",
    ):
        assert _plan(text) == [], text


def test_avoiding_episode_does_not_certify():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Walk to the box avoiding the red block."
    )
    assert not ep.success
    assert body.world.events == []


def test_plain_instruction_and_stop_unchanged():
    assert [c.skill for c in _plan("Walk to the box.")] == ["walk_toward"]
    assert _plan("Walk to the box.")[0].args["target"] == "box"
    assert [c.skill for c in _plan("Pick up the blue block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Kick the ball.")] == ["walk_toward", "kick"]
    assert [c.skill for c in _plan("Stop, avoid the red block.")] == ["stop"]
