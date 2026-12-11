"""A purpose clause names a second action the plan never performs.

The rules planner matches one intent branch and drops the action the
"so you can ..." / "in order to ..." clause asked for, so the episode
reports success with the purpose unmet:

- "Walk to the red block so you can pick it up" -> [walk_toward]
  (arrives, never picks it up)
- "Pick up the red block so that you can wave"  -> [wave]
  (waves empty-handed, nothing picked up)
- "Kick the ball so you can wave"               -> [walk_toward, kick]
- "Pick up the red block in order to wave"      -> [walk_toward, grab]

The planner cannot sequence the main action and its purpose in one
plan, so no plan is the honest answer. This is not the compound
instruction of open #438 ("and"/"then") or the simultaneous "while"
clause of open #458. A purpose an existing branch already covers in
full ("pick up ... to put it in the box" is the delivery plan), a
plain instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_purpose_clause_plans_nothing():
    for text in (
        "Walk to the red block so you can pick it up.",
        "Pick up the red block so that you can wave.",
        "Kick the ball so you can wave.",
        "Wave so you can pick up the red block.",
        "Pick up the red block in order to wave.",
        "Walk to the ball in order to kick it.",
    ):
        assert _plan(text) == [], text


def test_walk_so_you_can_pick_up_does_not_succeed_empty_handed():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Walk to the red block so you can pick it up."
    )
    assert not ep.success
    assert not body.world.holding


def test_covered_purpose_and_plain_instruction_unchanged():
    assert [
        c.skill for c in _plan("Pick up the red block to put it in the box.")
    ] == ["detect", "walk_toward", "grab", "walk_toward", "release"]
    assert [c.skill for c in _plan("Wave to greet me.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
