"""A colored object the planner does not know must not become a block.

``_target`` keeps the color and drops a noun it does not recognize,
so the color alone resolves to the nearest object of that color and
the robot grabs a block the instruction never named, reporting
success:

- "Pick up the red cup"  -> [walk_toward(red), grab]  (grabs red_block)
- "Walk to the red chair" -> [walk_toward(red)]
- "Find the green apple"  -> [detect(green)]

No skill can target an object type the planner cannot name, so a
color followed by an unknown noun in a target-taking instruction
gets no plan. This is not the unknown-color target of open #293
("pink block": unknown color, known noun) or the defining adjective
of open #439 (known noun, dropped adjective). A known noun, the
elliptical "red one", a wave at a colored object, and a stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_unknown_colored_noun_plans_nothing():
    for text in (
        "Pick up the red cup.",
        "Pick up the red book.",
        "Walk to the red chair.",
        "Look at the blue door.",
        "Find the green apple.",
        "Take the yellow key.",
        "Put the red cup in the box.",
    ):
        assert _plan(text) == [], text


def test_red_cup_episode_grabs_nothing():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up the red cup.")
    assert not ep.success
    assert not body.world.holding


def test_known_noun_and_ellipsis_unchanged():
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Put the red one in the box.")] == [
        "detect",
        "walk_toward",
        "grab",
        "walk_toward",
        "release",
    ]
    assert [c.skill for c in _plan("Wave at the red flag.")] == ["wave"]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
