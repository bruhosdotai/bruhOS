"""A which/should-I choice question must not be executed as a command.

The rules planner matches the action verb inside the question and
performs the first option, so the robot acts on a choice the speaker
was asking about and the episode reports success:

- "Which block should I pick up, the red block or the blue block?"
  -> [walk_toward(red_block), grab]
- "Tell me which block to pick up." -> [walk_toward(block), grab]
- "Should I wave or pick up the red block?" -> [wave]

No skill answers a question or makes the speaker's choice, so a
choice question gets no plan. This is not the how/why explanation
question of open #457 (how an action is done; here which option to
take), and a choice left to the robot ("Wave or pick up the red
block, your choice.") is not guarded: either option satisfies it.
A polite request to the robot ("Can you wave?"), a where-question
the detect skill answers, a plain instruction, and a stop are
unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_choice_question_plans_nothing():
    for text in (
        "Which block should I pick up, the red block or the blue block?",
        "Which ball should I kick?",
        "Tell me which block to pick up.",
        "Should I wave or pick up the red block?",
        "Should I kick the ball?",
        "Who should wave?",
    ):
        assert _plan(text) == [], text


def test_which_block_question_does_not_grab():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Which block should I pick up, the red block or the blue block?"
    )
    assert not ep.success
    assert not body.world.holding


def test_request_and_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Can you wave?")] == ["wave"]
    assert [c.skill for c in _plan("Where is the red block?")] == ["detect"]
    assert [
        c.skill
        for c in _plan("Wave or pick up the red block, your choice.")
    ] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
