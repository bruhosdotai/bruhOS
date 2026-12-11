"""Mentioning a command word must not execute it.

The rules planner matches the command word inside a question or
instruction about the word itself, so asking how to spell "wave"
makes the robot wave, and writing the word "stop" halts it:

- "Spell the word wave"       -> [wave]
- "Define wave"               -> [wave]
- "What does wave mean?"      -> [wave]
- "Write the word stop"       -> [stop]
- "Pronounce the word freeze" -> [stop]

No skill spells, defines, translates, or writes a word, so a word
mention gets no plan. This is not the say/repeat/quote mention of
open #455 (that guard matches only say/repeat/quote) or the how/why
explanation question of open #457. A plain instruction, a greeting,
and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_word_mention_plans_nothing():
    for text in (
        "Spell the word wave.",
        "Define wave.",
        "What does wave mean?",
        "Translate wave into Spanish.",
        "Write the word stop.",
        "Pronounce the word freeze.",
        "How do you spell wave?",
        "The word stop is on the sign.",
        "Explain the word kick.",
    ):
        assert _plan(text) == [], text


def test_spell_episode_does_not_wave():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Spell the word wave.")
    assert not ep.success
    assert body.world.events == []


def test_plain_instruction_unchanged():
    assert [c.skill for c in _plan("Wave.")] == ["wave"]
    assert [c.skill for c in _plan("Say hi.")] == ["wave"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
