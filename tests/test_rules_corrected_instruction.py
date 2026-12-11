"""A corrected instruction must not execute the superseded first half.

The rules planner matches the first action/object it sees and drops
the correction, so it performs exactly what the speaker took back
and the episode reports success:

- "Rather than wave, pick up the red block."      -> [wave]
- "Wave, actually pick up the red block."         -> [wave]
- "Pick up the red block, I mean the blue block." -> grabs red_block

The planner cannot tell which half of a self-correction is final in
general, so a corrected instruction gets no plan. This is not the
negated command of open #354/#380 ("don't wave" forbids an action;
here a replacement supersedes it), the cancelled action of open
#467 (nothing replaces it), or the excluded object of open #433
(which object, not a superseded instruction). A correction marker
with nothing before it ("Actually, wave."), a chosen-first
"rather than" ("Pick up the blue block rather than the red
block."), a plain instruction, and a stop are unchanged.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    return RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])


def test_corrected_instruction_plans_nothing():
    for text in (
        "Rather than wave, pick up the red block.",
        "Rather than kick the ball, wave.",
        "Wave, actually pick up the red block.",
        "Pick up the red block, actually the blue block.",
        "Pick up the red block, I mean the blue block.",
        "Kick the ball, wait, wave instead.",
        "Wave, no wait, pick up the red block.",
    ):
        assert _plan(text) == [], text


def test_corrected_wave_does_not_wave():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(
        "Rather than wave, pick up the red block."
    )
    assert not ep.success
    assert body.world.events.count("wave") == 0


def test_uncorrected_instruction_unchanged():
    assert [c.skill for c in _plan("Actually, wave.")] == ["wave"]
    assert [
        c.skill
        for c in _plan("Pick up the blue block rather than the red block.")
    ] == ["walk_toward", "grab"]
    assert [c.skill for c in _plan("Pick up the red block.")] == [
        "walk_toward",
        "grab",
    ]
    assert [c.skill for c in _plan("Stop.")] == ["stop"]
