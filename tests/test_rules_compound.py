"""Explicit "then" sequences plan every segment, in order.

Before this, the first matching branch won for the whole sentence:
"Pick up the red block and then wave." planned only [wave] and the episode
reported success without ever picking anything up.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text, holding=None):
    obs = Observation(t=0.0, frame=0, holding=holding)
    return [(c.skill, c.args) for c in RulesPlanner().plan(text, obs, [])]


def test_pickup_then_wave_plans_both_in_order():
    assert _plan("Pick up the red block and then wave.") == [
        ("walk_toward", {"target": "red_block"}),
        ("grab", {}),
        ("wave", {}),
    ]


def test_wave_then_pickup_plans_both_in_order():
    assert _plan("Wave then pick up the red block.") == [
        ("wave", {}),
        ("walk_toward", {"target": "red_block"}),
        ("grab", {}),
    ]


def test_put_it_in_the_box_knows_what_was_picked_up():
    assert _plan("Pick up the red block then put it in the box.") == [
        ("walk_toward", {"target": "red_block"}),
        ("grab", {}),
        ("walk_toward", {"target": "box"}),
        ("release", {}),
    ]


def test_wave_then_stop_halts_last():
    assert _plan("Wave then stop.") == [("wave", {}), ("stop", {})]
    assert _plan("First wave, then stop.") == [("wave", {}), ("stop", {})]


def test_unplannable_segment_refuses_the_whole_instruction():
    # Executing only the wave would report success for a half-done sequence.
    assert _plan("Wave then do a backflip.") == []


def test_single_instructions_are_unchanged():
    assert _plan("Wave hello.") == [("wave", {})]
    assert _plan("Stop.") == [("stop", {})]
    assert _plan("Do a backflip.") == []


def test_compound_instruction_end_to_end():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pick up the red block and then wave.")
    assert ep.success and ep.end_reason == "completed"
    assert body.world.holding is not None and body.world.holding.name == "red_block"
    assert body.world.events == ["grab:red_block", "wave"]
