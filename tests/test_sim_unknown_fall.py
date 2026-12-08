"""A sim fall with unknown direction (fell_forward=None) must be recoverable and
must not report a pitch that claims a direction that never happened."""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.eval.runner import run_eval
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody, World


def test_observe_unknown_direction_reports_no_pitch():
    obs = SimBody(World(fallen=True)).observe()
    assert obs.imu.fallen
    assert obs.imu.fell_forward is None
    assert obs.imu.pitch_deg == 0.0


def test_observe_known_direction_reports_pitch():
    assert SimBody(World(fallen=True, fell_forward=True)).observe().imu.pitch_deg == 80.0
    assert SimBody(World(fallen=True, fell_forward=False)).observe().imu.pitch_deg == -80.0
    assert SimBody(World()).observe().imu.pitch_deg == 0.0


def test_stand_up_unknown_direction_front():
    body = SimBody(World(fallen=True))
    assert body.act("stand_up_front") is True
    assert not body.world.fallen
    assert body.world.fell_forward is None


def test_stand_up_unknown_direction_back():
    body = SimBody(World(fallen=True))
    assert body.act("stand_up_back") is True
    assert not body.world.fallen


def test_stand_up_known_direction_rejects_wrong_primitive():
    body = SimBody(World(fallen=True, fell_forward=True))
    assert body.act("stand_up_back") is False
    assert body.world.fallen
    assert body.act("stand_up_front") is True
    assert not body.world.fallen


def test_runtime_recovers_unknown_direction_fall():
    body = SimBody(World(fallen=True))
    ep = Runtime(body, RulesPlanner()).run("Stand up.")
    assert ep.success, ep.end_reason
    assert not body.world.fallen


def test_eval_stand_up_prompt_without_direction():
    prompts = [{"text": "Stand up.", "expect": ["event:stood_up", "success"],
                "world": {"fallen": True}}]
    report = run_eval(RulesPlanner, prompts=prompts)
    assert report.results[0].passed, report.results[0].failed_checks
