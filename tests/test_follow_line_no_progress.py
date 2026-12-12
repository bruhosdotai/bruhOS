"""follow_line must not report success when a corrective turn loses the line."""

import pytest

from bruhos.body.base import Body
from bruhos.schemas import Imu, LineReading, Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class ScriptedLineBody(Body):
    """Line readings change after each act, per the script."""

    name = "scripted_line"
    turn_step_deg = 15.0

    def __init__(self, readings):
        self.readings = list(readings)
        self.acts: list[str] = []

    def observe(self):
        visible, offset = self.readings[min(len(self.acts), len(self.readings) - 1)]
        return Observation(t=0, frame=0, objects=[], imu=Imu(),
                           line=LineReading(visible=visible, offset=offset))

    def act(self, primitive):
        self.acts.append(primitive)
        return True

    def halt(self):
        pass


@pytest.mark.parametrize("steps", [0, -5])
def test_non_positive_steps_fail_without_moving(steps):
    body = ScriptedLineBody([(True, 0.0)])
    out = run_skill(SkillContext(body), SkillCall("follow_line", {"steps": steps}))
    assert out.status is Status.FAILED
    assert body.acts == []


def test_losing_line_before_first_forward_step_fails():
    body = ScriptedLineBody([(True, 0.9), (False, 0.0)])
    out = run_skill(SkillContext(body), SkillCall("follow_line", {"steps": 3}))
    assert out.status is Status.FAILED
    assert body.acts == ["turn_right"]


def test_losing_line_after_a_forward_step_is_end_of_line():
    body = ScriptedLineBody([(True, 0.0), (False, 0.0)])
    out = run_skill(SkillContext(body), SkillCall("follow_line", {"steps": 3}))
    assert out.status is Status.OK
    assert out.data == {"steps": 1}
    assert body.acts == ["forward"]


def test_losing_line_on_a_turn_after_a_forward_step_fails():
    body = ScriptedLineBody([(True, 0.0), (True, 0.9), (False, 0.0)])
    out = run_skill(SkillContext(body), SkillCall("follow_line", {"steps": 20}))
    assert out.status is Status.FAILED
    assert out.data == {"steps": 1}
    assert body.acts == ["forward", "turn_right"]
