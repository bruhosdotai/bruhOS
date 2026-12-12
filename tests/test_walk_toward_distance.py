import math

from bruhos.body.base import Body
from bruhos.schemas import Detection, Imu, LineReading, Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class _RangeBody(Body):
    name = "range"
    turn_step_deg = 15.0

    def __init__(self, distance_m):
        self.distance_m = distance_m
        self.acts = []

    def observe(self):
        return Observation(
            t=0.0, frame=0,
            objects=[Detection("block", "red", bearing_deg=0.0, distance_m=self.distance_m)],
            imu=Imu(), line=LineReading(), holding=None,
        )

    def act(self, primitive):
        self.acts.append(primitive)
        return True

    def halt(self):
        pass


def test_walk_toward_fails_on_an_unusable_range_instead_of_walking_or_reaching():
    # A negative range satisfies `distance_m <= stop_at`, so walk_toward used
    # to report "reached" without moving; a NaN/infinite range never satisfies
    # it, so the robot walked forward for the whole step budget. Neither is a
    # range the stop condition can honour.
    for distance_m in (-1.0, math.nan, math.inf):
        body = _RangeBody(distance_m)
        out = run_skill(SkillContext(body, max_steps=5),
                        SkillCall("walk_toward", {"target": "red_block"}))
        assert out.status is Status.FAILED, (distance_m, out)
        assert body.acts == [], (distance_m, body.acts)


def test_walk_toward_still_reaches_a_measured_target():
    body = _RangeBody(0.05)
    out = run_skill(SkillContext(body, max_steps=5),
                    SkillCall("walk_toward", {"target": "red_block"}))
    assert out.status is Status.OK, out
    assert body.acts == []
