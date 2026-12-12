"""walk_toward must not drive forward when the target range is unknown.

``Detection.distance_m`` is optional (``None`` when a body cannot range the
object). Bearing alone gives walk_toward no stopping condition, so the old
code spent the whole primitive budget walking forward through/past a target
it could never confirm reaching.
"""

from bruhos.body.base import Body
from bruhos.schemas import Detection, Imu, LineReading, Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class RangingBody(Body):
    """Target dead ahead; one forward step brings it within reach (if ranged)."""

    name = "ranging"
    turn_step_deg = 15.0

    def __init__(self, distance_m):
        self.distance_m = distance_m
        self.acts: list[str] = []

    def observe(self):
        return Observation(t=0, frame=0,
                           objects=[Detection("block", "red", 0.0, self.distance_m)],
                           imu=Imu(), line=LineReading())

    def act(self, primitive):
        self.acts.append(primitive)
        if primitive == "forward" and self.distance_m is not None:
            self.distance_m = 0.05
        return True

    def halt(self):
        pass


def test_walk_toward_fails_without_moving_when_distance_is_unknown():
    body = RangingBody(distance_m=None)
    out = run_skill(SkillContext(body, max_steps=20),
                    SkillCall("walk_toward", {"target": "red_block"}))
    assert out.status is Status.FAILED
    assert "distance unknown" in out.detail
    assert body.acts == []          # no blind forward steps


def test_walk_toward_still_reaches_a_ranged_target():
    body = RangingBody(distance_m=0.5)
    out = run_skill(SkillContext(body, max_steps=20),
                    SkillCall("walk_toward", {"target": "red_block"}))
    assert out.status is Status.OK
    assert body.acts == ["forward"]
