"""``_scan`` must cover a full revolution even when the body's turn step does
not divide 360.

``int(360 / step)`` truncates: with a 100 deg step the scan turned only 3
times (300 deg) and reported "not found after full scan" for a target sitting
in the never-covered 35..65 deg arc. The count must round up so the scan
overlaps the start heading instead of leaving a blind arc.
"""

from bruhos.body.base import Body
from bruhos.schemas import Detection, Imu, LineReading, Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class ArcBody(Body):
    """Turns ``turn_step_deg`` per ``turn_left``; one object at a fixed bearing."""

    name = "arc"

    def __init__(self, step_deg: float, target_bearing: float | None):
        self.turn_step_deg = step_deg
        self.target_bearing = target_bearing
        self.heading = 0.0
        self.acts: list[str] = []

    def observe(self):
        objs = []
        if self.target_bearing is not None:
            bearing = (self.target_bearing - self.heading + 180.0) % 360.0 - 180.0
            if abs(bearing) <= 35.0:  # camera FOV
                objs.append(Detection("block", "red", round(bearing, 2), 1.0))
        return Observation(t=0, frame=0, objects=objs, imu=Imu(),
                           line=LineReading(visible=False, offset=0.0))

    def act(self, primitive):
        self.acts.append(primitive)
        if primitive == "turn_left":
            self.heading = (self.heading + self.turn_step_deg) % 360.0
        return True

    def halt(self):
        pass


def _run(body, skill, **args):
    return run_skill(SkillContext(body), SkillCall(skill, args))


def test_scan_finds_target_in_the_truncated_arc():
    # 100 deg step: int(360/100) = 3 turns covers only 300 deg; the target at
    # bearing 50 deg is visible only from headings 15..85 deg, i.e. after the
    # 4th (rounding-up) turn lands at heading 40 deg.
    body = ArcBody(step_deg=100.0, target_bearing=50.0)
    out = _run(body, "detect", target="red_block")
    assert out.status is Status.OK
    assert out.detail == "found red_block"
    assert body.acts.count("turn_left") == 4


def test_scan_finds_target_in_the_truncated_arc_for_another_step():
    # 80 deg step: int(360/80) = 4 turns covers only 320 deg; the target at
    # bearing 40 deg sits in the 35..45 deg blind gap and is found only once
    # the rounding-up 5th turn lands at heading 40 deg.
    body = ArcBody(step_deg=80.0, target_bearing=40.0)
    out = _run(body, "detect", target="red_block")
    assert out.status is Status.OK
    assert out.detail == "found red_block"
    assert body.acts.count("turn_left") == 5


def test_scan_still_reports_not_found_when_the_target_is_absent():
    body = ArcBody(step_deg=100.0, target_bearing=None)
    out = _run(body, "detect", target="red_block")
    assert out.status is Status.FAILED
    assert "not found after full scan" in out.detail
    assert body.acts.count("turn_left") == 4  # ceil(360/100), not 3


def test_scan_turn_count_unchanged_when_the_step_divides_360():
    # 90 deg divides 360 exactly: 4 turns, same as before.
    body = ArcBody(step_deg=90.0, target_bearing=None)
    out = _run(body, "detect", target="red_block")
    assert out.status is Status.FAILED
    assert body.acts.count("turn_left") == 4
