import pytest

from bruhos.body.base import Body
from bruhos.schemas import Detection, Imu, LineReading, Observation, SkillCall, Status, parse_call
from bruhos.skills import SKILLS, SkillContext, SkillError, catalog_hash, run_skill, validate
from bruhos.skills.registry import positional_args

V01 = {"look_at", "detect", "walk_toward", "follow_line", "grab", "release", "kick", "wave", "stand_up", "stop"}


def test_whitelist_is_exactly_v01():
    assert set(SKILLS) == V01


def test_unregistered_skill_rejected():
    with pytest.raises(SkillError, match="unregistered"):
        validate(SkillCall("backflip"))


def test_bad_args_rejected():
    with pytest.raises(SkillError):
        validate(SkillCall("kick", {"foot": "middle"}))
    with pytest.raises(SkillError):
        validate(SkillCall("walk_toward", {}))
    with pytest.raises(SkillError):
        validate(SkillCall("wave", {"servo_7": 1500}))


def test_defaults_filled():
    assert validate(SkillCall("kick")).args == {"foot": "right"}
    assert validate(SkillCall("walk_toward", {"target": "box"})).args["stop_distance_m"] == 0.1


def test_shorthand_parse():
    pos = positional_args()
    assert parse_call("walk_toward(red_block)", pos) == SkillCall("walk_toward", {"target": "red_block"})
    assert parse_call("kick(foot=left)", pos) == SkillCall("kick", {"foot": "left"})
    assert parse_call("detect", pos) == SkillCall("detect", {})


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")


class _WedgeBody(Body):
    """Turns 100 deg per turn_left; a target at world bearing 50 deg, FOV 35 deg.

    int(360 / 100) == 3 turns only visit headings 0/100/200/300, so the
    target (relative bearings 50/-50/-150/110) is never in view; a full
    revolution needs ceil(360 / 100) == 4 turns (4th heading 40, bearing 10).
    """

    name = "wedge"
    turn_step_deg = 100.0

    def __init__(self):
        self.heading = 0.0
        self.turns = 0

    def observe(self):
        bearing = (50.0 - self.heading + 180.0) % 360.0 - 180.0
        objs = [Detection("block", "red", round(bearing, 2), 0.65)] if abs(bearing) <= 35.0 else []
        return Observation(t=0.0, frame=0, objects=objs, imu=Imu(), line=LineReading(), holding=None)

    def act(self, primitive):
        if primitive == "turn_left":
            self.heading = (self.heading + self.turn_step_deg) % 360.0
            self.turns += 1
        return True

    def halt(self):
        pass


def test_scan_covers_a_full_revolution_when_step_does_not_divide_360():
    # Failed before the fix: "red_block not found after full scan" after only
    # 3 turns / 300 deg of rotation, though the target exists 0.65 m away.
    body = _WedgeBody()
    out = run_skill(SkillContext(body), SkillCall("detect", {"target": "red_block"}))
    assert out.status is Status.OK, out.detail
    assert body.turns == 4


def test_scan_turn_count_unchanged_when_step_divides_360():
    # 360 / 15 is exact, so ceil changes nothing for the default step.
    body = _WedgeBody()
    body.turn_step_deg = 15.0
    out = run_skill(SkillContext(body), SkillCall("detect", {"target": "red_block"}))
    assert out.status is Status.OK, out.detail
    assert body.turns <= 24
