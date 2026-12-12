import pytest

from bruhos.body.base import Body
from bruhos.schemas import Imu, Observation, SkillCall, Status, parse_call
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


class FallsOnRelease(Body):
    """Holding a block, upright until the release primitive runs."""
    def __init__(self):
        self.fallen = False
    def observe(self):
        return Observation(t=0, frame=0, imu=Imu(fallen=self.fallen),
                           holding=None if self.fallen else "red_block")
    def act(self, primitive):
        assert primitive == "release"
        self.fallen = True
        return True
    def halt(self):
        pass

def test_release_reports_a_fall_after_the_primitive():
    out = run_skill(SkillContext(FallsOnRelease()), SkillCall("release"))
    assert out.status is Status.FALLEN

def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")
