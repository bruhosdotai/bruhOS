import pytest

from bruhos.schemas import SkillCall, parse_call
from bruhos.skills import SKILLS, SkillError, catalog_hash, validate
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


@pytest.mark.parametrize("bad", [None, 123, True, ["red_block"], {"name": "red_block"}])
def test_non_string_target_is_rejected_not_coerced(bad):
    # A JSON plan with target: null must be rejected, not turned into the
    # literal target "None" that the robot then scans a full revolution for.
    with pytest.raises(SkillError, match="expected str"):
        validate(SkillCall("walk_toward", {"target": bad}))


@pytest.mark.parametrize("call", [
    SkillCall("walk_toward", {"target": "box", "stop_distance_m": True}),
    SkillCall("follow_line", {"steps": True}),
])
def test_bool_numeric_arg_is_rejected_not_coerced(call):
    # bool is an int subclass: float(True)==1.0 / int(True)==1 would invent
    # a stop distance / step count the brain never named.
    with pytest.raises(SkillError, match="expected (float|int)"):
        validate(call)

def test_string_target_still_passes():
    assert validate(SkillCall("walk_toward", {"target": "box"})).args["target"] == "box"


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
