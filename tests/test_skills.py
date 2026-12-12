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


def test_defaults_filled():
    assert validate(SkillCall("kick")).args == {"foot": "right"}
    assert validate(SkillCall("walk_toward", {"target": "box"})).args["stop_distance_m"] == 0.1


def test_shorthand_parse():
    pos = positional_args()
    assert parse_call("walk_toward(red_block)", pos) == SkillCall("walk_toward", {"target": "red_block"})
    assert parse_call("kick(foot=left)", pos) == SkillCall("kick", {"foot": "left"})
    assert parse_call("detect", pos) == SkillCall("detect", {})


def test_shorthand_parse_rejects_second_positional():
    pos = positional_args()
    with pytest.raises(ValueError, match="only one positional"):
        parse_call("walk_toward(red_block, 0.2)", pos)
    with pytest.raises(ValueError, match="only one positional"):
        parse_call("kick(left, right)", pos)
    # controls still parse
    assert parse_call("walk_toward(red_block)", pos) == SkillCall("walk_toward", {"target": "red_block"})
    assert parse_call("kick(foot=left)", pos) == SkillCall("kick", {"foot": "left"})
    assert parse_call("walk_toward(red_block, stop_distance_m=0.2)", pos) == SkillCall(
        "walk_toward", {"target": "red_block", "stop_distance_m": 0.2}
    )


def test_shorthand_parse_rejects_repeated_keyword():
    pos = positional_args()
    with pytest.raises(ValueError, match="repeated argument"):
        parse_call("walk_toward(target=red_block, target=blue_block)", pos)
    with pytest.raises(ValueError, match="repeated argument"):
        parse_call("walk_toward(red_block, target=blue_block)", pos)
    # controls still parse
    assert parse_call("walk_toward(target=red_block)", pos) == SkillCall(
        "walk_toward", {"target": "red_block"}
    )
    assert parse_call("kick(foot=left)", pos) == SkillCall("kick", {"foot": "left"})


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")
