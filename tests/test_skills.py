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


def test_from_dict_rejects_unknown_top_level_keys():
    # A brain-plan dict with an argument hoisted to the top level -- or a typo'd
    # key -- must fail loudly instead of silently running on defaults (issue #350).
    with pytest.raises(ValueError, match="unknown keys"):
        SkillCall.from_dict({"skill": "kick", "args": {}, "foot": "left"})
    with pytest.raises(ValueError, match="unknown keys"):
        SkillCall.from_dict({"skill": "grab", "arg": {"target": "box"}})


def test_from_dict_rejects_falsy_non_dict_args():
    # A present-but-falsy non-dict `args` must fail loudly too: `or {}` used
    # to turn [], False and 0 into a no-argument call on defaults.
    for bad in ([], False, 0, "left"):
        with pytest.raises(ValueError, match="args must be an object"):
            SkillCall.from_dict({"skill": "kick", "args": bad})
    # Missing args (or an explicit null) still means "no arguments".
    assert SkillCall.from_dict({"skill": "kick"}) == SkillCall("kick", {})
    assert SkillCall.from_dict({"skill": "kick", "args": None}) == SkillCall("kick", {})


def test_from_dict_round_trip_still_works():
    call = SkillCall("kick", {"foot": "left"})
    assert SkillCall.from_dict(call.to_dict()) == call
    assert SkillCall.from_dict({"skill": "kick", "args": {"foot": "left"}}) == call


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")
