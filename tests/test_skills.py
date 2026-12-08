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


def test_arg_minimums_are_enforced():
    # The catalog declares minimums for the two numeric args (follow_line
    # steps >= 1, walk_toward stop_distance_m >= 0), and the LFM schema
    # carries them -- but validate() never enforced them, so a brain that
    # bypasses constrained decoding could pass them straight through:
    # follow_line(steps=0) validated fine and then reported OK "followed 0
    # steps" without moving, and a negative stop_distance_m can never be
    # satisfied (distances are >= 0), so walk_toward burned its whole step
    # budget and failed with a misleading "walk timeout".
    with pytest.raises(SkillError, match="at least"):
        validate(SkillCall("follow_line", {"steps": 0}))
    with pytest.raises(SkillError, match="at least"):
        validate(SkillCall("follow_line", {"steps": -5}))
    with pytest.raises(SkillError, match="at least"):
        validate(SkillCall("walk_toward", {"target": "box", "stop_distance_m": -0.5}))
    assert validate(SkillCall("follow_line", {"steps": 1})).args == {"steps": 1}
    assert validate(SkillCall("walk_toward", {"target": "box", "stop_distance_m": 0})).args[
        "stop_distance_m"] == 0
    assert validate(SkillCall("walk_toward", {"target": "box"})).args["stop_distance_m"] == 0.1


def test_shorthand_parse():
    pos = positional_args()
    assert parse_call("walk_toward(red_block)", pos) == SkillCall("walk_toward", {"target": "red_block"})
    assert parse_call("kick(foot=left)", pos) == SkillCall("kick", {"foot": "left"})
    assert parse_call("detect", pos) == SkillCall("detect", {})


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")
