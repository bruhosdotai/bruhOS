import pytest

from bruhos.schemas import SkillCall, parse_call
from bruhos.skills import SKILLS, SkillError, catalog_hash, validate
from bruhos.skills.registry import Arg, SkillSpec, positional_args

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


def test_defaults_are_normalized_like_supplied_args(monkeypatch):
    monkeypatch.setitem(SKILLS, "probe", SkillSpec("probe", "Probe.", {
        "distance": Arg(float, default="0.1"),
        "foot": Arg(str, choices=("left", "right"), default="right"),
    }))
    assert validate(SkillCall("probe")).args == {"distance": 0.1, "foot": "right"}
    monkeypatch.setitem(SKILLS, "probe", SkillSpec("probe", "Probe.", {
        "distance": Arg(float, default=float("nan")),
    }))
    with pytest.raises(SkillError, match="finite"):
        validate(SkillCall("probe"))
    monkeypatch.setitem(SKILLS, "probe", SkillSpec("probe", "Probe.", {
        "foot": Arg(str, choices=("left", "right"), default="middle"),
    }))
    with pytest.raises(SkillError, match="not in"):
        validate(SkillCall("probe"))


def test_shorthand_parse():
    pos = positional_args()
    assert parse_call("walk_toward(red_block)", pos) == SkillCall("walk_toward", {"target": "red_block"})
    assert parse_call("kick(foot=left)", pos) == SkillCall("kick", {"foot": "left"})
    assert parse_call("detect", pos) == SkillCall("detect", {})


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")
