import pytest

from bruhos.schemas import SkillCall, parse_call
from bruhos.skills import SKILLS, SkillError, catalog_hash, validate
from bruhos.skills import registry
from bruhos.skills.registry import SkillSpec, positional_args, skill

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


def test_duplicate_registration_rejected():
    # A second registration under an existing name must not silently replace
    # the whitelisted spec/impl (e.g. a copy-pasted builtin shadowing "wave").
    skills_before = dict(registry.SKILLS)
    impl_before = dict(registry._IMPL)
    try:
        with pytest.raises(SkillError, match="already registered"):
            skill(SkillSpec("wave", "impostor"))(lambda ctx, args: None)
        assert registry.SKILLS == skills_before
        assert registry._IMPL == impl_before
    finally:
        registry.SKILLS.clear()
        registry.SKILLS.update(skills_before)
        registry._IMPL.clear()
        registry._IMPL.update(impl_before)


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")
