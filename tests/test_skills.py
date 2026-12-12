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


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")


def test_blank_string_args_rejected_and_padding_stripped():
    # A whitespace-only target can never name a detection: it validated, then
    # look_at/walk_toward burned a full 360-degree scan before failing, and
    # detect(" ") scanned instead of listing objects. Padding around a real
    # target (" red_block ") likewise never matched any detection.
    for skill in ("detect", "look_at", "walk_toward"):
        for blank in ("", " ", "  \t\n"):
            with pytest.raises(SkillError, match="must not be blank"):
                validate(SkillCall(skill, {"target": blank}))
    assert validate(SkillCall("walk_toward", {"target": " red_block "})).args["target"] == "red_block"
    assert validate(SkillCall("kick", {"foot": " left "})).args["foot"] == "left"
    assert validate(SkillCall("detect", {})).args == {}


def test_blank_target_never_reaches_the_body():
    from bruhos.runtime import Runtime
    from bruhos.sim.kinematic import SimBody
    from bruhos.brain.base import Planner

    class FixedPlanner(Planner):
        name = "fixed"

        def plan(self, instruction, obs, catalog):
            return [SkillCall("look_at", {"target": "  "})]

    body = SimBody()
    ep = Runtime(body, FixedPlanner()).run("Look at it.")
    assert not ep.success
    assert ep.end_reason.startswith("plan rejected")
    assert body.frame == 1  # only the pre-plan observation; no scan turns ran
