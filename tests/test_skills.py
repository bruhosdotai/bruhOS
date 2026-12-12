import pytest

from bruhos.body.base import Body
from bruhos.schemas import Detection, Observation, SkillCall, Status, parse_call
from bruhos.skills import SKILLS, SkillContext, SkillError, catalog_hash, run_skill, validate
from bruhos.skills.builtin import _has_target_tokens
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


class _FakeBody(Body):
    name = "fake"
    turn_step_deg = 15.0

    def __init__(self) -> None:
        self.acts: list[str] = []

    def observe(self) -> Observation:
        return Observation(t=0.0, frame=1)

    def act(self, action: str) -> bool:
        self.acts.append(action)
        return True

    def halt(self) -> None:
        pass


@pytest.mark.parametrize(
    ("skill", "target"),
    [("look_at", "  "), ("walk_toward", "the"), ("detect", "---"), ("detect", ""),
    ("detect", "the one"), ("look_at", "the_one"), ("detect", "the-one")],
def test_meaningless_target_fails_without_scanning(skill: str, target: str) -> None:
    body = _FakeBody()
    outcome = run_skill(SkillContext(body=body), SkillCall(skill, {"target": target}))
    assert outcome.status is Status.FAILED
    assert "invalid target" in outcome.detail
    assert body.acts == []


def test_target_tokeniser_is_shared_with_detection_matches() -> None:
    det = Detection(label="block", color="red")
    for target in ("red_block", "red block", "red-block", " block ", "the block"):
        assert det.matches(target), target
        assert _has_target_tokens(target), target
    for target in ("the one", "the_one", "the-one", "the", ""):
        assert not det.matches(target), target
        assert not _has_target_tokens(target), target
