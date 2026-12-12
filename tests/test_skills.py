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


class _CoarseBody:
    """Body whose turn primitive moves a fixed coarse step (turn_step_deg)."""

    name = "coarse"

    def __init__(self, step_deg, target_bearing_deg):
        self.turn_step_deg = step_deg
        self.target = target_bearing_deg
        self.heading = 0.0
        self.distance = 0.3
        self.acts = []

    def observe(self):
        from bruhos.schemas import Detection, Observation
        bearing = (self.target - self.heading + 180.0) % 360.0 - 180.0
        return Observation(t=0.0, frame=0,
                           objects=[Detection("block", "red", bearing, self.distance)])

    def act(self, primitive):
        self.acts.append(primitive)
        if primitive == "turn_left":
            self.heading += self.turn_step_deg
        elif primitive == "turn_right":
            self.heading -= self.turn_step_deg
        elif primitive == "forward":
            self.distance -= 0.1
        return True

    def halt(self):
        pass


def test_look_at_coarse_turn_step_does_not_oscillate():
    # 20-degree steps can never land within the fixed 8-degree aim tolerance
    # from a 9.5-degree bearing (9.5 -> -10.5 -> 9.5 ...): aim timeout.
    from bruhos.schemas import Status
    from bruhos.skills.registry import SkillContext, run_skill
    body = _CoarseBody(20.0, 9.5)
    outcome = run_skill(SkillContext(body, max_steps=20), SkillCall("look_at", {"target": "red_block"}))
    assert outcome.status is Status.OK
    assert body.acts == []


def test_walk_toward_coarse_turn_step_walks_instead_of_oscillating():
    # 30-degree steps from a 14-degree bearing overshoot the fixed 12-degree
    # walk tolerance forever (14 -> -16 -> 14 ...) and never walk forward.
    from bruhos.schemas import Status
    from bruhos.skills.registry import SkillContext, run_skill
    body = _CoarseBody(30.0, 14.0)
    outcome = run_skill(SkillContext(body, max_steps=20), SkillCall("walk_toward", {"target": "red_block"}))
    assert outcome.status is Status.OK
    assert "forward" in body.acts and "turn_left" not in body.acts


def test_look_at_default_turn_step_tolerance_unchanged():
    # A 15-degree body still aims to the original 8 degrees: from 10 degrees
    # it turns once and lands at -5.
    from bruhos.schemas import Status
    from bruhos.skills.registry import SkillContext, run_skill
    body = _CoarseBody(15.0, 10.0)
    outcome = run_skill(SkillContext(body, max_steps=20), SkillCall("look_at", {"target": "red_block"}))
    assert outcome.status is Status.OK
    assert body.acts == ["turn_left"]
