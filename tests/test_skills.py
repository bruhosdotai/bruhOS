import pytest

from bruhos.body.base import Body
from bruhos.schemas import LineReading, Observation, SkillCall, Status, parse_call
from bruhos.sim.kinematic import SimBody, World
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


def test_catalog_hash_stable():
    assert catalog_hash() == catalog_hash()
    assert catalog_hash().startswith("sha256:")


@pytest.mark.parametrize("steps", [0, -5])
def test_follow_line_rejects_non_positive_steps(steps):
    body = SimBody(World.tabletop(line_m=0.6))
    out = run_skill(SkillContext(body), SkillCall("follow_line", {"steps": steps}))
    assert out.status is Status.FAILED
    assert body.world.x == 0.0


class LineLostOnTurn(Body):
    """The line is far right of center, then leaves the frame on the corrective turn."""

    name = "line_lost_on_turn"
    turn_step_deg = 15.0

    def __init__(self):
        self.observations = 0
        self.acts = []

    def observe(self):
        self.observations += 1
        visible = self.observations == 1
        return Observation(t=0, frame=self.observations,
                           line=LineReading(visible=visible, offset=0.9 if visible else 0.0))

    def act(self, primitive):
        self.acts.append(primitive)
        return True

    def halt(self):
        pass


def test_follow_line_lost_before_any_forward_step_fails():
    body = LineLostOnTurn()
    out = run_skill(SkillContext(body), SkillCall("follow_line", {"steps": 20}))
    assert out.status is Status.FAILED
    assert out.data == {"steps": 0}
    assert body.acts == ["turn_right"]

