"""Locomotion skills must fail fast when the body cannot run the primitive.

``Body.act`` is contracted to return False "if the body could not run it"
(a halted body, an unmapped primitive, a failed send). ``grab``/``release``
(and ``kick``/``wave`` via #276) already honour that result; ``_scan``,
``look_at``, ``walk_toward`` and ``follow_line`` discarded it: the scan
burned 24 turns before reporting a misleading "not found", the aim/walk
loops burned the whole 120-step budget before a timeout, and ``follow_line``
even reported ``OK "followed 20 steps"`` without moving at all.
"""

from bruhos.body.base import Body
from bruhos.schemas import Detection, Imu, LineReading, Observation, SkillCall, Status
from bruhos.sim.kinematic import SimBody, World
from bruhos.skills import SkillContext, run_skill


class DeadBody(Body):
    """act() always reports failure (e.g. unmapped primitives, halted body)."""

    name = "dead"
    turn_step_deg = 15.0

    def __init__(self, objects=None):
        self.acts = 0
        self.objects = objects or []

    def observe(self):
        return Observation(t=0, frame=0, objects=list(self.objects), imu=Imu(),
                           line=LineReading(visible=True, offset=0.0))

    def act(self, primitive):
        self.acts += 1
        return False

    def halt(self):
        pass


def test_scan_fails_fast_when_turn_is_refused():
    body = DeadBody()
    out = run_skill(SkillContext(body), SkillCall("detect", {"target": "red_block"}))
    assert out.status is Status.FAILED
    assert "could not run turn_left" in out.detail
    assert body.acts == 1  # was 24 wasted turns + a misleading "not found"


def test_look_at_and_walk_toward_fail_fast_on_a_visible_target():
    body = DeadBody(objects=[Detection("box", None, 30.0, 1.0)])
    out = run_skill(SkillContext(body), SkillCall("look_at", {"target": "box"}))
    assert out.status is Status.FAILED
    assert "could not run turn_right" in out.detail
    assert body.acts == 1  # was 120 wasted acts + "aim timeout"

    body = DeadBody(objects=[Detection("box", None, 30.0, 1.0)])
    out = run_skill(SkillContext(body), SkillCall("walk_toward", {"target": "box"}))
    assert out.status is Status.FAILED
    assert "could not run turn_right" in out.detail
    assert body.acts == 1  # was 120 wasted acts + "walk timeout"


def test_follow_line_does_not_report_success_without_moving():
    body = DeadBody()
    out = run_skill(SkillContext(body), SkillCall("follow_line", {"steps": 20}))
    assert out.status is Status.FAILED
    assert "could not run forward" in out.detail
    assert body.acts == 1  # was OK "followed 20 steps" after 20 no-op acts


def test_locomotion_still_works_on_a_live_body():
    body = SimBody()
    assert run_skill(SkillContext(body), SkillCall("look_at", {"target": "box"})).status is Status.OK
    body = SimBody()
    assert run_skill(SkillContext(body), SkillCall("walk_toward", {"target": "box"})).status is Status.OK
    body = SimBody(World.tabletop(line_m=0.6))
    assert run_skill(SkillContext(body), SkillCall("follow_line", {"steps": 20})).status is Status.OK
