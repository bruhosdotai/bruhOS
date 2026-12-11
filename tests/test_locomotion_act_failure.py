"""Locomotion skills must fail when the body could not act.

``Body.act`` returns False when the primitive did not run (halted body,
missing action group, dropped bridge). ``_scan`` / ``look_at`` /
``walk_toward`` ignored that result: a scan kept "turning" in place for a
full revolution and then reported the target as not found, and
``look_at`` / ``walk_toward`` burned their whole step budget observing an
unchanged scene before reporting an aim/walk timeout -- masking a body
failure as a perception failure and inviting a pointless replan.
"""

import pytest

from bruhos.body.base import Body
from bruhos.schemas import Detection, Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class RefusingBody(Body):
    """Observes a fixed scene but cannot run any primitive."""

    name = "refusing"

    def __init__(self, objects):
        self.objects = objects
        self.acts = []

    def observe(self):
        return Observation(t=0.0, frame=1, objects=list(self.objects))

    def act(self, primitive):
        self.acts.append(primitive)
        return False

    def halt(self):
        pass


@pytest.mark.parametrize("call,objects,primitive", [
    # Target not in view: the scan's first turn already cannot run.
    (SkillCall("detect", {"target": "red_block"}), [], "turn_left"),
    # Target visible but off-centre: the aiming turn cannot run.
    (SkillCall("look_at", {"target": "box"}),
     [Detection("box", None, bearing_deg=30.0, distance_m=1.0)], "turn_left"),
    # Target centred but out of reach: the forward step cannot run.
    (SkillCall("walk_toward", {"target": "box"}),
     [Detection("box", None, bearing_deg=0.0, distance_m=1.0)], "forward"),
])
def test_locomotion_fails_fast_when_body_cannot_act(call, objects, primitive):
    body = RefusingBody(objects)
    outcome = run_skill(SkillContext(body, max_steps=120), call)
    assert outcome.status is Status.FAILED
    assert primitive in outcome.detail
    assert body.acts == [primitive]  # one refused primitive, not a full budget of them
