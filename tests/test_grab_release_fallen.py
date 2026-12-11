"""grab/release must not run their primitive on a robot that is already fallen.

The sim masks this (SimBody.act refuses while fallen), but the TonyPi and
eliza-bridge bodies run the mapped action group whenever it exists, so the
skill itself has to check the IMU before acting -- like detect/look_at/
walk_toward (via _scan) and follow_line already do. Returning FALLEN lets
the runtime stand the robot up and resume the skill upright.
"""

from bruhos.body.base import Body
from bruhos.schemas import Imu, Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class HardwareLikeBody(Body):
    """act() runs the group whenever mapped; no fallen check in the body."""

    name = "hardware-like"

    def __init__(self, fallen: bool, holding: str | None = None):
        self.fallen = fallen
        self.holding = holding
        self.acts: list[str] = []

    def observe(self) -> Observation:
        return Observation(
            t=0.0, frame=0,
            imu=Imu(fallen=self.fallen, fell_forward=True if self.fallen else None),
            holding=self.holding,
        )

    def act(self, primitive: str) -> bool:
        self.acts.append(primitive)
        if primitive == "grab":
            self.holding = "object"
        elif primitive == "release":
            self.holding = None
        return True

    def halt(self) -> None:
        pass


def test_grab_does_not_act_while_fallen():
    body = HardwareLikeBody(fallen=True)
    outcome = run_skill(SkillContext(body), SkillCall("grab"))
    assert outcome.status is Status.FALLEN
    assert body.acts == []


def test_release_does_not_act_while_fallen():
    body = HardwareLikeBody(fallen=True, holding="object")
    outcome = run_skill(SkillContext(body), SkillCall("release"))
    assert outcome.status is Status.FALLEN
    assert body.acts == []
    assert body.holding == "object"


def test_grab_and_release_still_work_upright():
    body = HardwareLikeBody(fallen=False)
    assert run_skill(SkillContext(body), SkillCall("grab")).status is Status.OK
    assert run_skill(SkillContext(body), SkillCall("release")).status is Status.OK
    assert body.acts == ["grab", "release"]
