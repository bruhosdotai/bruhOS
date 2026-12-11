"""grab/release/kick/wave must not run their primitive on a robot that is already fallen.

The other skills check the IMU before acting (detect/look_at/walk_toward via
``_scan``, follow_line directly), but kick and wave acted first and only
looked at the observation afterwards. On the sim that is masked because
``SimBody.act`` refuses while fallen; on TonyPi/eliza ``act()`` runs the
action group whenever it exists, so a fallen robot would still kick or wave
before the skill reported FALLEN.
"""

from bruhos.body.base import Body
from bruhos.schemas import Imu, Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class FallenAlwaysRuns(Body):
    """TonyPi/eliza-like: act() runs the group whenever it exists, fallen or not."""

    name = "fallen_always_runs"

    def __init__(self):
        self.acts = []

    def observe(self):
        return Observation(t=0, frame=0,
                           imu=Imu(pitch_deg=80.0, fallen=True, fell_forward=True))

    def act(self, primitive):
        self.acts.append(primitive)
        return True

    def halt(self):
        pass


def test_kick_does_not_act_while_fallen():
    body = FallenAlwaysRuns()
    out = run_skill(SkillContext(body), SkillCall("kick", {"foot": "left"}))
    assert out.status is Status.FALLEN
    assert body.acts == []


def test_wave_does_not_act_while_fallen():
    body = FallenAlwaysRuns()
    out = run_skill(SkillContext(body), SkillCall("wave", {}))
    assert out.status is Status.FALLEN
    assert body.acts == []

def test_grab_does_not_act_while_fallen():
    body = FallenAlwaysRuns()
    out = run_skill(SkillContext(body), SkillCall("grab", {}))
    assert out.status is Status.FALLEN
    assert body.acts == []


def test_release_does_not_act_while_fallen():
    body = FallenAlwaysRuns()
    out = run_skill(SkillContext(body), SkillCall("release", {}))
    assert out.status is Status.FALLEN
    assert body.acts == []
