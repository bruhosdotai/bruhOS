"""A fall that happens while the brain is planning must be recovered before dispatch.

The runtime checks for a fall once, before planning, and then trusts each skill to report
FALLEN itself. But planning takes seconds (an on-robot model needs 3-12 s per plan), and the
robot can be knocked over in that window -- or while a replan is being computed. The dispatch
loop already observes the body before every skill (``before``) but never looked at its IMU, so
the next skill's primitive ran on a fallen robot and only the skill's own post-primitive IMU
read noticed. TonyPi and eliza-bridge ``act()`` have no fallen gate, so the action group
really executes on the floor.

Distinct from a fall *during* a skill that returns OK (the ``after`` observation): here the
body is already fallen before the skill starts.
"""

from bruhos.body.base import Body
from bruhos.brain.base import Planner
from bruhos.runtime import Runtime
from bruhos.schemas import Imu, Observation, SkillCall


class TippyBody(Body):
    """Records every primitive together with whether the body was fallen when it ran."""

    name = "tippy"

    def __init__(self):
        self.fallen = False
        self.holding = None
        self.acts: list[tuple[str, bool]] = []
        self.halted = False

    def observe(self):
        return Observation(t=0, frame=0, holding=self.holding,
                           imu=Imu(fallen=self.fallen,
                                   fell_forward=True if self.fallen else None))

    def act(self, primitive):
        self.acts.append((primitive, self.fallen))
        if primitive == "grab":
            return False                    # nothing in reach: the skill fails
        if primitive.startswith("stand_up"):
            self.fallen = False
        return True

    def halt(self):
        self.halted = True


class KnockedOverWhilePlanning(Planner):
    """The robot is upright when planning starts and on the floor when the plan arrives."""

    name = "slow-brain"
    version = "0"

    def __init__(self, body, plan):
        self.body, self._plan = body, plan

    def plan(self, instruction, obs, catalog):
        assert not obs.imu.fallen
        self.body.fallen = True             # knocked over during the seconds of planning
        return list(self._plan)


def test_fall_during_planning_is_recovered_before_the_first_skill():
    body = TippyBody()
    ep = Runtime(body, KnockedOverWhilePlanning(
        body, [SkillCall("kick", {"foot": "left"})])).run("Kick.")
    # No primitive except stand_up may run while fallen, and the kick runs exactly once,
    # after recovery -- not once on the floor and again as a resume.
    assert body.acts == [("stand_up_front", True), ("kick_left", False)]
    assert ep.success and ep.end_reason == "completed"
    assert ep.falls == 1 and ep.recoveries == 1
    assert [s.kind for s in ep.steps] == ["recovery", "skill"]


def test_fall_during_replanning_is_recovered_before_the_new_plan():
    class ReplanBrain(Planner):
        name = "replan-brain"
        version = "0"

        def __init__(self, body):
            self.body = body

        def plan(self, instruction, obs, catalog):
            return [SkillCall("grab")]      # fails: nothing in reach

        def replan(self, instruction, obs, catalog, history):
            self.body.fallen = True         # knocked over while replanning
            return [SkillCall("wave")]

    body = TippyBody()
    ep = Runtime(body, ReplanBrain(body)).run("Grab it.")
    assert body.acts == [("grab", False), ("stand_up_front", True), ("wave", False)]
    assert ep.success and ep.end_reason == "completed"
    assert ep.falls == 1 and ep.recoveries == 1


def test_stop_still_preempts_a_fallen_robot_without_recovering_first():
    body = TippyBody()
    ep = Runtime(body, KnockedOverWhilePlanning(body, [SkillCall("stop")])).run("Stop.")
    assert body.halted
    assert body.acts == []                  # no stand_up, no motion: stop is local and first
    assert ep.success and ep.end_reason == "stopped"
