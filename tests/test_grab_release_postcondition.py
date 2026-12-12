"""grab/release must verify the hand state they claim, not just that the primitive ran.

A grip can slip (or a hand stay shut) while ``act()`` still returns True: the
primitive ran, but nothing was grasped / let go. The observation's ``holding``
is the state these skills report, so an empty hand after grab and a still-full
hand after release are failures, not successes.
"""

from bruhos.body.base import Body
from bruhos.schemas import Observation, SkillCall, Status
from bruhos.skills import SkillContext, run_skill


class HandBody(Body):
    name = "hand"
    turn_step_deg = 15.0

    def __init__(self, holding=None, after=None):
        self.holding = holding
        self.after = after  # holding once the primitive has run

    def observe(self):
        return Observation(t=0.0, frame=1, holding=self.holding)

    def act(self, primitive):
        self.holding = self.after
        return True

    def halt(self):
        pass


def test_grab_fails_when_hand_is_still_empty_after_the_primitive():
    body = HandBody(holding=None, after=None)  # grip slipped
    outcome = run_skill(SkillContext(body), SkillCall("grab"))
    assert outcome.status is Status.FAILED
    assert "holding None" not in outcome.detail


def test_grab_succeeds_when_the_hand_holds_something_after():
    body = HandBody(holding=None, after="red_block")
    outcome = run_skill(SkillContext(body), SkillCall("grab"))
    assert outcome.status is Status.OK
    assert outcome.data == {"holding": "red_block"}


def test_release_fails_when_the_hand_still_holds_the_object_after():
    body = HandBody(holding="red_block", after="red_block")  # hand stayed shut
    outcome = run_skill(SkillContext(body), SkillCall("release"))
    assert outcome.status is Status.FAILED
    assert "red_block" in outcome.detail


def test_release_succeeds_when_the_hand_is_empty_after():
    body = HandBody(holding="red_block", after=None)
    outcome = run_skill(SkillContext(body), SkillCall("release"))
    assert outcome.status is Status.OK
    assert outcome.data == {"released": "red_block"}
