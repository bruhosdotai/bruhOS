import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation


@pytest.mark.parametrize("instruction", [
    "Say goodbye.",
    "Say goodbye to me.",
    "Goodbye.",
    "Bye!",
    "Say bye.",
])
def test_farewell_waves_like_a_greeting(instruction):
    plan = RulesPlanner().plan(instruction, Observation(t=0.0, frame=0), [])
    assert [call.skill for call in plan] == ["wave"]


def test_stand_by_is_not_a_farewell():
    plan = RulesPlanner().plan("Stand by.", Observation(t=0.0, frame=0), [])
    assert plan == []
