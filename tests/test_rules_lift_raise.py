import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Imu, LineReading, Observation


def _observe():
    return Observation(t=0, frame=0, objects=[], imu=Imu(), line=LineReading())


def _plan(instruction):
    return RulesPlanner().plan(instruction, _observe(), [])


@pytest.mark.parametrize("instruction", ["Lift the red block.", "Raise the red block."])
def test_lift_raise_plans_a_pickup(instruction):
    plan = _plan(instruction)
    assert [call.skill for call in plan] == ["walk_toward", "grab"]
    assert plan[0].args["target"] == "red_block"
    assert plan[1].args["target"] == "red_block"


@pytest.mark.parametrize(
    "instruction",
    ["Lift the red block into the box.", "Raise the red block into the box."],
)
def test_lift_raise_into_the_box_plans_a_delivery(instruction):
    plan = _plan(instruction)
    assert [call.skill for call in plan] == ["walk_toward", "grab", "walk_toward", "drop"]
    assert plan[0].args["target"] == "red_block"
    assert plan[2].args["target"] == "box"


@pytest.mark.parametrize(
    "instruction", ["Lift the box.", "Raise the line.", "Raise your hand."]
)
def test_lift_raise_without_a_pickable_object_plans_nothing(instruction):
    assert _plan(instruction) == []
