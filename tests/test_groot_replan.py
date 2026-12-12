"""GR00T replan must forward the failure history to the reasoner.

Runtime calls replan() after a failed skill with the step history so the
brain does not simply repeat the plan that just failed. OpenAICompatPlanner
puts the history in the prompt; GR00TS2Planner inherited the default
Planner.replan, which calls plan() and drops the history, so the reasoner
saw the same instruction and observation and could only repeat itself.
"""

from bruhos.brain.adapters.groot_s2 import GR00TS2Planner
from bruhos.schemas import Observation


def test_groot_replan_forwards_history_to_reasoner():
    seen = []

    def reasoner(frame, instruction, obs):
        seen.append(obs)
        return ["wave"]

    planner = GR00TS2Planner(reasoner=reasoner)
    history = [{"call": {"skill": "grab", "args": {}},
                "outcome": {"status": "failed", "detail": "nothing in reach"}}]
    plan = planner.replan("Pick up the red block.", Observation(t=0.0, frame=1), [], history)
    assert [c.skill for c in plan] == ["wave"]
    assert seen[0]["history"] == history


def test_groot_plan_observation_has_no_history():
    seen = []

    def reasoner(frame, instruction, obs):
        seen.append(obs)
        return ["wave"]

    GR00TS2Planner(reasoner=reasoner).plan("Wave.", Observation(t=0.0, frame=1), [])
    assert "history" not in seen[0]
