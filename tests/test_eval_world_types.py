"""[world] override values are validated before any episode runs.

Failing-test-first for a reproduced defect: a prompt entry's ``world``
table is applied with plain ``setattr`` onto the World, so a wrong-typed
value was never caught at load. ``line_m = "0.6"`` (a TOML string where a
number belongs) crashed the whole eval with ``TypeError`` inside
``observe()`` the first time the robot looked at the line -- no report
came back at all, and the prompts before it were thrown away too.
``heading_deg`` / ``x`` strings crashed the same way on the first
movement, and ``fell_forward = "false"`` (a truthy string that ``is``
neither ``True`` nor ``False``) silently ran a scene the robot could
never stand up from, so the prompt failed as "recovery budget exhausted"
with no hint that the config was at fault. A bad value must now fail at
load, naming the prompt and the field, before any episode runs.
"""

import math

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.eval import load_prompts, run_eval
from bruhos.eval.runner import PROMPTS


def _no_brain():
    pytest.fail("no episode may run when a world override value is invalid")


BAD_WORLDS = [
    ({"line_m": "0.6"}, "line_m"),            # string where a number belongs
    ({"line_m": float("nan")}, "line_m"),     # non-finite
    ({"line_m": float("inf")}, "line_m"),
    ({"line_m": True}, "line_m"),             # a bool is not a number here
    ({"heading_deg": "90"}, "heading_deg"),
    ({"x": "0.5"}, "x"),
    ({"y": None}, "y"),
    ({"fallen": "yes"}, "fallen"),            # string where a bool belongs
    ({"fallen": 1}, "fallen"),                # an int is not a bool here
    ({"fell_forward": "false"}, "fell_forward"),
    ({"fell_forward": 0}, "fell_forward"),
    ({"fallen": True, "fell_forward": "false"}, "fell_forward"),
]


@pytest.mark.parametrize("world,field", BAD_WORLDS)
def test_wrong_typed_world_value_is_rejected_before_any_episode(world, field):
    prompt = {"text": "Wave hello.", "expect": ["success"], "world": world}
    with pytest.raises(ValueError, match=field):
        run_eval(_no_brain, prompts=[prompt])


def test_non_table_world_is_rejected():
    prompt = {"text": "Wave hello.", "expect": ["success"], "world": "fallen"}
    with pytest.raises(ValueError, match="world must be a table"):
        run_eval(_no_brain, prompts=[prompt])


def test_load_prompts_rejects_wrong_typed_world_value(tmp_path):
    bad = tmp_path / "p.toml"
    bad.write_text('[[prompt]]\ntext = "Follow the line."\nexpect = ["success"]\nworld = { line_m = "0.6" }\n')
    with pytest.raises(ValueError, match="line_m"):
        load_prompts(bad)


def test_valid_world_overrides_still_run():
    report = run_eval(RulesPlanner, prompts=[
        {"text": "Follow the line.", "expect": ["success"], "world": {"line_m": 0.6}},
        {"text": "Stand up.", "expect": ["event:stood_up", "success"],
         "world": {"fallen": True, "fell_forward": False}},
        {"text": "Walk to the box.", "expect": ["near:box"],
         "world": {"x": 0.0, "y": 0.0, "heading_deg": 0.0}},
    ])
    assert [r.passed for r in report.results] == [True, True, True]


def test_absent_fell_forward_is_accepted():
    # None means "unknown direction", the World default: validation must not
    # reject it (whether the sim can stand up from it is another PR's call).
    report = run_eval(RulesPlanner, prompts=[
        {"text": "Stand up.", "expect": ["success"],
         "world": {"fallen": True, "fell_forward": None}},
    ])
    assert len(report.results) == 1


def test_shipped_prompt_file_still_loads():
    assert len(load_prompts(PROMPTS)) == 20
