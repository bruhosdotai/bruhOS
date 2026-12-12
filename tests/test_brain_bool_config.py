"""json_mode / constrain are bools; a quoted "false" must not switch them on.

Planner config comes from TOML via make_planner(**cfg). A quoted
``json_mode = "false"`` is a non-empty string, hence truthy, so the planner
kept sending ``response_format`` to a server the operator disabled it for
(some local servers reject the field, failing every plan). The LFM
``constrain = "false"`` had the same trap for constrained decoding.
"""
import json

import pytest

from bruhos.brain.adapters.lfm3_omni import LFM3OmniPlanner
from bruhos.brain.adapters.openai import OpenAICompatPlanner
from bruhos.sim.kinematic import SimBody


def _fake_chat(captured):
    def transport(url, headers, body, timeout):
        captured.append(json.loads(body))
        content = json.dumps({"plan": [{"skill": "wave", "args": {}}]})
        return json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    return transport


@pytest.mark.parametrize("value", ["false", "true", "no", 0, 1, None])
def test_json_mode_rejects_non_bools(value):
    with pytest.raises(ValueError, match="json_mode"):
        OpenAICompatPlanner(base_url="https://h/v1", api_key="k", json_mode=value,
                            transport=_fake_chat([]))


@pytest.mark.parametrize("value", ["false", "true", "no", 0, 1, None])
def test_constrain_rejects_non_bools(value):
    with pytest.raises(ValueError, match="constrain"):
        LFM3OmniPlanner(constrain=value, transport=_fake_chat([]))


def test_json_mode_false_omits_response_format():
    cap = []
    OpenAICompatPlanner(base_url="https://h/v1", api_key="k", json_mode=False,
                        transport=_fake_chat(cap)).plan("Wave.", SimBody().observe(), [])
    assert "response_format" not in cap[0]


def test_json_mode_true_still_sends_response_format():
    cap = []
    OpenAICompatPlanner(base_url="https://h/v1", api_key="k", json_mode=True,
                        transport=_fake_chat(cap)).plan("Wave.", SimBody().observe(), [])
    assert cap[0]["response_format"] == {"type": "json_object"}


def test_constrain_false_omits_json_schema():
    planner = LFM3OmniPlanner(constrain=False, transport=_fake_chat([]))
    assert "response_format" not in planner.extra_payload(
        [{"skill": "wave", "args": {}}])
