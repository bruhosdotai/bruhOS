"""allow_insecure is a bool opt-in to cleartext credentials; "false" must not opt in."""

import pytest

from bruhos._net import parse_allow_insecure, require_secure
from bruhos.body.eliza_bridge import ElizaBridgeBody
from bruhos.brain.adapters.openai import OpenAICompatPlanner


@pytest.mark.parametrize("value", ["false", "true", "no", 0, 1, None])
def test_parse_allow_insecure_rejects_non_bools(value):
    with pytest.raises(ValueError, match="allow_insecure"):
        parse_allow_insecure(value)


def test_parse_allow_insecure_accepts_bools():
    assert parse_allow_insecure(True) is True
    assert parse_allow_insecure(False) is False


@pytest.mark.parametrize("value", ["false", "no", 1])
def test_require_secure_never_treats_a_string_as_opt_in(value):
    with pytest.raises(ValueError, match="allow_insecure"):
        require_secure("http://192.168.1.50:8000/v1", "the API key", value)


def test_planner_rejects_quoted_false_instead_of_sending_key_in_cleartext():
    with pytest.raises(ValueError, match="allow_insecure"):
        OpenAICompatPlanner(base_url="http://192.168.1.50:8000/v1",
                            api_key="test-key", allow_insecure="false")


def test_bridge_rejects_quoted_false_before_connecting():
    with pytest.raises(ValueError, match="allow_insecure"):
        ElizaBridgeBody({"body": {"allow_insecure": "false"}})
