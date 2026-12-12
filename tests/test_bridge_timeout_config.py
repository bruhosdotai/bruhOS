"""Config validation for timeout_s: rejected at body load, not in _send."""

import pytest

from bruhos.body.base import parse_timeout_s
from bruhos.body.eliza_bridge import ElizaBridgeBody


@pytest.mark.parametrize("value", [5.0, "5", 0.25])
def test_parse_timeout_s_accepts(value):
    assert parse_timeout_s(value) == float(value)


@pytest.mark.parametrize(
    "value",
    ["five", 0, -2, float("nan"), float("inf"), True, None, 10**400],
)
def test_parse_timeout_s_rejects(value):
    with pytest.raises(ValueError, match=r"timeout_s must be a positive finite number of seconds"):
        parse_timeout_s(value)


def test_eliza_bridge_body_rejects_zero_timeout_s(monkeypatch):
    monkeypatch.setattr(ElizaBridgeBody, "_connect", lambda self: None)
    monkeypatch.setattr(ElizaBridgeBody, "_action_durations", lambda self: {})
    cfg = {"body": {"timeout_s": 0}}
    with pytest.raises(ValueError, match=r"timeout_s must be a positive finite number of seconds"):
        ElizaBridgeBody(cfg)


def test_eliza_bridge_body_rejects_non_numeric_timeout_s(monkeypatch):
    monkeypatch.setattr(ElizaBridgeBody, "_connect", lambda self: None)
    monkeypatch.setattr(ElizaBridgeBody, "_action_durations", lambda self: {})
    cfg = {"body": {"timeout_s": "five"}}
    with pytest.raises(ValueError, match=r"timeout_s must be a positive finite number of seconds"):
        ElizaBridgeBody(cfg)
