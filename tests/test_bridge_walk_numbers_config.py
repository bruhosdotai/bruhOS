"""Config validation for eliza [walk] speed/height/forward_x/turn_yaw.

These four had no validation at all: a non-numeric value crashed body
load with a bare int()/float() traceback, and NaN/Inf loaded fine but
serialize as invalid JSON (``NaN``/``Infinity``) to the bridge, so every
motion command then fails with a misleading "no response from bridge".
(forward_s/turn_s/heartbeat_s already have their own range checks.)
"""

import pytest

from bruhos.body.base import parse_walk_number
from bruhos.body.eliza_bridge import ElizaBridgeBody


@pytest.mark.parametrize("value", [2, "2", 2.5, 0, -1])
def test_parse_walk_number_accepts(value):
    assert parse_walk_number(value, "speed") == float(value)


@pytest.mark.parametrize(
    "value",
    ["fast", None, True, float("nan"), float("inf"), float("-inf"), 10**400],
)
def test_parse_walk_number_rejects(value):
    with pytest.raises(ValueError, match=r"\[walk\] speed must be a finite number"):
        parse_walk_number(value, "speed")


def _body(monkeypatch, walk):
    monkeypatch.setattr(ElizaBridgeBody, "_connect", lambda self: None)
    monkeypatch.setattr(ElizaBridgeBody, "_action_durations", lambda self: {})
    return ElizaBridgeBody({"body": {}, "walk": walk})


def test_eliza_bridge_body_accepts_numeric_walk_values(monkeypatch):
    body = _body(monkeypatch, {"speed": "3", "height": 0.05, "forward_x": 0.03, "turn_yaw": 4.0})
    assert body.walk == {
        "speed": 3,
        "height": 0.05,
        "forward_x": 0.03,
        "turn_yaw": 4.0,
        "forward_s": 1.5,
        "turn_s": 1.0,
        "heartbeat_s": 0.25,
    }


@pytest.mark.parametrize("walk", [{"speed": "fast"}, {"height": "tall"}, {"forward_x": "x"}, {"turn_yaw": None}])
def test_eliza_bridge_body_rejects_non_numeric_walk_values(monkeypatch, walk):
    with pytest.raises(ValueError, match=r"\[walk\] .* must be a finite number"):
        _body(monkeypatch, walk)


@pytest.mark.parametrize("walk", [{"height": float("nan")}, {"forward_x": float("inf")}, {"speed": True}])
def test_eliza_bridge_body_rejects_non_finite_walk_values(monkeypatch, walk):
    with pytest.raises(ValueError, match=r"\[walk\] .* must be a finite number"):
        _body(monkeypatch, walk)
