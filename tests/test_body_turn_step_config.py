"""Config validation for [body] turn_step_deg.

It had no validation at all: 0 crashed every scan skill (detect/look_at/
walk_toward) with ZeroDivisionError inside ``_scan``, NaN crashed with
ValueError from ``int(nan)`` at skill runtime, and a negative or infinite
value silently turned zero times yet reported "not found after full scan".
A non-numeric value crashed body load with a bare ``float()`` traceback.
"""

import pytest

from bruhos.body.base import parse_positive_number
from bruhos.body.eliza_bridge import ElizaBridgeBody
from bruhos.body.tonypi import TonyPiBody


@pytest.mark.parametrize("value", [15, "15", 15.0, 0.5, 360])
def test_parse_positive_number_accepts(value):
    assert parse_positive_number(value, "turn_step_deg") == float(value)


@pytest.mark.parametrize(
    "value",
    ["fast", None, True, float("nan"), float("inf"), float("-inf"), 0, 0.0, -15, -0.5, 10**400, 361, 720, 1000],
)
def test_parse_positive_number_rejects(value):
    with pytest.raises(ValueError, match=r"\[body\] turn_step_deg must be a finite number greater than 0"):
        parse_positive_number(value, "turn_step_deg", maximum=360.0)


def test_parse_positive_number_rejects_above_maximum():
    # A step larger than a full revolution makes _scan turn zero times
    # (int(360 / 720) == 0) yet report "not found after full scan".
    with pytest.raises(ValueError, match=r"at most 360"):
        parse_positive_number(720, "turn_step_deg", maximum=360.0)
    assert parse_positive_number(360, "turn_step_deg", maximum=360.0) == 360.0


def _eliza_body(monkeypatch, turn_step_deg):
    monkeypatch.setattr(ElizaBridgeBody, "_connect", lambda self: None)
    monkeypatch.setattr(ElizaBridgeBody, "_action_durations", lambda self: {})
    return ElizaBridgeBody({"body": {"turn_step_deg": turn_step_deg}})


@pytest.mark.parametrize("bad", [0, "0", -15, "fast", None, True, float("nan"), float("inf"), 361, 720])
def test_eliza_bridge_rejects_bad_turn_step_deg_at_load(monkeypatch, bad):
    with pytest.raises(ValueError, match=r"\[body\] turn_step_deg must be a finite number greater than 0"):
        _eliza_body(monkeypatch, bad)


def test_eliza_bridge_accepts_numeric_turn_step_deg(monkeypatch):
    body = _eliza_body(monkeypatch, "30")
    assert body.turn_step_deg == 30.0


def _tonypi_body(monkeypatch, turn_step_deg):
    monkeypatch.setattr("bruhos.body.tonypi._load_agc", lambda path: object())
    monkeypatch.setattr(TonyPiBody, "_setup_sensors", lambda self, cfg: None)
    return TonyPiBody({"body": {"turn_step_deg": turn_step_deg}})


@pytest.mark.parametrize("bad", [0, -15, "fast", None, float("nan"), float("inf"), 361, 720])
def test_tonypi_rejects_bad_turn_step_deg_at_load(monkeypatch, bad):
    with pytest.raises(ValueError, match=r"\[body\] turn_step_deg must be a finite number greater than 0"):
        _tonypi_body(monkeypatch, bad)


def test_tonypi_accepts_numeric_turn_step_deg(monkeypatch):
    body = _tonypi_body(monkeypatch, 10)
    assert body.turn_step_deg == 10.0
