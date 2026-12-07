"""Config validation for [body]/[imu] fall_deg.

It had no validation at all: NaN or >= 180 silently disables fall detection
(``fallen`` is ``abs(pitch) > fall_deg or abs(roll) > fall_deg`` and pitch/roll
come from ``atan2``, so they always lie in [-180, 180]), and 0/negative
reports fallen on any nonzero tilt. A non-numeric value crashed body load
with a bare ``float()`` traceback.
"""

import pytest

from bruhos.body.base import parse_fall_deg
from bruhos.body.eliza_bridge import ElizaBridgeBody
from bruhos.body.imu import MPU6050


@pytest.mark.parametrize("value", [55, "55", 55.0, 0.5, 179.9])
def test_parse_fall_deg_accepts(value):
    assert parse_fall_deg(value) == float(value)


@pytest.mark.parametrize(
    "value",
    ["steep", None, True, float("nan"), float("inf"), float("-inf"), 0, 0.0, -55, -0.5, 180, 180.0, 270, 10**400],
)
def test_parse_fall_deg_rejects(value):
    with pytest.raises(ValueError, match=r"\[body\] fall_deg must be a finite number greater than 0 and less than 180"):
        parse_fall_deg(value)


def _eliza_body(monkeypatch, fall_deg):
    monkeypatch.setattr(ElizaBridgeBody, "_connect", lambda self: None)
    monkeypatch.setattr(ElizaBridgeBody, "_action_durations", lambda self: {})
    return ElizaBridgeBody({"body": {"fall_deg": fall_deg}})


@pytest.mark.parametrize("bad", [0, "0", -55, "steep", None, True, float("nan"), float("inf"), 180, 270])
def test_eliza_bridge_rejects_bad_fall_deg_at_load(monkeypatch, bad):
    with pytest.raises(ValueError, match=r"\[body\] fall_deg must be a finite number greater than 0 and less than 180"):
        _eliza_body(monkeypatch, bad)


def test_eliza_bridge_accepts_numeric_fall_deg(monkeypatch):
    body = _eliza_body(monkeypatch, "28")
    assert body.fall_deg == 28.0


@pytest.mark.parametrize("bad", [0, -55, "steep", None, True, float("nan"), float("inf"), 180, 270])
def test_mpu6050_rejects_bad_fall_deg_before_touching_hardware(bad):
    # Validation runs before the smbus2 import, so no hardware is touched.
    with pytest.raises(ValueError, match=r"\[body\] fall_deg must be a finite number greater than 0 and less than 180"):
        MPU6050(1, 0x68, bad)
