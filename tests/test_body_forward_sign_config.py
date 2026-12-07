"""Config validation for [body]/[imu] forward_sign.

It had no validation at all: only 1 and -1 are meaningful (the sign flips
the pitch axis when the IMU board is mounted reversed), but ``int()``
truncation silently accepted anything. ``0`` kills pitch-based fall
detection (``MPU6050.read`` multiplies pitch by it, so pitch is always 0
and a 60-degree forward tilt reports ``fallen=False``); ``2`` doubles the
pitch (a 30-degree tilt reports ``fallen=True``); ``0.5`` truncates to
``0``. On the eliza bridge, ``0`` makes ``fell_forward`` always False.
"""

import math
import sys
import types

import pytest

from bruhos.body.base import parse_forward_sign
from bruhos.body.eliza_bridge import ElizaBridgeBody
from bruhos.body.imu import MPU6050

MSG = r"\[body\] forward_sign must be 1 or -1"


@pytest.mark.parametrize("value", [1, -1, 1.0, -1.0, "1", "-1"])
def test_parse_forward_sign_accepts(value):
    assert parse_forward_sign(value) == int(value)


@pytest.mark.parametrize(
    "value",
    ["steep", None, True, False, float("nan"), float("inf"), float("-inf"),
     0, 0.0, "0", 2, -2, 0.5, 1.5, -0.5, 10**400],
)
def test_parse_forward_sign_rejects(value):
    with pytest.raises(ValueError, match=MSG):
        parse_forward_sign(value)


def _eliza_body(monkeypatch, forward_sign):
    monkeypatch.setattr(ElizaBridgeBody, "_connect", lambda self: None)
    monkeypatch.setattr(ElizaBridgeBody, "_action_durations", lambda self: {})
    return ElizaBridgeBody({"body": {"forward_sign": forward_sign}})


@pytest.mark.parametrize("bad", [0, "0", 2, -2, 0.5, "steep", None, True, float("nan")])
def test_eliza_bridge_rejects_bad_forward_sign_at_load(monkeypatch, bad):
    with pytest.raises(ValueError, match=MSG):
        _eliza_body(monkeypatch, bad)


def test_eliza_bridge_accepts_forward_sign(monkeypatch):
    assert _eliza_body(monkeypatch, "-1").forward_sign == -1


def test_eliza_bridge_fell_forward_follows_sign(monkeypatch):
    forward = _eliza_body(monkeypatch, 1)
    forward._telemetry = {"imu_roll": 0.0, "imu_pitch": math.radians(60)}
    assert forward.observe().imu.fell_forward is True
    flipped = _eliza_body(monkeypatch, -1)
    flipped._telemetry = {"imu_roll": 0.0, "imu_pitch": math.radians(60)}
    assert flipped.observe().imu.fell_forward is False


@pytest.mark.parametrize("bad", [0, 2, -2, 0.5, "steep", None, True, float("nan")])
def test_mpu6050_rejects_bad_forward_sign_before_touching_hardware(bad):
    # Validation runs before the smbus2 import, so no hardware is touched
    # (and no ImportError leaks when smbus2 is not installed).
    with pytest.raises(ValueError, match=MSG):
        MPU6050(1, 0x68, 55.0, bad)


def _stub_smbus(monkeypatch, pitch_deg):
    """Fake smbus2 whose accelerometer words encode a pitch of ``pitch_deg``."""
    ax = -math.sin(math.radians(pitch_deg)) * 16384.0
    az = math.cos(math.radians(pitch_deg)) * 16384.0
    words = {}
    for reg, g in ((0x3B, ax), (0x3D, 0.0), (0x3F, az)):
        w = int(round(g)) & 0xFFFF
        words[reg] = [w >> 8, w & 0xFF]

    class FakeSMBus:
        def __init__(self, bus):
            pass

        def write_byte_data(self, addr, reg, val):
            pass

        def read_i2c_block_data(self, addr, reg, n):
            return list(words[reg])

        def close(self):
            pass

    module = types.ModuleType("smbus2")
    module.SMBus = FakeSMBus
    monkeypatch.setitem(sys.modules, "smbus2", module)


def test_mpu6050_pitch_follows_sign(monkeypatch):
    _stub_smbus(monkeypatch, 60.0)
    forward = MPU6050(1, 0x68, 55.0, 1)
    reading = forward.read()
    assert reading.fallen is True and reading.fell_forward is True
    assert reading.pitch_deg == pytest.approx(60.0, abs=0.1)
    flipped = MPU6050(1, 0x68, 55.0, -1)
    reading = flipped.read()
    assert reading.fallen is True and reading.fell_forward is False
    assert reading.pitch_deg == pytest.approx(-60.0, abs=0.1)
