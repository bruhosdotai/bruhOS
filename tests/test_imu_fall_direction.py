"""A roll-only (sideways) fall has no forward/backward direction: ``fell_forward``
must be ``None``, not ``False`` (which claims the robot fell backward and makes
``stand_up`` try the wrong recovery primitive first)."""

import math
import sys
import types

import pytest

ACCEL_SCALE = 16384.0
ACCEL_XOUT_H = 0x3B


def _words(ax, ay, az):
    def enc(v):
        return v & 0xFFFF
    return {ACCEL_XOUT_H + 2 * i: enc(v) for i, v in enumerate((ax, ay, az))}


class _FakeSMBus:
    words = {}

    def __init__(self, bus):
        pass

    def write_byte_data(self, *a):
        pass

    def read_i2c_block_data(self, addr, reg, n):
        v = self.words[reg]
        return [v >> 8, v & 0xFF]

    def close(self):
        pass


def _imu_for(roll_deg, pitch_deg, fall_deg=55.0):
    # roll = atan2(ay, az); pitch = atan2(-ax, hypot(ay, az)) (before forward_sign).
    ay = int(round(math.sin(math.radians(roll_deg)) * math.cos(math.radians(pitch_deg)) * ACCEL_SCALE))
    az = int(round(math.cos(math.radians(roll_deg)) * math.cos(math.radians(pitch_deg)) * ACCEL_SCALE))
    ax = int(round(-math.sin(math.radians(pitch_deg)) * ACCEL_SCALE))
    _FakeSMBus.words = _words(ax, ay, az)
    from bruhos.body.imu import MPU6050
    return MPU6050(fall_deg=fall_deg)


@pytest.fixture(autouse=True)
def _fake_smbus(monkeypatch):
    # Install the fake unconditionally: sys.modules.setdefault() was a no-op
    # whenever smbus2 was already imported (installed package, or an earlier
    # test importing it), in which case MPU6050 talked to the real I2C bus.
    # monkeypatch restores the previous entry after each test, so the fake
    # never leaks into later tests.
    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=_FakeSMBus))


def test_sideways_fall_direction_unknown():
    imu = _imu_for(roll_deg=60.0, pitch_deg=0.0)
    r = imu.read()
    assert r.fallen
    assert r.fell_forward is None


def test_forward_fall_still_reported():
    assert _imu_for(roll_deg=0.0, pitch_deg=60.0).read().fell_forward is True


def test_backward_fall_still_reported():
    assert _imu_for(roll_deg=0.0, pitch_deg=-60.0).read().fell_forward is False


def test_upright_direction_is_none():
    r = _imu_for(roll_deg=0.0, pitch_deg=0.0).read()
    assert not r.fallen and r.fell_forward is None


def test_eliza_bridge_sideways_fall_direction_unknown():
    from bruhos.body.eliza_bridge import ElizaBridgeBody
    body = ElizaBridgeBody.__new__(ElizaBridgeBody)
    body.frame = 0
    body.fall_deg = 55.0
    body.forward_sign = 1
    body.holding = None
    body._entities = []
    body._telemetry = {"imu_roll": math.radians(60.0), "imu_pitch": 0.0}
    obs = body.observe()
    assert obs.imu.fallen
    assert obs.imu.fell_forward is None


@pytest.mark.parametrize("pitch_deg,expected", [(60.0, True), (-60.0, False)])
def test_eliza_bridge_pitch_fall_direction(pitch_deg, expected):
    from bruhos.body.eliza_bridge import ElizaBridgeBody
    body = ElizaBridgeBody.__new__(ElizaBridgeBody)
    body.frame = 0
    body.fall_deg = 55.0
    body.forward_sign = 1
    body.holding = None
    body._entities = []
    body._telemetry = {"imu_roll": 0.0, "imu_pitch": math.radians(pitch_deg)}
    assert body.observe().imu.fell_forward is expected
