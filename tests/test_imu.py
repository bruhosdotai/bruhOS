"""MPU6050 IMU: a transient I2C error must not kill the episode.

Regression tests for: a single transient ``OSError`` from ``read_i2c_block_data``
(e.g. remote I/O error 121 on a flaky bus) propagates out of ``MPU6050.read()``,
through ``TonyPiBody.observe()`` and out of ``Runtime.run()`` (which only has
``try/finally``), killing the whole episode instead of being treated as a
recoverable fall. The fix makes ``read()`` return a fail-safe ``Imu(fallen=True)``
so the runtime's bounded recovery path (``stand_up``, ``max_recoveries=3``)
handles it.
"""

import sys
import types

import pytest

from bruhos.schemas import Imu

LEVEL_WORDS = {0x3B: [0x00, 0x00], 0x3D: [0x00, 0x00], 0x3F: [0x40, 0x00]}


class FakeSMBus:
    """Stand-in for smbus2.SMBus; fails the next N block reads with OSError."""

    instances = []

    def __init__(self, bus):
        self.bus = bus
        self.failures = 0
        FakeSMBus.instances.append(self)

    def write_byte_data(self, addr, reg, value):
        return None

    def read_i2c_block_data(self, addr, reg, length):
        if self.failures > 0:
            self.failures -= 1
            raise OSError(121, "Remote I/O error")
        return list(LEVEL_WORDS[reg])

    def close(self):
        return None


@pytest.fixture
def fake_smbus(monkeypatch):
    module = types.ModuleType("smbus2")
    module.SMBus = FakeSMBus
    monkeypatch.setitem(sys.modules, "smbus2", module)
    FakeSMBus.instances.clear()
    yield FakeSMBus
    FakeSMBus.instances.clear()


@pytest.fixture
def imu(fake_smbus):
    from bruhos.body.imu import MPU6050

    return MPU6050()


def test_read_level_returns_upright_imu(imu):
    result = imu.read()
    assert result == Imu(0.0, 0.0, False, None)


def test_read_transient_oserror_returns_fallen_imu_instead_of_raising(imu):
    FakeSMBus.instances[0].failures = 1
    result = imu.read()
    assert result.fallen is True
    assert result == Imu(0.0, 0.0, True, None)


def test_read_recovers_after_transient_error(imu):
    FakeSMBus.instances[0].failures = 1
    assert imu.read().fallen is True
    assert imu.read() == Imu(0.0, 0.0, False, None)


def test_observe_survives_transient_imu_error(fake_smbus, monkeypatch):
    """Through TonyPiBody.observe(): glitch -> fallen observation, then normal."""
    for name in ("hiwonder.ActionGroupControl",):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    from bruhos.body.tonypi import TonyPiBody

    body = TonyPiBody({"camera": {"enabled": False}, "imu": {"enabled": True}})
    FakeSMBus.instances[0].failures = 1
    glitched = body.observe()
    assert glitched.imu.fallen is True
    recovered = body.observe()
    assert recovered.imu == Imu(0.0, 0.0, False, None)
