"""Config validation for [imu] address: rejected at body load, not on the bus.

A malformed hex address (``"0x6G"``) crashed TonyPi body load with a bare
``ValueError`` traceback, and an address outside the 7-bit I2C range
(``"0x100"``, ``-1``) was passed straight to the bus.
"""

import pytest

import bruhos.body.tonypi as tonypi
from bruhos.body.base import parse_i2c_address


@pytest.mark.parametrize("value", ["0x68", "0x69", "104", 0x68, 104, "0x00", "0x7f"])
def test_parse_i2c_address_accepts(value):
    assert parse_i2c_address(value) == int(str(value), 0)


@pytest.mark.parametrize("value", ["0x6G", "xyz", None, True, 1.5, ""])
def test_parse_i2c_address_rejects_malformed(value):
    with pytest.raises(ValueError, match=r"\[imu\] address must be an I2C address like"):
        parse_i2c_address(value)


@pytest.mark.parametrize("value", ["0x80", "0x100", -1, 128])
def test_parse_i2c_address_rejects_out_of_range(value):
    with pytest.raises(ValueError, match=r"\[imu\] address must be a 7-bit I2C address"):
        parse_i2c_address(value)


def test_tonypi_body_rejects_bad_imu_address(monkeypatch):
    monkeypatch.setattr(tonypi, "_load_agc", lambda sdk_path: object())

    class FakeMPU:
        def __init__(self, bus, address, fall_deg, forward_sign):
            self.addr = address

    monkeypatch.setattr("bruhos.body.imu.MPU6050", FakeMPU)
    cfg = {"body": {}, "camera": {"enabled": False},
           "imu": {"enabled": True, "address": "0x6G"}}
    with pytest.raises(ValueError, match=r"\[imu\] address must be an I2C address like"):
        tonypi.TonyPiBody(cfg)


def test_tonypi_body_accepts_valid_imu_address(monkeypatch):
    monkeypatch.setattr(tonypi, "_load_agc", lambda sdk_path: object())

    captured = {}

    class FakeMPU:
        def __init__(self, bus, address, fall_deg, forward_sign):
            captured["address"] = address
            self.addr = address

    monkeypatch.setattr("bruhos.body.imu.MPU6050", FakeMPU)
    cfg = {"body": {}, "camera": {"enabled": False},
           "imu": {"enabled": True, "address": "0x69"}}
    body = tonypi.TonyPiBody(cfg)
    assert captured["address"] == 0x69
    assert body.imu.addr == 0x69
